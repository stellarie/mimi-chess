"""Pure-PyTorch growing skill-expert architecture for Mimi-Chess v3.

Wraps the standalone looped Decoder with a bank of frozen-base, zero-init
LoRA MLP skill experts routed by cosine similarity against prelude board
embeddings. Zero external dependencies outside PyTorch + stdlib + model_infer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_infer import Block, Config, Decoder


@dataclass
class ExpertSpec:
    expert_id: int
    name: str
    generation: int
    rank: int
    threshold: float
    alpha: float
    n_samples: int = 0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExpertSpec":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


class LoRALinearDelta(nn.Module):
    """Low-rank additive linear delta initialized to exact zero output."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(self.rank) if alpha is None else float(alpha)
        self.scale = self.alpha / max(1, self.rank)

        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


class BlockMLPAdapter(nn.Module):
    """LoRA adapter pair targeting a SwiGLU block's gate_up and down projections."""

    def __init__(
        self,
        hidden: int,
        ffn: int,
        rank: int,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.gate_up = LoRALinearDelta(hidden, 2 * ffn, rank, alpha)
        self.down = LoRALinearDelta(ffn, hidden, rank, alpha)


class SkillExpert(nn.Module):
    """Single skill expert with an L2-normalized routing prototype and block adapters."""

    def __init__(
        self,
        cfg: Config,
        spec: ExpertSpec,
        prototype: torch.Tensor,
        target_block_indices: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        proto = F.normalize(prototype.detach().float().reshape(-1), dim=0, eps=1e-8)
        if proto.shape != (cfg.hidden,):
            raise ValueError(
                f"Expected prototype of shape ({cfg.hidden},), got {tuple(proto.shape)}"
            )
        self.register_buffer("prototype", proto)

        self.target_block_indices = (
            list(range(cfg.n_prelude, cfg.n_layers))
            if target_block_indices is None
            else [int(idx) for idx in target_block_indices]
        )
        self.adapters = nn.ModuleDict(
            {
                str(idx): BlockMLPAdapter(cfg.hidden, cfg.ffn, spec.rank, spec.alpha)
                for idx in self.target_block_indices
            }
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.adapters.parameters())

    def metadata(self) -> dict[str, Any]:
        return {
            **self.spec.to_dict(),
            "target_block_indices": list(self.target_block_indices),
            "params": self.param_count(),
        }


def _is_valid_v3_payload(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("experts"), list)


class GrowingLoopedDecoder(nn.Module):
    """Frozen-base looped Decoder with a dynamically growing bank of skill experts."""

    def __init__(
        self,
        base: Decoder,
        top_k: int = 2,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = base.cfg
        self.base = base
        self.top_k = int(top_k)
        self.experts = nn.ModuleList()
        self.register_buffer(
            "routing_mean",
            torch.zeros(
                self.cfg.hidden,
                dtype=torch.float32,
                device=next(base.parameters()).device,
            ),
        )
        if freeze_base:
            self.freeze_base()

    def set_routing_mean(self, mean_vec: torch.Tensor) -> None:
        """Set the routing mean vector used to center prelude embeddings."""
        vec = mean_vec.detach().float().reshape(-1)
        if vec.shape != (self.cfg.hidden,):
            raise ValueError(
                f"Expected routing_mean of shape ({self.cfg.hidden},), got {tuple(vec.shape)}"
            )
        self.routing_mean.copy_(
            vec.to(device=self.routing_mean.device, dtype=torch.float32)
        )

    def has_routing_mean(self) -> bool:
        """Return True if a non-zero routing mean vector is set."""
        return bool(torch.any(self.routing_mean != 0).item())

    def max_prototype_similarity(self, prototype: torch.Tensor) -> float:
        """Return max cosine similarity between prototype and existing experts (-1.0 if none)."""
        if len(self.experts) == 0:
            return -1.0
        proto = prototype.detach().float().reshape(-1)
        if proto.shape != (self.cfg.hidden,):
            raise ValueError(
                f"Expected prototype of shape ({self.cfg.hidden},), got {tuple(proto.shape)}"
            )
        proto = F.normalize(proto, dim=0, eps=1e-8)
        prototypes = F.normalize(
            torch.stack([exp.prototype for exp in self.experts], dim=0).to(
                device=proto.device, dtype=torch.float32
            ),
            dim=-1,
            eps=1e-8,
        )
        return float((prototypes @ proto).max().item())

    @torch.no_grad()
    def raw_prelude_embedding(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compute raw prelude board embedding of shape (B, hidden)."""
        t = tokens.shape[1]
        if t > self.cfg.ctx:
            tokens = tokens[:, -self.cfg.ctx :]
            t = self.cfg.ctx
        cos, sin = self.base.cos[:t], self.base.sin[:t]
        x = self.base.embed(tokens)
        for blk in self.base.blocks[: self.cfg.n_prelude]:
            x = blk(x, cos, sin)
        return x[:, -1, :].detach().float()

    @torch.no_grad()
    def board_embedding(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compute L2-normalized mean-centered prelude board embedding of shape (B, hidden)."""
        raw = self.raw_prelude_embedding(tokens)
        centered = raw - self.routing_mean.to(device=raw.device, dtype=torch.float32)
        return F.normalize(centered, dim=-1, eps=1e-8)

    def route(
        self,
        query: torch.Tensor,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[list[dict[str, Any]]]]:
        """Route queries (B, hidden) against expert prototypes, returning top-k indices, gates, and info."""
        b = query.shape[0]
        n_experts = len(self.experts)
        k = min(self.top_k if top_k is None else int(top_k), n_experts)
        if n_experts == 0 or k <= 0:
            empty_idx = torch.empty((b, 0), dtype=torch.long, device=query.device)
            empty_gates = torch.empty((b, 0), dtype=torch.float32, device=query.device)
            return empty_idx, empty_gates, [[] for _ in range(b)]

        prototypes = torch.stack(
            [exp.prototype for exp in self.experts], dim=0
        ).to(device=query.device, dtype=torch.float32)
        thr = torch.tensor(
            [float(exp.spec.threshold) for exp in self.experts],
            device=query.device,
            dtype=torch.float32,
        ).unsqueeze(0)

        sim = query.float() @ prototypes.t()
        denom = torch.clamp(1.0 - thr, min=1e-6)
        gate = torch.where(
            sim > thr,
            ((sim - thr) / denom).clamp(0.0, 1.0),
            torch.zeros_like(sim),
        )
        top_gates, top_idx = torch.topk(gate, k=k, dim=-1)
        gate_sum = top_gates.sum(dim=-1, keepdim=True).clamp(min=1.0)
        top_gates = top_gates / gate_sum

        routing_info: list[list[dict[str, Any]]] = []
        for sample_i in range(b):
            entries: list[dict[str, Any]] = []
            for slot_j in range(k):
                g_val = float(top_gates[sample_i, slot_j].item())
                if g_val <= 0.0:
                    continue
                eid = int(top_idx[sample_i, slot_j].item())
                exp = self.experts[eid]
                entries.append(
                    {
                        "expert_id": exp.spec.expert_id,
                        "name": exp.spec.name,
                        "generation": exp.spec.generation,
                        "sim": float(sim[sample_i, eid].item()),
                        "gate": g_val,
                    }
                )
            routing_info.append(entries)
        return top_idx, top_gates, routing_info

    @staticmethod
    def _run_block_with_experts(
        blk_idx: int,
        blk: Block,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_experts: list[tuple[SkillExpert, torch.Tensor]],
    ) -> torch.Tensor:
        x = x + blk.attn(blk.n1(x), cos, sin)
        h = blk.n2(x)
        gu = blk.mlp.gate_up(h)
        key = str(blk_idx)
        for exp, weight in active_experts:
            if key in exp.adapters:
                gu = gu + weight * exp.adapters[key].gate_up(h)
        gate_act, up_act = gu.split([blk.mlp.ffn, blk.mlp.ffn], -1)
        mid = F.silu(gate_act) * up_act
        down_out = blk.mlp.down(mid)
        for exp, weight in active_experts:
            if key in exp.adapters:
                down_out = down_out + weight * exp.adapters[key].down(mid)
        return x + down_out

    def forward_with_routing(
        self,
        tokens: torch.Tensor,
        n_loops: int | None = None,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, list[list[dict[str, Any]]]]:
        """Run forward pass and return (logits, routing_info)."""
        loops = self.cfg.n_loops if n_loops is None else int(n_loops)
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        p = self.cfg.n_prelude
        core_end = len(self.base.blocks) - self.cfg.n_coda
        t = tokens.shape[1]
        if t > self.cfg.ctx:
            tokens = tokens[:, -self.cfg.ctx :]
            t = self.cfg.ctx
        cos, sin = self.base.cos[:t], self.base.sin[:t]
        x = self.base.embed(tokens)

        for blk in self.base.blocks[:p]:
            x = blk(x, cos, sin)
        e = x

        centered = e[:, -1, :].detach().float() - self.routing_mean.to(
            device=e.device, dtype=torch.float32
        )
        query = F.normalize(centered, dim=-1, eps=1e-8)
        top_idx, top_gates, routing_info = self.route(query, top_k=top_k)

        if (
            len(self.experts) == 0
            or top_gates.numel() == 0
            or float(top_gates.max().item()) <= 0.0
        ):
            for r in range(loops):
                if r > 0:
                    if self.cfg.loop_inject:
                        x = x + e
                    if self.base.loop_norm is not None:
                        x = self.base.loop_norm(x)
                for blk in self.base.blocks[p:core_end]:
                    x = blk(x, cos, sin)
            for blk in self.base.blocks[core_end:]:
                x = blk(x, cos, sin)
            x = self.base.norm(x)
            return x @ self.base.embed.weight.t(), routing_info

        b = tokens.shape[0]
        fired_eids = torch.unique(top_idx[top_gates > 0.0]).tolist()
        active_experts: list[tuple[SkillExpert, torch.Tensor]] = []
        for eid in fired_eids:
            w = (top_gates * (top_idx == eid).to(top_gates.dtype)).sum(dim=-1)
            active_experts.append((self.experts[eid], w.to(dtype=x.dtype).view(b, 1, 1)))

        for r in range(loops):
            if r > 0:
                if self.cfg.loop_inject:
                    x = x + e
                if self.base.loop_norm is not None:
                    x = self.base.loop_norm(x)
            for idx in range(p, core_end):
                x = self._run_block_with_experts(
                    idx, self.base.blocks[idx], x, cos, sin, active_experts
                )
        for idx in range(core_end, len(self.base.blocks)):
            x = self._run_block_with_experts(
                idx, self.base.blocks[idx], x, cos, sin, active_experts
            )
        x = self.base.norm(x)
        return x @ self.base.embed.weight.t(), routing_info

    def forward(
        self,
        tokens: torch.Tensor,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_routing(tokens, n_loops=n_loops)
        return logits

    def freeze_base(self) -> None:
        for param in self.base.parameters():
            param.requires_grad = False

    def freeze_all_experts(self) -> None:
        for param in self.experts.parameters():
            param.requires_grad = False

    def freeze_all(self) -> None:
        self.freeze_base()
        self.freeze_all_experts()

    def spawn_expert(
        self,
        prototype: torch.Tensor,
        threshold: float = 0.75,
        rank: int = 8,
        alpha: float | None = None,
        name: str = "",
        generation: int = 1,
        n_samples: int = 0,
        notes: str = "",
    ) -> SkillExpert:
        """Freeze base and all prior experts, then append a new trainable SkillExpert."""
        self.freeze_all()
        expert_id = len(self.experts)
        spec = ExpertSpec(
            expert_id=expert_id,
            name=name or f"expert_{expert_id}",
            generation=int(generation),
            rank=int(rank),
            threshold=float(threshold),
            alpha=float(rank) if alpha is None else float(alpha),
            n_samples=int(n_samples),
            notes=notes,
        )
        device = next(self.base.parameters()).device
        expert = SkillExpert(self.cfg, spec, prototype).to(device)
        for param in expert.parameters():
            param.requires_grad = True
        self.experts.append(expert)
        return expert

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def base_params(self) -> int:
        return sum(p.numel() for p in self.base.parameters())

    def expert_params(self) -> int:
        return sum(exp.param_count() for exp in self.experts)

    def total_params(self) -> int:
        return self.base_params() + self.expert_params()

    def active_params_upper_bound(self) -> int:
        k = min(self.top_k, len(self.experts))
        top_counts = sorted((exp.param_count() for exp in self.experts), reverse=True)[:k]
        return self.base_params() + sum(top_counts)

    def brain_summary(self) -> dict[str, Any]:
        return {
            "architecture": "v3_growing_experts",
            "base_params": self.base_params(),
            "expert_params": self.expert_params(),
            "total_params": self.total_params(),
            "active_params_upper_bound": self.active_params_upper_bound(),
            "expert_count": len(self.experts),
            "top_k": self.top_k,
            "mean_centered_routing": self.has_routing_mean(),
            "experts": [exp.metadata() for exp in self.experts],
        }

    def to_v3_payload(self) -> dict[str, Any]:
        return {
            "version": 3,
            "top_k": self.top_k,
            "routing_mean": self.routing_mean.detach().cpu().float(),
            "experts": [
                {
                    "spec": exp.spec.to_dict(),
                    "target_block_indices": list(exp.target_block_indices),
                    "prototype": exp.prototype.detach().cpu(),
                    "adapters": {
                        k: v.detach().cpu() for k, v in exp.adapters.state_dict().items()
                    },
                }
                for exp in self.experts
            ],
        }

    def to_checkpoint_dict(self, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        ckpt: dict[str, Any] = dict(meta) if meta else {}
        ckpt["config"] = self.cfg.dict()
        ckpt["state_dict"] = {
            k: v.detach().cpu() for k, v in self.base.state_dict().items()
        }
        ckpt["v3"] = self.to_v3_payload()
        return ckpt

    @classmethod
    def from_checkpoint_dict(
        cls,
        ckpt: dict[str, Any],
        device: str = "cpu",
    ) -> "GrowingLoopedDecoder":
        cfg = Config.from_dict(ckpt["config"])
        base = Decoder(cfg).to(device)
        base.load_state_dict(ckpt["state_dict"], strict=True)
        has_v3_key = "v3" in ckpt
        has_v3_experts_key = "v3_experts" in ckpt
        has_v3 = has_v3_key or has_v3_experts_key
        v3_payload: dict[str, Any] | None = None
        if has_v3:
            if has_v3_key and has_v3_experts_key:
                if _is_valid_v3_payload(ckpt["v3"]):
                    v3_payload = ckpt["v3"]
                elif _is_valid_v3_payload(ckpt["v3_experts"]):
                    v3_payload = ckpt["v3_experts"]
                else:
                    raise ValueError("Malformed v3 checkpoint payload")
            else:
                candidate = ckpt["v3"] if has_v3_key else ckpt["v3_experts"]
                if not _is_valid_v3_payload(candidate):
                    raise ValueError("Malformed v3 checkpoint payload")
                v3_payload = candidate
            try:
                top_k = int(v3_payload.get("top_k", 2))
            except (TypeError, ValueError) as exc:
                raise ValueError("Malformed v3 checkpoint payload") from exc
        else:
            top_k = 2
        model = cls(base, top_k=top_k, freeze_base=True).to(device)
        if v3_payload is not None:
            rm = v3_payload.get("routing_mean")
            if rm is not None:
                if not isinstance(rm, torch.Tensor) or rm.reshape(-1).shape != (
                    cfg.hidden,
                ):
                    raise ValueError("Malformed v3 checkpoint payload")
                model.set_routing_mean(rm)
            for entry in v3_payload["experts"]:
                if (
                    not isinstance(entry, dict)
                    or not isinstance(entry.get("spec"), dict)
                    or not isinstance(entry.get("prototype"), torch.Tensor)
                    or not isinstance(entry.get("adapters"), dict)
                ):
                    raise ValueError("Malformed v3 checkpoint payload")
                try:
                    spec = ExpertSpec.from_dict(entry["spec"])
                    expert = SkillExpert(
                        cfg,
                        spec,
                        entry["prototype"],
                        target_block_indices=entry.get("target_block_indices"),
                    ).to(device)
                    expert.adapters.load_state_dict(entry["adapters"], strict=True)
                except Exception as exc:
                    raise ValueError("Malformed v3 checkpoint payload") from exc
                model.experts.append(expert)
        model.freeze_all()
        return model


def save_v3_checkpoint(
    model: GrowingLoopedDecoder,
    path: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a v3 GrowingLoopedDecoder checkpoint."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        torch.save(model.to_checkpoint_dict(meta=meta), tmp)
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def load_v3_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[GrowingLoopedDecoder, dict[str, Any]]:
    """Load either a v2 Decoder checkpoint or a v3 GrowingLoopedDecoder checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GrowingLoopedDecoder.from_checkpoint_dict(ckpt, device=device)
    model.eval()
    has_v3 = "v3" in ckpt or "v3_experts" in ckpt
    meta = {
        "mode": ckpt.get("mode", "uci"),
        "step": ckpt.get("step"),
        "val_nats_subset": ckpt.get("val_nats_subset"),
        "val_top1_acc": ckpt.get("val_top1_acc"),
        "params": model.total_params(),
        "architecture": "v3_growing_experts" if has_v3 else "v2_looped_decoder",
        "expert_count": len(model.experts),
    }
    return model, meta
