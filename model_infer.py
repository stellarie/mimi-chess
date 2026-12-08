"""Standalone PyTorch inference model for Mimi-Chess.

Matches little-infer's looped Decoder (prelude / looped core / coda +
loop_inject + loop_norm + dynamic n_loops override) with zero external
dependencies outside PyTorch so Railway deploys cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    vocab_size: int = 2048
    hidden: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 1
    ffn: int = 1024
    ctx: int = 512
    rope_theta: float = 10000.0
    eps: float = 1e-6
    ternary: bool = False
    n_loops: int = 4
    n_prelude: int = 1
    n_coda: int = 1
    loop_inject: bool = True
    loop_norm: bool = True
    loop_bptt: int = 2
    mla_dim: int = 0

    def __post_init__(self) -> None:
        if self.n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {self.n_loops}")
        if self.n_prelude < 0 or self.n_coda < 0:
            raise ValueError("n_prelude and n_coda must be >= 0")
        if self.n_loops > 1 and self.n_prelude + self.n_coda >= self.n_layers:
            raise ValueError(
                f"n_prelude ({self.n_prelude}) + n_coda ({self.n_coda}) "
                f"must be < n_layers ({self.n_layers})"
            )

    def effective_layers_for(self, n_loops: int | None = None) -> int:
        loops = self.n_loops if n_loops is None else n_loops
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        core = self.n_layers - self.n_prelude - self.n_coda
        return self.n_prelude + core * loops + self.n_coda

    @property
    def effective_layers(self) -> int:
        return self.effective_layers_for(self.n_loops)

    def dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class QuantLinear(nn.Module):
    """Bias-free linear layer matching little-infer state_dict keys."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def rope_tables(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.arange(max_len).float()[:, None] * inv[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.hidden // cfg.n_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.mla_dim = cfg.mla_dim
        if self.mla_dim > 0:
            self.q_proj = QuantLinear(cfg.hidden, self.q_dim)
            self.kv_down = QuantLinear(cfg.hidden, self.mla_dim)
            self.kv_up = QuantLinear(self.mla_dim, 2 * self.kv_dim)
        else:
            self.qkv = QuantLinear(cfg.hidden, self.q_dim + 2 * self.kv_dim)
        self.out = QuantLinear(self.q_dim, cfg.hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        if self.mla_dim > 0:
            q = self.q_proj(x)
            c_kv = self.kv_down(x)
            k, v = self.kv_up(c_kv).split([self.kv_dim, self.kv_dim], -1)
        else:
            q, k, v = self.qkv(x).split([self.q_dim, self.kv_dim, self.kv_dim], -1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k[:, :, None].expand(b, self.n_kv, rep, t, -1).reshape(
                b, self.n_heads, t, self.head_dim
            )
            v = v[:, :, None].expand(b, self.n_kv, rep, t, -1).reshape(
                b, self.n_heads, t, self.head_dim
            )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, -1))


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.ffn = cfg.ffn
        self.gate_up = QuantLinear(cfg.hidden, 2 * cfg.ffn)
        self.down = QuantLinear(cfg.ffn, cfg.hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).split([self.ffn, self.ffn], -1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n1 = RMSNorm(cfg.hidden, cfg.eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.hidden, cfg.eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class Decoder(nn.Module):
    def __init__(self, cfg: Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Config()
        c = self.cfg
        self.embed = nn.Embedding(c.vocab_size, c.hidden)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.loop_norm = RMSNorm(c.hidden, c.eps) if c.loop_norm else None
        self.norm = RMSNorm(c.hidden, c.eps)
        cos, sin = rope_tables(c.hidden // c.n_heads, c.ctx, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, tokens: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        """Return logits of shape (B, T, vocab_size) with optional dynamic loop depth."""
        loops = self.cfg.n_loops if n_loops is None else int(n_loops)
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        p = self.cfg.n_prelude
        core_end = len(self.blocks) - self.cfg.n_coda
        t = tokens.shape[1]
        if t > self.cfg.ctx:
            tokens = tokens[:, -self.cfg.ctx :]
            t = self.cfg.ctx
        cos, sin = self.cos[:t], self.sin[:t]
        x = self.embed(tokens)

        for blk in self.blocks[:p]:
            x = blk(x, cos, sin)
        e = x
        for r in range(loops):
            if r > 0:
                if self.cfg.loop_inject:
                    x = x + e
                if self.loop_norm is not None:
                    x = self.loop_norm(x)
            for blk in self.blocks[p:core_end]:
                x = blk(x, cos, sin)
        for blk in self.blocks[core_end:]:
            x = blk(x, cos, sin)
        x = self.norm(x)
        return x @ self.embed.weight.t()


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Load a v2 Decoder or v3 GrowingLoopedDecoder checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "v3" in ckpt or "v3_experts" in ckpt:
        from expert_bank import GrowingLoopedDecoder

        model = GrowingLoopedDecoder.from_checkpoint_dict(ckpt, device=device)
        model.eval()
        meta = {
            "mode": ckpt.get("mode", "uci"),
            "step": ckpt.get("step"),
            "val_nats_subset": ckpt.get("val_nats_subset"),
            "val_top1_acc": ckpt.get("val_top1_acc"),
            "params": model.total_params(),
            "v3": True,
            "generation": int(ckpt.get("generation", 0)),
            "v3_experts": model.brain_summary(),
        }
        return model, meta

    cfg = Config.from_dict(ckpt["config"])
    model = Decoder(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    meta = {
        "mode": ckpt.get("mode", "uci"),
        "step": ckpt.get("step"),
        "val_nats_subset": ckpt.get("val_nats_subset"),
        "val_top1_acc": ckpt.get("val_top1_acc"),
        "params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta
