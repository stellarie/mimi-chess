"""Recursive Stockfish learning pipeline, forgetting guard, Commit Gate, and Growth Ledger for Mimi-Chess v3."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any, Sequence

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_vocab import (
    BOS_ID,
    FEN_POS_LEN,
    FEN_PROMPT_LEN,
    MOVE_OFFSET,
    MOVE_SEP_ID,
    MOVE_TO_ID,
    UCI_MOVES,
    encode_fen_prompt,
    legal_move_ids,
)
from expert_bank import GrowingLoopedDecoder, load_v3_checkpoint, save_v3_checkpoint
from v3_sparring import BlunderExample, DIVERSE_OPENINGS, EngineAdapter, StockfishEngine, run_sparring_match


NUM_MOVES = len(UCI_MOVES)


def _model_device(model: GrowingLoopedDecoder) -> torch.device:
    return next(model.base.parameters()).device


def unpack_fen_shard(
    ids_path: str | Path,
    max_positions: int | None = None,
    seed: int = 42,
    row_len: int = 512,
    positions_per_row: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read uint16 packed 512-token FEN shard and return (prompts_long (M, 69), targets_long (M,))."""
    path = Path(ids_path)
    raw = np.fromfile(path, dtype=np.uint16)
    n_rows = raw.size // int(row_len)
    if n_rows == 0:
        return (
            torch.empty((0, FEN_PROMPT_LEN), dtype=torch.long),
            torch.empty((0,), dtype=torch.long),
        )

    rows = raw[: n_rows * int(row_len)].reshape(n_rows, int(row_len))
    used_cols = int(positions_per_row) * FEN_POS_LEN
    positions = rows[:, :used_cols].reshape(-1, FEN_POS_LEN)

    valid_mask = (
        (positions[:, 0] == BOS_ID)
        & (positions[:, FEN_PROMPT_LEN - 1] == MOVE_SEP_ID)
        & (positions[:, FEN_PROMPT_LEN] >= MOVE_OFFSET)
        & (positions[:, FEN_PROMPT_LEN] < MOVE_OFFSET + NUM_MOVES)
    )
    valid = positions[valid_mask]
    total = valid.shape[0]
    if total == 0:
        return (
            torch.empty((0, FEN_PROMPT_LEN), dtype=torch.long),
            torch.empty((0,), dtype=torch.long),
        )

    if max_positions is not None and int(max_positions) < total:
        rng = np.random.default_rng(int(seed))
        chosen = rng.choice(total, size=int(max_positions), replace=False)
        valid = valid[chosen]

    prompts = torch.from_numpy(valid[:, :FEN_PROMPT_LEN].astype(np.int64, copy=True))
    targets = torch.from_numpy(valid[:, FEN_PROMPT_LEN].astype(np.int64, copy=True))
    return prompts, targets


@torch.no_grad()
def evaluate_fen_dataset(
    model: GrowingLoopedDecoder,
    prompts: torch.Tensor,
    targets: torch.Tensor,
    loops: int = 4,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate exact last-token NLL, top-1 accuracy (%), and expert activation rate on FEN prompts."""
    n_samples = int(prompts.shape[0])
    if n_samples == 0:
        return {
            "val_nll": 0.0,
            "val_top1_acc": 0.0,
            "expert_activation_rate": 0.0,
            "n_samples": 0,
        }

    was_training = model.training
    model.eval()
    device = _model_device(model)

    total_nll = 0.0
    total_correct = 0
    total_activated = 0

    try:
        bs = max(1, int(batch_size))
        for start in range(0, n_samples, bs):
            batch_x = prompts[start : start + bs].to(device=device, dtype=torch.long)
            batch_y = targets[start : start + bs].to(device=device, dtype=torch.long)
            logits, routing_info = model.forward_with_routing(batch_x, n_loops=loops)
            last_logits = logits[:, -1, :].float()
            total_nll += float(F.cross_entropy(last_logits, batch_y, reduction="sum").item())
            preds = last_logits.argmax(dim=-1)
            total_correct += int((preds == batch_y).sum().item())
            total_activated += sum(1 for entries in routing_info if len(entries) > 0)
    finally:
        if was_training:
            model.train()

    return {
        "val_nll": total_nll / n_samples,
        "val_top1_acc": 100.0 * total_correct / n_samples,
        "expert_activation_rate": total_activated / n_samples,
        "n_samples": n_samples,
    }


@torch.no_grad()
def evaluate_blunders(
    model: GrowingLoopedDecoder,
    blunders: list[BlunderExample],
    loops: int = 4,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate legal-masked fix accuracy (%), raw top-1 accuracy (%), and NLL on mined blunders."""
    n_blunders = len(blunders)
    if n_blunders == 0:
        return {
            "blunder_fix_acc": 0.0,
            "raw_top1_acc": 0.0,
            "blunder_nll": 0.0,
            "n_blunders": 0,
        }

    boards = [chess.Board(b.fen) for b in blunders]
    prompts = torch.tensor(
        [encode_fen_prompt(board) for board in boards],
        dtype=torch.long,
    )
    targets = torch.tensor(
        [MOVE_TO_ID[b.best_move_uci] for b in blunders],
        dtype=torch.long,
    )
    legal_lists = [legal_move_ids(board) for board in boards]

    was_training = model.training
    model.eval()
    device = _model_device(model)

    total_nll = 0.0
    raw_correct = 0
    legal_correct = 0

    try:
        bs = max(1, int(batch_size))
        for start in range(0, n_blunders, bs):
            end = min(n_blunders, start + bs)
            batch_x = prompts[start:end].to(device=device, dtype=torch.long)
            batch_y = targets[start:end].to(device=device, dtype=torch.long)
            logits = model(batch_x, n_loops=loops)
            last_logits = logits[:, -1, :].float()

            total_nll += float(F.cross_entropy(last_logits, batch_y, reduction="sum").item())
            raw_preds = last_logits.argmax(dim=-1)
            raw_correct += int((raw_preds == batch_y).sum().item())

            last_logits_cpu = last_logits.detach().cpu()
            for local_i, global_i in enumerate(range(start, end)):
                legal_ids = legal_lists[global_i]
                if not legal_ids:
                    continue
                best_legal_idx = int(torch.argmax(last_logits_cpu[local_i, legal_ids]).item())
                if legal_ids[best_legal_idx] == int(targets[global_i].item()):
                    legal_correct += 1
    finally:
        if was_training:
            model.train()

    return {
        "blunder_fix_acc": 100.0 * legal_correct / n_blunders,
        "raw_top1_acc": 100.0 * raw_correct / n_blunders,
        "blunder_nll": total_nll / n_blunders,
        "n_blunders": n_blunders,
    }


def cluster_blunders_and_calibrate(
    embeddings: torch.Tensor,
    max_clusters: int = 2,
    min_cluster_size: int = 2,
    min_threshold: float = 0.45,
    max_threshold: float = 0.92,
    threshold_margin: float = 0.05,
    replay_embeddings: torch.Tensor | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic cosine k-means clustering and prototype threshold calibration."""
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        return []

    embs = F.normalize(embeddings.detach().float().cpu(), dim=-1, eps=1e-8)
    n = int(embs.shape[0])
    k = min(max(1, int(max_clusters)), max(1, n // max(1, int(min_cluster_size))))
    if n < 2:
        k = 1

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_idx = int(torch.randint(0, n, (1,), generator=gen).item())
    centroid_indices = [first_idx]
    centroids = [embs[first_idx]]

    while len(centroids) < k:
        c_mat = torch.stack(centroids, dim=0)
        max_sim = (embs @ c_mat.t()).max(dim=-1).values
        for idx in centroid_indices:
            max_sim[idx] = float("inf")
        next_idx = int(torch.argmin(max_sim).item())
        centroid_indices.append(next_idx)
        centroids.append(embs[next_idx])

    c_mat = torch.stack(centroids, dim=0)
    assignments = torch.zeros(n, dtype=torch.long)

    for _ in range(20):
        sims = embs @ c_mat.t()
        new_assignments = sims.argmax(dim=-1)
        if torch.equal(new_assignments, assignments):
            break
        assignments = new_assignments
        new_centroids = []
        for cid in range(k):
            mask = assignments == cid
            if bool(mask.any()):
                new_centroids.append(F.normalize(embs[mask].mean(dim=0), dim=0, eps=1e-8))
            else:
                new_centroids.append(c_mat[cid])
        c_mat = torch.stack(new_centroids, dim=0)

    replay_norm: torch.Tensor | None = None
    if replay_embeddings is not None and replay_embeddings.numel() > 0:
        replay_norm = F.normalize(replay_embeddings.detach().float().cpu(), dim=-1, eps=1e-8)

    clusters: list[dict[str, Any]] = []
    for cid in range(k):
        indices = torch.nonzero(assignments == cid, as_tuple=False).flatten().tolist()
        if not indices:
            continue
        cluster_embs = embs[indices]
        prototype = F.normalize(cluster_embs.mean(dim=0), dim=0, eps=1e-8)
        cluster_sims = cluster_embs @ prototype
        min_sim = float(cluster_sims.min().item())
        max_sim = float(cluster_sims.max().item())
        p25_sim = float(torch.quantile(cluster_sims, 0.25).item())
        mean_sim = float(cluster_sims.mean().item())

        thr = p25_sim - float(threshold_margin)
        thr = max(float(min_threshold), min(float(max_threshold), thr))

        if replay_norm is not None:
            replay_sims = replay_norm @ prototype
            q_replay = float(torch.quantile(replay_sims, 0.90).item())
            thr = min(float(max_threshold), max(thr, q_replay))

        # Guarantee cluster core activates during training without letting diffuse clusters collapse below min_threshold.
        if thr >= mean_sim:
            if max_sim > float(min_threshold):
                thr = max(float(min_threshold), mean_sim - 0.02)
            else:
                thr = max(0.0, max_sim - 0.02)

        clusters.append(
            {
                "indices": [int(i) for i in indices],
                "prototype": prototype,
                "threshold": float(thr),
                "mean_sim": mean_sim,
                "min_sim": min_sim,
                "p25_sim": p25_sim,
            }
        )

    return clusters


@torch.no_grad()
def _extract_raw_embeddings(
    model: GrowingLoopedDecoder,
    prompts: torch.Tensor,
    batch_size: int = 64,
) -> torch.Tensor:
    if prompts.shape[0] == 0:
        return torch.empty((0, model.cfg.hidden), dtype=torch.float32)
    device = _model_device(model)
    chunks: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    for start in range(0, prompts.shape[0], bs):
        batch = prompts[start : start + bs].to(device=device, dtype=torch.long)
        chunks.append(model.raw_prelude_embedding(batch).detach().cpu())
    return torch.cat(chunks, dim=0)


def calibrate_routing_mean(
    model: GrowingLoopedDecoder,
    prompts: torch.Tensor,
    batch_size: int = 64,
    force: bool = False,
) -> bool:
    """Calibrate model.routing_mean from raw prelude embeddings if unset on a 0-expert model (or force=True)."""
    if prompts.numel() == 0 or (
        not force and (model.has_routing_mean() or len(model.experts) > 0)
    ):
        return False
    raw_embs = _extract_raw_embeddings(model, prompts, batch_size=batch_size)
    model.set_routing_mean(raw_embs.mean(dim=0))
    return True


@torch.no_grad()
def _extract_embeddings(
    model: GrowingLoopedDecoder,
    prompts: torch.Tensor,
    batch_size: int = 64,
) -> torch.Tensor:
    if prompts.shape[0] == 0:
        return torch.empty((0, model.cfg.hidden), dtype=torch.float32)
    device = _model_device(model)
    chunks: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    for start in range(0, prompts.shape[0], bs):
        batch = prompts[start : start + bs].to(device=device, dtype=torch.long)
        chunks.append(model.board_embedding(batch).detach().cpu())
    return torch.cat(chunks, dim=0)


@dataclass
class MotifPool:
    """Precomputed bank of FEN positions and mean-centered L2-normalized embeddings for motif retrieval."""

    prompts: torch.Tensor
    targets: torch.Tensor
    embeddings: torch.Tensor

    @classmethod
    def from_shard(
        cls,
        model: GrowingLoopedDecoder,
        shard_path: str | Path,
        max_positions: int = 20000,
        seed: int = 42,
        batch_size: int = 128,
    ) -> MotifPool:
        prompts, targets = unpack_fen_shard(
            shard_path,
            max_positions=max_positions,
            seed=seed,
        )
        embeddings = _extract_embeddings(model, prompts, batch_size=batch_size)
        return cls(
            prompts=prompts.detach().cpu().to(dtype=torch.long),
            targets=targets.detach().cpu().to(dtype=torch.long),
            embeddings=embeddings.detach().float().cpu(),
        )

    def retrieve(
        self,
        prototype: torch.Tensor,
        threshold: float,
        max_k: int = 768,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.prompts.shape[0] == 0 or int(max_k) <= 0:
            return (
                torch.empty((0, FEN_PROMPT_LEN), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )
        proto = F.normalize(prototype.detach().float().cpu().reshape(-1), dim=0, eps=1e-8)
        sims = self.embeddings @ proto
        idx = torch.nonzero(sims > float(threshold), as_tuple=False).flatten()
        if idx.numel() == 0:
            return (
                torch.empty((0, FEN_PROMPT_LEN), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )
        order = torch.argsort(sims[idx], descending=True)
        idx = idx[order[: int(max_k)]]
        return self.prompts[idx], self.targets[idx]


@torch.no_grad()
def _compute_base_last_logits(
    model: GrowingLoopedDecoder,
    prompts: torch.Tensor,
    loops: int = 4,
    batch_size: int = 64,
) -> torch.Tensor:
    device = _model_device(model)
    chunks: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    for start in range(0, prompts.shape[0], bs):
        batch = prompts[start : start + bs].to(device=device, dtype=torch.long)
        logits = model.base(batch, n_loops=loops)
        chunks.append(logits[:, -1, :].detach().float().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _compute_model_last_logits(
    model: GrowingLoopedDecoder,
    prompts: torch.Tensor,
    loops: int = 4,
    batch_size: int = 64,
) -> torch.Tensor:
    if prompts.shape[0] == 0:
        return torch.empty((0, model.cfg.vocab_size), dtype=torch.float32)
    was_training = model.training
    model.eval()
    device = _model_device(model)
    chunks: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    try:
        for start in range(0, prompts.shape[0], bs):
            batch = prompts[start : start + bs].to(device=device, dtype=torch.long)
            logits = model(batch, n_loops=loops)
            chunks.append(logits[:, -1, :].detach().float().cpu())
    finally:
        if was_training:
            model.train()
    return torch.cat(chunks, dim=0)


def _dedup_top_moves(top_moves: list[tuple[str, float]]) -> dict[int, float]:
    best_by_id: dict[int, float] = {}
    for uci, cp in top_moves:
        mid = MOVE_TO_ID.get(uci)
        if mid is None:
            continue
        cp_f = float(cp)
        if mid not in best_by_id or cp_f > best_by_id[mid]:
            best_by_id[mid] = cp_f
    return best_by_id


def _build_soft_target_matrix(
    examples: Sequence[BlunderExample],
    vocab_size: int,
    cp_temp: float,
) -> torch.Tensor:
    """Build float32 soft target probability matrix (N, vocab_size) from Stockfish MultiPV top_moves."""
    temp = max(1e-3, float(cp_temp))
    soft_targets = torch.zeros((len(examples), int(vocab_size)), dtype=torch.float32)
    for row_i, ex in enumerate(examples):
        dedup = _dedup_top_moves(ex.top_moves)
        if len(dedup) >= 2:
            mids = list(dedup.keys())
            cps = torch.tensor([dedup[m] for m in mids], dtype=torch.float32)
            probs = F.softmax((cps - cps.max()) / temp, dim=0)
            soft_targets[row_i, mids] = probs
        else:
            soft_targets[row_i, MOVE_TO_ID[ex.best_move_uci]] = 1.0
    return soft_targets


@torch.no_grad()
def evaluate_sf_distill_set(
    model: GrowingLoopedDecoder,
    examples: Sequence[BlunderExample],
    *,
    loops: int = 4,
    batch_size: int = 32,
    cp_temp: float = 80.0,
) -> dict[str, float]:
    """Evaluate mean soft CE, top-1/top-3 accuracy (%), entropy, and expert activation rate on Stockfish-labeled positions."""
    n_examples = len(examples)
    if n_examples == 0:
        return {
            "sf_val_ce": 0.0,
            "sf_val_top1": 0.0,
            "sf_val_top3": 0.0,
            "sf_val_entropy": 0.0,
            "sf_val_activation_rate": 0.0,
        }

    prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(ex.fen)) for ex in examples],
        dtype=torch.long,
    )
    targets = torch.tensor(
        [MOVE_TO_ID[ex.best_move_uci] for ex in examples],
        dtype=torch.long,
    )
    soft_targets = _build_soft_target_matrix(examples, model.cfg.vocab_size, cp_temp)

    was_training = model.training
    model.eval()
    device = _model_device(model)

    total_ce = 0.0
    total_correct = 0
    total_top3 = 0
    total_entropy = 0.0
    total_activated = 0

    try:
        bs = max(1, int(batch_size))
        for start in range(0, n_examples, bs):
            end = min(n_examples, start + bs)
            batch_x = prompts[start:end].to(device=device, dtype=torch.long)
            batch_y = targets[start:end].to(device=device, dtype=torch.long)
            q_batch = soft_targets[start:end].to(device=device, dtype=torch.float32)
            logits, routing_info = model.forward_with_routing(batch_x, n_loops=loops)
            last_logits = logits[:, -1, :].float()
            log_probs = F.log_softmax(last_logits, dim=-1)
            probs = F.softmax(last_logits, dim=-1)
            per_ex_ce = -(q_batch * log_probs).sum(dim=-1)
            total_ce += float(per_ex_ce.sum().item())
            total_entropy += float((-(probs * log_probs).sum(dim=-1)).sum().item())
            preds = last_logits.argmax(dim=-1)
            total_correct += int((preds == batch_y).sum().item())
            k = min(3, int(last_logits.shape[-1]))
            top3 = torch.topk(last_logits, k=k, dim=-1).indices
            total_top3 += int((top3 == batch_y.unsqueeze(-1)).any(dim=-1).sum().item())
            total_activated += sum(1 for entries in routing_info if len(entries) > 0)
    finally:
        if was_training:
            model.train()

    return {
        "sf_val_ce": total_ce / n_examples,
        "sf_val_top1": 100.0 * total_correct / n_examples,
        "sf_val_top3": 100.0 * total_top3 / n_examples,
        "sf_val_entropy": total_entropy / n_examples,
        "sf_val_activation_rate": total_activated / n_examples,
    }


def _retrieve_fresh_cone_examples(
    pool: Sequence[BlunderExample],
    pool_embs: torch.Tensor,
    prototype: torch.Tensor,
    threshold: float,
    max_k: int,
    sim_slack: float = 0.05,
) -> list[BlunderExample]:
    """Deterministically retrieve up to max_k cone-matched examples from a fresh analyzed pool."""
    if len(pool) == 0 or int(max_k) <= 0:
        return []
    if pool_embs.shape[0] != len(pool):
        raise ValueError(
            f"pool_embs rows ({pool_embs.shape[0]}) != pool len ({len(pool)})"
        )
    embs_norm = F.normalize(pool_embs.detach().float().cpu(), dim=-1, eps=1e-8)
    proto = F.normalize(prototype.detach().float().cpu().reshape(-1), dim=0, eps=1e-8)
    sims = embs_norm @ proto
    cutoff = float(threshold) - float(sim_slack)
    idx = torch.nonzero(sims >= cutoff, as_tuple=False).flatten()
    if idx.numel() == 0:
        return []
    order = torch.argsort(sims[idx], descending=True, stable=True)
    chosen = idx[order[: int(max_k)]].tolist()
    return [pool[int(i)] for i in chosen]


def train_new_experts(
    model: GrowingLoopedDecoder,
    blunders: list[BlunderExample],
    cluster_indices: list[list[int]],
    replay_prompts: torch.Tensor | None = None,
    replay_base_logits: torch.Tensor | None = None,
    steps: int = 40,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    kl_weight: float = 1.0,
    loops: int = 4,
    batch_size: int = 16,
    seed: int = 42,
    cp_temp: float = 80.0,
    motif_prompts: torch.Tensor | None = None,
    motif_targets: torch.Tensor | None = None,
    motif_weight: float = 1.0,
    blunder_weight: float = 1.0,
    motif_kl_weight: float = 0.0,
    motif_ref_logits: torch.Tensor | None = None,
    distill_examples: Sequence[BlunderExample] | None = None,
    distill_weight: float = 0.0,
    distill_kl_weight: float = 0.0,
    distill_ref_logits: torch.Tensor | None = None,
    cp_loss_weighting: bool = False,
    cp_loss_scale: float = 150.0,
    cp_loss_max_mult: float = 2.0,
    best_move_ce_weight: float = 0.0,
) -> dict[str, Any]:
    """Train only currently trainable expert parameters with blunder CE + replay KL regularization."""
    if any(p.requires_grad for p in model.base.parameters()):
        raise RuntimeError("Base model parameters must remain frozen during expert training")

    trainable_params = model.trainable_parameters()
    n_trainable = sum(p.numel() for p in trainable_params)
    use_distill_ce = (
        distill_examples is not None
        and len(distill_examples) > 0
        and float(distill_weight) > 0.0
    )
    use_distill_best_ce = (
        distill_examples is not None
        and len(distill_examples) > 0
        and float(best_move_ce_weight) > 0.0
    )
    use_distill_kl = (
        distill_examples is not None
        and len(distill_examples) > 0
        and float(distill_kl_weight) > 0.0
    )
    use_distill = use_distill_ce or use_distill_best_ce or use_distill_kl
    use_motif_ce = (
        motif_prompts is not None
        and motif_targets is not None
        and motif_prompts.shape[0] > 0
        and float(motif_weight) > 0.0
    )
    use_motif_kl = (
        motif_prompts is not None
        and motif_prompts.shape[0] > 0
        and float(motif_kl_weight) > 0.0
    )
    use_blunder = len(blunders) > 0 and float(blunder_weight) > 0.0
    if n_trainable == 0 or (not use_blunder and not use_distill and not use_motif_ce and not use_motif_kl) or int(steps) <= 0:
        return {
            "steps": 0,
            "skipped_steps": 0,
            "initial_loss": 0.0,
            "final_loss": 0.0,
            "trainable_params": n_trainable,
        }

    blunder_prompts: torch.Tensor | None = None
    blunder_targets: torch.Tensor | None = None
    use_soft_targets = False
    blunder_soft_targets: torch.Tensor | None = None
    if use_blunder:
        selected_indices: list[int] = []
        if cluster_indices:
            seen: set[int] = set()
            for group in cluster_indices:
                for idx in group:
                    if 0 <= idx < len(blunders) and idx not in seen:
                        seen.add(idx)
                        selected_indices.append(idx)
        if not selected_indices:
            selected_indices = list(range(len(blunders)))

        blunder_prompts = torch.tensor(
            [encode_fen_prompt(chess.Board(blunders[i].fen)) for i in selected_indices],
            dtype=torch.long,
        )
        blunder_targets = torch.tensor(
            [MOVE_TO_ID[blunders[i].best_move_uci] for i in selected_indices],
            dtype=torch.long,
        )

        deduped_top_moves = [_dedup_top_moves(blunders[i].top_moves) for i in selected_indices]
        use_soft_targets = any(len(d) >= 2 for d in deduped_top_moves)
        if use_soft_targets:
            blunder_soft_targets = _build_soft_target_matrix(
                [blunders[i] for i in selected_indices],
                model.cfg.vocab_size,
                cp_temp,
            )

    distill_prompts: torch.Tensor | None = None
    distill_soft_targets: torch.Tensor | None = None
    distill_best_targets: torch.Tensor | None = None
    distill_weights: torch.Tensor | None = None
    if use_distill:
        assert distill_examples is not None
        distill_prompts = torch.tensor(
            [encode_fen_prompt(chess.Board(ex.fen)) for ex in distill_examples],
            dtype=torch.long,
        )
        if use_distill_ce:
            distill_soft_targets = _build_soft_target_matrix(
                distill_examples,
                model.cfg.vocab_size,
                cp_temp,
            )
        if use_distill_best_ce:
            distill_best_targets = torch.tensor(
                [MOVE_TO_ID[ex.best_move_uci] for ex in distill_examples],
                dtype=torch.long,
            )
        if use_distill_ce or use_distill_best_ce:
            scale = max(1e-6, float(cp_loss_scale))
            max_mult = max(0.0, float(cp_loss_max_mult))
            distill_weights = torch.tensor(
                [
                    1.0 + max(0.0, min(max_mult, max(0.0, float(ex.cp_loss)) / scale))
                    for ex in distill_examples
                ],
                dtype=torch.float32,
            )
        if use_distill_kl:
            if distill_ref_logits is not None:
                if distill_ref_logits.shape[0] != len(distill_examples):
                    raise ValueError(
                        f"distill_ref_logits rows ({distill_ref_logits.shape[0]}) != distill_examples len ({len(distill_examples)})"
                    )
                distill_ref_logits = distill_ref_logits.detach().float().cpu()
            else:
                distill_ref_logits = _compute_base_last_logits(
                    model,
                    distill_prompts,
                    loops=loops,
                    batch_size=max(1, int(batch_size)),
                )

    use_replay = (
        replay_prompts is not None
        and replay_prompts.numel() > 0
        and float(kl_weight) > 0.0
    )
    if use_replay:
        assert replay_prompts is not None
        if replay_base_logits is None:
            replay_base_logits = _compute_base_last_logits(
                model, replay_prompts, loops=loops, batch_size=max(1, int(batch_size))
            )
        else:
            replay_base_logits = replay_base_logits.detach().float().cpu()

    if use_motif_kl:
        assert motif_prompts is not None
        if motif_ref_logits is None:
            motif_ref_logits = _compute_base_last_logits(
                model, motif_prompts, loops=loops, batch_size=max(1, int(batch_size))
            )
        else:
            if motif_ref_logits.shape[0] != motif_prompts.shape[0]:
                raise ValueError(
                    f"motif_ref_logits rows ({motif_ref_logits.shape[0]}) != motif_prompts rows ({motif_prompts.shape[0]})"
                )
            motif_ref_logits = motif_ref_logits.detach().float().cpu()

    device = _model_device(model)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(steps)),
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    n_b = int(blunder_prompts.shape[0]) if use_blunder and blunder_prompts is not None else 0
    bs = max(1, int(batch_size))
    n_r = int(replay_prompts.shape[0]) if use_replay and replay_prompts is not None else 0
    n_m = (
        int(motif_prompts.shape[0])
        if (use_motif_ce or use_motif_kl) and motif_prompts is not None
        else 0
    )
    n_d = int(distill_prompts.shape[0]) if use_distill and distill_prompts is not None else 0

    model.train()
    model.base.eval()
    initial_loss = 0.0
    final_loss = 0.0
    skipped_steps = 0

    for step_idx in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        loss: torch.Tensor | None = None

        if use_blunder and blunder_prompts is not None and blunder_targets is not None:
            if n_b <= bs:
                b_idx = torch.arange(n_b, dtype=torch.long)
            else:
                b_idx = torch.randint(0, n_b, (bs,), generator=gen)

            bx = blunder_prompts[b_idx].to(device=device, dtype=torch.long)
            by = blunder_targets[b_idx].to(device=device, dtype=torch.long)

            logits = model(bx, n_loops=loops)
            last_logits = logits[:, -1, :].float()
            if use_soft_targets and blunder_soft_targets is not None:
                q_batch = blunder_soft_targets[b_idx].to(device=device, dtype=torch.float32)
                blunder_loss = -(q_batch * F.log_softmax(last_logits, dim=-1)).sum(dim=-1).mean()
            else:
                blunder_loss = F.cross_entropy(last_logits, by)

            loss = blunder_loss if float(blunder_weight) == 1.0 else float(blunder_weight) * blunder_loss

        if use_distill and distill_prompts is not None:
            if n_d <= bs:
                d_idx = torch.arange(n_d, dtype=torch.long)
            else:
                d_idx = torch.randint(0, n_d, (bs,), generator=gen)
            dx = distill_prompts[d_idx].to(device=device, dtype=torch.long)
            student_d = model(dx, n_loops=loops)[:, -1, :].float()
            if use_distill_ce and distill_soft_targets is not None:
                q_d = distill_soft_targets[d_idx].to(device=device, dtype=torch.float32)
                per_ex_ce = -(q_d * F.log_softmax(student_d, dim=-1)).sum(dim=-1)
                if cp_loss_weighting and distill_weights is not None:
                    w_d = distill_weights[d_idx].to(device=device, dtype=torch.float32)
                    distill_ce = (per_ex_ce * w_d).sum() / w_d.sum().clamp_min(1e-8)
                else:
                    distill_ce = per_ex_ce.mean()
                d_term = float(distill_weight) * distill_ce
                loss = d_term if loss is None else (loss + d_term)
            if use_distill_best_ce and distill_best_targets is not None:
                db_y = distill_best_targets[d_idx].to(device=device, dtype=torch.long)
                if cp_loss_weighting and distill_weights is not None:
                    w_d = distill_weights[d_idx].to(device=device, dtype=torch.float32)
                    hard_ce = (
                        F.cross_entropy(student_d, db_y, reduction="none") * w_d
                    ).sum() / w_d.sum().clamp_min(1e-8)
                else:
                    hard_ce = F.cross_entropy(student_d, db_y)
                db_term = float(best_move_ce_weight) * hard_ce
                loss = db_term if loss is None else (loss + db_term)
            if use_distill_kl and distill_ref_logits is not None:
                ref_d = distill_ref_logits[d_idx].to(device=device, dtype=torch.float32)
                distill_kl = F.kl_div(
                    F.log_softmax(student_d, dim=-1),
                    F.softmax(ref_d, dim=-1),
                    reduction="batchmean",
                )
                d_kl_term = float(distill_kl_weight) * distill_kl
                loss = d_kl_term if loss is None else (loss + d_kl_term)

        if (use_motif_ce or use_motif_kl) and motif_prompts is not None:
            if n_m <= bs:
                m_idx = torch.arange(n_m, dtype=torch.long)
            else:
                m_idx = torch.randint(0, n_m, (bs,), generator=gen)
            mx = motif_prompts[m_idx].to(device=device, dtype=torch.long)
            student_m = model(mx, n_loops=loops)[:, -1, :].float()
            if use_motif_ce and motif_targets is not None:
                my = motif_targets[m_idx].to(device=device, dtype=torch.long)
                m_term = float(motif_weight) * F.cross_entropy(student_m, my)
                loss = m_term if loss is None else (loss + m_term)
            if use_motif_kl and motif_ref_logits is not None:
                ref_m = motif_ref_logits[m_idx].to(device=device, dtype=torch.float32)
                motif_kl = F.kl_div(
                    F.log_softmax(student_m, dim=-1),
                    F.softmax(ref_m, dim=-1),
                    reduction="batchmean",
                )
                m_kl_term = float(motif_kl_weight) * motif_kl
                loss = m_kl_term if loss is None else (loss + m_kl_term)

        if use_replay and replay_prompts is not None and replay_base_logits is not None:
            if n_r <= bs:
                r_idx = torch.arange(n_r, dtype=torch.long)
            else:
                r_idx = torch.randint(0, n_r, (bs,), generator=gen)
            rx = replay_prompts[r_idx].to(device=device, dtype=torch.long)
            base_r = replay_base_logits[r_idx].to(device=device, dtype=torch.float32)
            student_r = model(rx, n_loops=loops)[:, -1, :].float()
            kl = F.kl_div(
                F.log_softmax(student_r, dim=-1),
                F.softmax(base_r, dim=-1),
                reduction="batchmean",
            )
            r_term = float(kl_weight) * kl
            loss = r_term if loss is None else (loss + r_term)

        assert loss is not None

        loss_val = float(loss.detach().item())
        if step_idx == 0:
            initial_loss = loss_val
        final_loss = loss_val

        if not loss.requires_grad:
            skipped_steps += 1
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()

    return {
        "steps": int(steps),
        "skipped_steps": skipped_steps,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "trainable_params": n_trainable,
    }


@dataclass
class GenerationConfig:
    generation: int = 1
    n_games: int = 6
    opp_elo: int | None = 1320
    skill_level: int | None = None
    loops: int = 4
    temp: float = 0.15
    blunder_cp: float = 150.0
    play_time_s: float = 0.05
    analyze_time_s: float = 0.05
    max_plies: int = 120
    max_clusters: int = 2
    min_cluster_size: int = 2
    rank: int = 8
    alpha: float | None = None
    min_threshold: float = 0.45
    max_threshold: float = 0.92
    threshold_margin: float = 0.05
    train_steps: int = 40
    lr: float = 5e-3
    weight_decay: float = 1e-4
    kl_weight: float = 1.0
    batch_size: int = 16
    forget_limit: float = 0.02
    min_blunder_acc_gain: float = 0.0
    seed: int = 42
    multipv: int = 1
    cp_temp: float = 80.0
    motif_neighbors: int = 768
    motif_weight: float = 1.0
    motif_kl_weight: float = 0.0
    blunder_weight: float = 1.0
    novelty_max_sim: float = 0.95
    cumulative_forget_limit: float | None = None
    require_val_improve: bool = False
    accum_blunders: bool = False
    max_accum_blunders: int = 256
    filter_covered_blunders: bool = False
    candidate_clusters: int = 0
    sparring_workers: int = 1
    diverse_openings: bool = False
    use_fresh_distill: bool = False
    fresh_distill_k: int = 512
    fresh_distill_weight: float = 1.5
    fresh_distill_kl_weight: float = 1.0
    cp_loss_weighting: bool = True
    max_fresh_pool: int = 4096
    best_move_ce_weight: float = 0.0
    require_sf_top1_non_regress: bool = False
    max_sf_entropy_delta: float | None = None


@torch.no_grad()
def _collect_unresolved_blunders(
    model: GrowingLoopedDecoder,
    blunders: list[BlunderExample],
    loops: int = 4,
    batch_size: int = 32,
    max_count: int = 256,
) -> list[BlunderExample]:
    """Return blunders whose legal-masked top-1 prediction still differs from best_move_uci."""
    if not blunders or int(max_count) <= 0:
        return []
    boards = [chess.Board(b.fen) for b in blunders]
    prompts = torch.tensor(
        [encode_fen_prompt(board) for board in boards],
        dtype=torch.long,
    )
    targets = [MOVE_TO_ID[b.best_move_uci] for b in blunders]
    legal_lists = [legal_move_ids(board) for board in boards]

    was_training = model.training
    model.eval()
    device = _model_device(model)
    unresolved: list[BlunderExample] = []
    try:
        bs = max(1, int(batch_size))
        for start in range(0, len(blunders), bs):
            end = min(len(blunders), start + bs)
            batch_x = prompts[start:end].to(device=device, dtype=torch.long)
            last_logits_cpu = model(batch_x, n_loops=loops)[:, -1, :].detach().float().cpu()
            for local_i, global_i in enumerate(range(start, end)):
                legal_ids = legal_lists[global_i]
                if not legal_ids:
                    unresolved.append(blunders[global_i])
                else:
                    best_legal_idx = int(torch.argmax(last_logits_cpu[local_i, legal_ids]).item())
                    if legal_ids[best_legal_idx] != targets[global_i]:
                        unresolved.append(blunders[global_i])
                if len(unresolved) >= int(max_count):
                    return unresolved
    finally:
        if was_training:
            model.train()
    return unresolved


def _append_ledger_record(output_dir: Path, record: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = output_dir / "generations.jsonl"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=True) + "\n")
    return ledger_path


def run_generation(
    model: GrowingLoopedDecoder,
    engine: EngineAdapter,
    output_dir: str | Path,
    cfg: GenerationConfig,
    val_prompts: torch.Tensor,
    val_targets: torch.Tensor,
    replay_prompts: torch.Tensor | None = None,
    replay_base_logits: torch.Tensor | None = None,
    base_meta: dict[str, Any] | None = None,
    analyzer: EngineAdapter | None = None,
    gen0_val_nll: float | None = None,
    motif_pool: MotifPool | None = None,
    prior_blunders: list[BlunderExample] | None = None,
    unresolved_out: list[BlunderExample] | None = None,
    fresh_pool: list[BlunderExample] | None = None,
    sf_val_examples: Sequence[BlunderExample] | None = None,
) -> dict[str, Any]:
    """Run one sparring -> blunder-mining -> expert-spawning -> training -> Commit Gate generation."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    model.freeze_all()

    sparring = run_sparring_match(
        model=model,
        engine=engine,
        n_games=cfg.n_games,
        opp_elo=cfg.opp_elo,
        skill_level=cfg.skill_level,
        loops=cfg.loops,
        temp=cfg.temp,
        blunder_cp=cfg.blunder_cp,
        play_time_s=cfg.play_time_s,
        analyze_time_s=cfg.analyze_time_s,
        max_plies=cfg.max_plies,
        seed=cfg.seed,
        openings=(DIVERSE_OPENINGS if cfg.diverse_openings else None),
        analyzer=analyzer,
        multipv=cfg.multipv,
        workers=cfg.sparring_workers,
    )

    sf_val_fens: set[str] = {ex.fen for ex in sf_val_examples} if sf_val_examples else set()

    if fresh_pool is not None:
        combined_fresh = list(fresh_pool) + list(sparring.analyzed_positions)
        dedup_rev: list[BlunderExample] = []
        seen_fresh_fens: set[str] = set()
        cap_fresh = max(1, int(cfg.max_fresh_pool))
        for ex in reversed(combined_fresh):
            if ex.fen not in seen_fresh_fens and ex.fen not in sf_val_fens:
                seen_fresh_fens.add(ex.fen)
                dedup_rev.append(ex)
                if len(dedup_rev) >= cap_fresh:
                    break
        dedup_rev.reverse()
        fresh_pool.clear()
        fresh_pool.extend(dedup_rev)

    if cfg.accum_blunders and prior_blunders:
        combined_blunders: list[BlunderExample] = []
        seen_fens: set[str] = set()
        cap = max(1, int(cfg.max_accum_blunders))
        for b in list(sparring.blunders) + list(prior_blunders):
            if b.fen not in seen_fens:
                seen_fens.add(b.fen)
                combined_blunders.append(b)
                if len(combined_blunders) >= cap:
                    break
        active_blunders = combined_blunders
    else:
        active_blunders = list(sparring.blunders)

    val_before = evaluate_fen_dataset(
        model, val_prompts, val_targets, loops=cfg.loops, batch_size=max(1, cfg.batch_size)
    )
    blunder_before = evaluate_blunders(
        model, active_blunders, loops=cfg.loops, batch_size=max(1, cfg.batch_size)
    )
    has_sf_val = sf_val_examples is not None and len(sf_val_examples) > 0
    sf_val_before: dict[str, float] | None = None
    if has_sf_val:
        assert sf_val_examples is not None
        sf_val_before = evaluate_sf_distill_set(
            model,
            sf_val_examples,
            loops=cfg.loops,
            batch_size=max(1, cfg.batch_size),
            cp_temp=cfg.cp_temp,
        )

    match_wdl = f"{sparring.wins}-{sparring.draws}-{sparring.losses}"

    if len(active_blunders) == 0:
        if unresolved_out is not None:
            unresolved_out.clear()
        record: dict[str, Any] = {
            "generation": int(cfg.generation),
            "total_params": model.total_params(),
            "base_params": model.base_params(),
            "expert_params": model.expert_params(),
            "expert_count": len(model.experts),
            "games_played": len(sparring.games),
            "blunders_mined": 0,
            "uncovered_blunders": 0,
            "blunder_fix_acc_before": blunder_before["blunder_fix_acc"],
            "blunder_fix_acc_after": blunder_before["blunder_fix_acc"],
            "val_nll_before": val_before["val_nll"],
            "val_nll_after": val_before["val_nll"],
            "val_nll_delta": 0.0,
            "gen0_val_nll_delta": (
                float(val_before["val_nll"] - gen0_val_nll)
                if gen0_val_nll is not None
                else None
            ),
            "val_top1_acc_before": val_before["val_top1_acc"],
            "val_top1_acc_after": val_before["val_top1_acc"],
            "expert_activation_rate_val": val_before["expert_activation_rate"],
            "motif_neighbors_used": 0,
            "motif_val_before": None,
            "motif_val_after": None,
            "motif_val_delta": None,
            "fresh_distill_used": 0,
            "sf_val_ce_before": sf_val_before["sf_val_ce"] if sf_val_before is not None else None,
            "sf_val_ce_after": sf_val_before["sf_val_ce"] if sf_val_before is not None else None,
            "sf_val_ce_delta": 0.0 if sf_val_before is not None else None,
            "sf_val_top1_before": sf_val_before["sf_val_top1"] if sf_val_before is not None else None,
            "sf_val_top1_after": sf_val_before["sf_val_top1"] if sf_val_before is not None else None,
            "sf_val_top3_before": sf_val_before["sf_val_top3"] if sf_val_before is not None else None,
            "sf_val_top3_after": sf_val_before["sf_val_top3"] if sf_val_before is not None else None,
            "sf_val_entropy_before": sf_val_before["sf_val_entropy"] if sf_val_before is not None else None,
            "sf_val_entropy_after": sf_val_before["sf_val_entropy"] if sf_val_before is not None else None,
            "sf_val_entropy_delta": 0.0 if sf_val_before is not None else None,
            "sf_motif_val_ce_before": None,
            "sf_motif_val_ce_after": None,
            "sf_motif_val_ce_delta": None,
            "skipped_train_steps": 0,
            "match_wdl": match_wdl,
            "match_score": sparring.score,
            "est_elo": sparring.est_elo,
            "avg_ms_per_move": sparring.avg_ms_per_move,
            "committed": False,
            "rollback_reason": "no_blunders_mined",
            "checkpoint_path": None,
        }
        _append_ledger_record(out_dir, record)
        return record

    blunder_prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(b.fen)) for b in active_blunders],
        dtype=torch.long,
    )
    blunder_embs = _extract_embeddings(model, blunder_prompts, batch_size=max(1, cfg.batch_size))
    uncovered_indices = list(range(len(active_blunders)))
    is_filtered = False
    if cfg.filter_covered_blunders and len(model.experts) > 0:
        with torch.no_grad():
            _, top_gates, _ = model.route(
                blunder_embs.to(device=_model_device(model), dtype=torch.float32)
            )
        if top_gates.numel() > 0:
            uncovered_mask = (top_gates.max(dim=-1).values <= 0.0).detach().cpu()
            uncovered_indices = torch.nonzero(uncovered_mask, as_tuple=False).flatten().tolist()
            is_filtered = True
        if len(uncovered_indices) == 0:
            if unresolved_out is not None:
                unresolved_out.clear()
                unresolved_out.extend(
                    _collect_unresolved_blunders(
                        model,
                        active_blunders,
                        loops=cfg.loops,
                        batch_size=max(1, cfg.batch_size),
                        max_count=cfg.max_accum_blunders,
                    )
                )
            record = {
                "generation": int(cfg.generation),
                "total_params": model.total_params(),
                "base_params": model.base_params(),
                "expert_params": model.expert_params(),
                "expert_count": len(model.experts),
                "games_played": len(sparring.games),
                "blunders_mined": len(active_blunders),
                "uncovered_blunders": 0,
                "blunder_fix_acc_before": blunder_before["blunder_fix_acc"],
                "blunder_fix_acc_after": blunder_before["blunder_fix_acc"],
                "val_nll_before": val_before["val_nll"],
                "val_nll_after": val_before["val_nll"],
                "val_nll_delta": 0.0,
                "gen0_val_nll_delta": (
                    float(val_before["val_nll"] - gen0_val_nll)
                    if gen0_val_nll is not None
                    else None
                ),
                "val_top1_acc_before": val_before["val_top1_acc"],
                "val_top1_acc_after": val_before["val_top1_acc"],
                "expert_activation_rate_val": val_before["expert_activation_rate"],
                "motif_neighbors_used": 0,
                "motif_val_before": None,
                "motif_val_after": None,
                "motif_val_delta": None,
                "fresh_distill_used": 0,
                "sf_val_ce_before": sf_val_before["sf_val_ce"] if sf_val_before is not None else None,
                "sf_val_ce_after": sf_val_before["sf_val_ce"] if sf_val_before is not None else None,
                "sf_val_ce_delta": 0.0 if sf_val_before is not None else None,
                "sf_val_top1_before": sf_val_before["sf_val_top1"] if sf_val_before is not None else None,
                "sf_val_top1_after": sf_val_before["sf_val_top1"] if sf_val_before is not None else None,
                "sf_val_top3_before": sf_val_before["sf_val_top3"] if sf_val_before is not None else None,
                "sf_val_top3_after": sf_val_before["sf_val_top3"] if sf_val_before is not None else None,
                "sf_val_entropy_before": sf_val_before["sf_val_entropy"] if sf_val_before is not None else None,
                "sf_val_entropy_after": sf_val_before["sf_val_entropy"] if sf_val_before is not None else None,
                "sf_val_entropy_delta": 0.0 if sf_val_before is not None else None,
                "sf_motif_val_ce_before": None,
                "sf_motif_val_ce_after": None,
                "sf_motif_val_ce_delta": None,
                "skipped_train_steps": 0,
                "match_wdl": match_wdl,
                "match_score": sparring.score,
                "est_elo": sparring.est_elo,
                "avg_ms_per_move": sparring.avg_ms_per_move,
                "committed": False,
                "rollback_reason": "no_novel_motifs",
                "checkpoint_path": None,
            }
            _append_ledger_record(out_dir, record)
            return record

    replay_embs: torch.Tensor | None = None
    if replay_prompts is not None and replay_prompts.numel() > 0:
        replay_embs = _extract_embeddings(model, replay_prompts, batch_size=max(1, cfg.batch_size))

    cluster_embs = blunder_embs[uncovered_indices] if is_filtered else blunder_embs
    k_cand = (
        max(int(cfg.max_clusters), int(cfg.candidate_clusters))
        if int(cfg.candidate_clusters) > 0
        else int(cfg.max_clusters)
    )
    clusters = cluster_blunders_and_calibrate(
        cluster_embs,
        max_clusters=k_cand,
        min_cluster_size=cfg.min_cluster_size,
        min_threshold=cfg.min_threshold,
        max_threshold=cfg.max_threshold,
        threshold_margin=cfg.threshold_margin,
        replay_embeddings=replay_embs,
        seed=cfg.seed,
    )
    for cluster in clusters:
        cluster["indices"] = [int(uncovered_indices[i]) for i in cluster["indices"]]
    clusters = sorted(clusters, key=lambda c: len(c["indices"]), reverse=True)

    novel_clusters: list[dict[str, Any]] = []
    accepted_protos: list[torch.Tensor] = []
    max_accept = max(1, int(cfg.max_clusters))
    for cluster in clusters:
        if len(novel_clusters) >= max_accept:
            break
        proto = F.normalize(
            cluster["prototype"].detach().float().cpu().reshape(-1),
            dim=0,
            eps=1e-8,
        )
        if float(cfg.novelty_max_sim) < 1.0:
            sim_existing = model.max_prototype_similarity(proto)
            sim_batch = max(
                (float((p @ proto).item()) for p in accepted_protos),
                default=-1.0,
            )
            if max(sim_existing, sim_batch) > float(cfg.novelty_max_sim):
                continue
        novel_clusters.append(cluster)
        accepted_protos.append(proto)

    if len(novel_clusters) == 0:
        if unresolved_out is not None:
            unresolved_out.clear()
            unresolved_out.extend(
                _collect_unresolved_blunders(
                    model,
                    active_blunders,
                    loops=cfg.loops,
                    batch_size=max(1, cfg.batch_size),
                    max_count=cfg.max_accum_blunders,
                )
            )
        record = {
            "generation": int(cfg.generation),
            "total_params": model.total_params(),
            "base_params": model.base_params(),
            "expert_params": model.expert_params(),
            "expert_count": len(model.experts),
            "games_played": len(sparring.games),
            "blunders_mined": len(active_blunders),
            "uncovered_blunders": len(uncovered_indices),
            "blunder_fix_acc_before": blunder_before["blunder_fix_acc"],
            "blunder_fix_acc_after": blunder_before["blunder_fix_acc"],
            "val_nll_before": val_before["val_nll"],
            "val_nll_after": val_before["val_nll"],
            "val_nll_delta": 0.0,
            "gen0_val_nll_delta": (
                float(val_before["val_nll"] - gen0_val_nll)
                if gen0_val_nll is not None
                else None
            ),
            "val_top1_acc_before": val_before["val_top1_acc"],
            "val_top1_acc_after": val_before["val_top1_acc"],
            "expert_activation_rate_val": val_before["expert_activation_rate"],
            "motif_neighbors_used": 0,
            "motif_val_before": None,
            "motif_val_after": None,
            "motif_val_delta": None,
            "fresh_distill_used": 0,
            "sf_val_ce_before": sf_val_before["sf_val_ce"] if sf_val_before is not None else None,
            "sf_val_ce_after": sf_val_before["sf_val_ce"] if sf_val_before is not None else None,
            "sf_val_ce_delta": 0.0 if sf_val_before is not None else None,
            "sf_val_top1_before": sf_val_before["sf_val_top1"] if sf_val_before is not None else None,
            "sf_val_top1_after": sf_val_before["sf_val_top1"] if sf_val_before is not None else None,
            "sf_val_top3_before": sf_val_before["sf_val_top3"] if sf_val_before is not None else None,
            "sf_val_top3_after": sf_val_before["sf_val_top3"] if sf_val_before is not None else None,
            "sf_val_entropy_before": sf_val_before["sf_val_entropy"] if sf_val_before is not None else None,
            "sf_val_entropy_after": sf_val_before["sf_val_entropy"] if sf_val_before is not None else None,
            "sf_val_entropy_delta": 0.0 if sf_val_before is not None else None,
            "sf_motif_val_ce_before": None,
            "sf_motif_val_ce_after": None,
            "sf_motif_val_ce_delta": None,
            "skipped_train_steps": 0,
            "match_wdl": match_wdl,
            "match_score": sparring.score,
            "est_elo": sparring.est_elo,
            "avg_ms_per_move": sparring.avg_ms_per_move,
            "committed": False,
            "rollback_reason": "no_novel_motifs",
            "checkpoint_path": None,
        }
        _append_ledger_record(out_dir, record)
        return record

    motif_prompts: torch.Tensor | None = None
    motif_targets: torch.Tensor | None = None
    motif_neighbors_used = 0
    if motif_pool is not None and int(cfg.motif_neighbors) > 0:
        per_cluster_k = max(1, int(cfg.motif_neighbors) // len(novel_clusters))
        mp_list: list[torch.Tensor] = []
        mt_list: list[torch.Tensor] = []
        for cluster in novel_clusters:
            mp, mt = motif_pool.retrieve(
                cluster["prototype"],
                cluster["threshold"],
                max_k=per_cluster_k,
            )
            if mp.shape[0] > 0:
                mp_list.append(mp)
                mt_list.append(mt)
        if mp_list:
            motif_prompts = torch.cat(mp_list, dim=0)
            motif_targets = torch.cat(mt_list, dim=0)
            motif_neighbors_used = int(motif_prompts.shape[0])

    motif_ref_logits: torch.Tensor | None = None
    if (
        motif_prompts is not None
        and motif_prompts.shape[0] > 0
        and float(cfg.motif_kl_weight) > 0.0
    ):
        motif_ref_logits = _compute_model_last_logits(
            model,
            motif_prompts,
            loops=cfg.loops,
            batch_size=max(1, cfg.batch_size),
        )

    motif_val_prompts: torch.Tensor | None = None
    motif_val_targets: torch.Tensor | None = None
    motif_val_before: float | None = None
    if val_prompts.shape[0] > 0:
        val_embs = _extract_embeddings(model, val_prompts, batch_size=max(1, cfg.batch_size))
        matched_mask = torch.zeros(val_prompts.shape[0], dtype=torch.bool)
        for proto, cluster in zip(accepted_protos, novel_clusters):
            matched_mask |= (val_embs @ proto) > float(cluster["threshold"])
        if bool(matched_mask.any()):
            motif_val_prompts = val_prompts[matched_mask]
            motif_val_targets = val_targets[matched_mask]
            motif_val_before = float(
                evaluate_fen_dataset(
                    model,
                    motif_val_prompts,
                    motif_val_targets,
                    loops=cfg.loops,
                    batch_size=max(1, cfg.batch_size),
                )["val_nll"]
            )

    distill_examples: list[BlunderExample] = []
    distill_ref_logits: torch.Tensor | None = None
    if (
        cfg.use_fresh_distill
        and fresh_pool is not None
        and len(fresh_pool) > 0
        and int(cfg.fresh_distill_k) > 0
    ):
        fresh_prompts = torch.tensor(
            [encode_fen_prompt(chess.Board(ex.fen)) for ex in fresh_pool],
            dtype=torch.long,
        )
        fresh_embs = _extract_embeddings(
            model, fresh_prompts, batch_size=max(1, cfg.batch_size)
        )
        per_cluster_dk = max(1, int(cfg.fresh_distill_k) // len(novel_clusters))
        seen_distill_fens: set[str] = set()
        for cluster in novel_clusters:
            retrieved = _retrieve_fresh_cone_examples(
                fresh_pool,
                fresh_embs,
                cluster["prototype"],
                cluster["threshold"],
                max_k=per_cluster_dk,
            )
            for ex in retrieved:
                if ex.fen not in seen_distill_fens and ex.fen not in sf_val_fens:
                    seen_distill_fens.add(ex.fen)
                    distill_examples.append(ex)
        if distill_examples and float(cfg.fresh_distill_kl_weight) > 0.0:
            distill_prompts_pre = torch.tensor(
                [encode_fen_prompt(chess.Board(ex.fen)) for ex in distill_examples],
                dtype=torch.long,
            )
            distill_ref_logits = _compute_model_last_logits(
                model,
                distill_prompts_pre,
                loops=cfg.loops,
                batch_size=max(1, cfg.batch_size),
            )
    fresh_distill_used = len(distill_examples)

    sf_motif_val_examples: list[BlunderExample] = []
    sf_motif_val_ce_before: float | None = None
    if has_sf_val:
        assert sf_val_examples is not None
        sf_val_prompts = torch.tensor(
            [encode_fen_prompt(chess.Board(ex.fen)) for ex in sf_val_examples],
            dtype=torch.long,
        )
        sf_val_embs = _extract_embeddings(
            model, sf_val_prompts, batch_size=max(1, cfg.batch_size)
        )
        sf_matched_mask = torch.zeros(len(sf_val_examples), dtype=torch.bool)
        for proto, cluster in zip(accepted_protos, novel_clusters):
            sf_matched_mask |= (sf_val_embs @ proto) > float(cluster["threshold"])
        if bool(sf_matched_mask.any()):
            sf_motif_val_examples = [
                sf_val_examples[i]
                for i in torch.nonzero(sf_matched_mask, as_tuple=False).flatten().tolist()
            ]
            sf_motif_val_ce_before = float(
                evaluate_sf_distill_set(
                    model,
                    sf_motif_val_examples,
                    loops=cfg.loops,
                    batch_size=max(1, cfg.batch_size),
                    cp_temp=cfg.cp_temp,
                )["sf_val_ce"]
            )

    pre_expert_count = len(model.experts)
    with torch.random.fork_rng(devices=[]):
        for idx, cluster in enumerate(novel_clusters):
            torch.manual_seed(int(cfg.seed) + 1009 * int(cfg.generation) + 17 * idx)
            model.spawn_expert(
                prototype=cluster["prototype"],
                threshold=cluster["threshold"],
                rank=cfg.rank,
                alpha=cfg.alpha,
                name=f"gen{cfg.generation}_skill{idx}",
                generation=cfg.generation,
                n_samples=len(cluster["indices"]),
            )

    # Ensure ALL experts spawned in this generation are trainable while base + prior experts stay frozen.
    model.freeze_all()
    for exp in model.experts[pre_expert_count:]:
        for param in exp.parameters():
            param.requires_grad = True

    train_stats = train_new_experts(
        model=model,
        blunders=active_blunders,
        cluster_indices=[c["indices"] for c in novel_clusters],
        replay_prompts=replay_prompts,
        replay_base_logits=replay_base_logits,
        steps=cfg.train_steps,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        kl_weight=cfg.kl_weight,
        loops=cfg.loops,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        cp_temp=cfg.cp_temp,
        motif_prompts=motif_prompts,
        motif_targets=motif_targets,
        motif_weight=cfg.motif_weight,
        blunder_weight=cfg.blunder_weight,
        motif_kl_weight=cfg.motif_kl_weight,
        motif_ref_logits=motif_ref_logits,
        distill_examples=distill_examples if (cfg.use_fresh_distill and distill_examples) else None,
        distill_weight=cfg.fresh_distill_weight if (cfg.use_fresh_distill and distill_examples) else 0.0,
        distill_kl_weight=cfg.fresh_distill_kl_weight if (cfg.use_fresh_distill and distill_examples) else 0.0,
        distill_ref_logits=distill_ref_logits if (cfg.use_fresh_distill and distill_examples) else None,
        cp_loss_weighting=cfg.cp_loss_weighting,
        best_move_ce_weight=cfg.best_move_ce_weight if (cfg.use_fresh_distill and distill_examples) else 0.0,
    )
    skipped_train_steps = int(train_stats["skipped_steps"])

    model.eval()
    model.freeze_all()

    blunder_after = evaluate_blunders(
        model, active_blunders, loops=cfg.loops, batch_size=max(1, cfg.batch_size)
    )
    val_after = evaluate_fen_dataset(
        model, val_prompts, val_targets, loops=cfg.loops, batch_size=max(1, cfg.batch_size)
    )
    val_nll_delta = float(val_after["val_nll"] - val_before["val_nll"])
    gen0_val_nll_delta = (
        float(val_after["val_nll"] - gen0_val_nll) if gen0_val_nll is not None else None
    )

    motif_val_after: float | None = None
    motif_val_delta: float | None = None
    motif_val_improved = False
    if (
        motif_val_prompts is not None
        and motif_val_targets is not None
        and motif_val_before is not None
    ):
        motif_val_after = float(
            evaluate_fen_dataset(
                model,
                motif_val_prompts,
                motif_val_targets,
                loops=cfg.loops,
                batch_size=max(1, cfg.batch_size),
            )["val_nll"]
        )
        motif_val_delta = float(motif_val_after - motif_val_before)
        motif_val_improved = bool(motif_val_after < motif_val_before)

    sf_val_after: dict[str, float] | None = None
    sf_val_ce_delta: float | None = None
    sf_val_entropy_delta: float | None = None
    if has_sf_val and sf_val_before is not None:
        assert sf_val_examples is not None
        sf_val_after = evaluate_sf_distill_set(
            model,
            sf_val_examples,
            loops=cfg.loops,
            batch_size=max(1, cfg.batch_size),
            cp_temp=cfg.cp_temp,
        )
        sf_val_ce_delta = float(sf_val_after["sf_val_ce"] - sf_val_before["sf_val_ce"])
        sf_val_entropy_delta = float(
            sf_val_after["sf_val_entropy"] - sf_val_before["sf_val_entropy"]
        )

    sf_motif_val_ce_after: float | None = None
    sf_motif_val_ce_delta: float | None = None
    if sf_motif_val_examples and sf_motif_val_ce_before is not None:
        sf_motif_val_ce_after = float(
            evaluate_sf_distill_set(
                model,
                sf_motif_val_examples,
                loops=cfg.loops,
                batch_size=max(1, cfg.batch_size),
                cp_temp=cfg.cp_temp,
            )["sf_val_ce"]
        )
        sf_motif_val_ce_delta = float(sf_motif_val_ce_after - sf_motif_val_ce_before)

    sf_val_improved = bool(
        has_sf_val
        and (
            (sf_val_ce_delta is not None and sf_val_ce_delta < 0.0)
            or (sf_motif_val_ce_delta is not None and sf_motif_val_ce_delta < 0.0)
        )
    )

    acc_improved = (
        blunder_after["blunder_fix_acc"]
        > blunder_before["blunder_fix_acc"] + float(cfg.min_blunder_acc_gain)
    )
    within_forget = val_nll_delta <= float(cfg.forget_limit)
    within_cumulative_forget = (
        True
        if (gen0_val_nll is None or cfg.cumulative_forget_limit is None)
        else (val_after["val_nll"] <= float(gen0_val_nll) + float(cfg.cumulative_forget_limit))
    )
    val_improved_ok = (
        True
        if not cfg.require_val_improve
        else (val_nll_delta < 0.0 or motif_val_improved or sf_val_improved)
    )
    sf_top1_ok = (
        True
        if (
            not cfg.require_sf_top1_non_regress
            or not has_sf_val
            or sf_val_before is None
            or sf_val_after is None
        )
        else (
            sf_val_after["sf_val_top1"] >= sf_val_before["sf_val_top1"] - 1e-9
            and sf_val_after["sf_val_top3"] >= sf_val_before["sf_val_top3"] - 1e-9
        )
    )
    sf_entropy_ok = (
        True
        if (
            cfg.max_sf_entropy_delta is None
            or not has_sf_val
            or sf_val_entropy_delta is None
        )
        else (sf_val_entropy_delta <= float(cfg.max_sf_entropy_delta))
    )

    committed = bool(
        acc_improved
        and within_forget
        and within_cumulative_forget
        and val_improved_ok
        and sf_top1_ok
        and sf_entropy_ok
    )
    rollback_reason: str | None = None
    checkpoint_path: str | None = None

    if committed:
        gen_ckpt = out_dir / f"gen_{cfg.generation:03d}.pt"
        latest_ckpt = out_dir / "latest.pt"
        save_meta: dict[str, Any] = dict(base_meta) if base_meta else {}
        save_meta.update(
            {
                "mode": save_meta.get("mode", "fen"),
                "generation": int(cfg.generation),
                "val_nll": val_after["val_nll"],
                "val_top1_acc": val_after["val_top1_acc"],
                "blunder_fix_acc_after": blunder_after["blunder_fix_acc"],
            }
        )
        save_v3_checkpoint(model, gen_ckpt, meta=save_meta)
        save_v3_checkpoint(model, latest_ckpt, meta=save_meta)
        checkpoint_path = str(gen_ckpt)
    else:
        del model.experts[pre_expert_count:]
        model.freeze_all()
        if not within_forget:
            rollback_reason = "forgetting_limit_exceeded"
        elif not within_cumulative_forget:
            rollback_reason = "cumulative_forgetting_limit_exceeded"
        elif not val_improved_ok:
            rollback_reason = "no_val_improvement"
        elif not sf_top1_ok:
            rollback_reason = "sf_top1_regressed"
        elif not sf_entropy_ok:
            rollback_reason = "entropy_flattening_detected"
        else:
            rollback_reason = "no_blunder_fix_improvement"

    if unresolved_out is not None:
        unresolved_out.clear()
        unresolved_out.extend(
            _collect_unresolved_blunders(
                model,
                active_blunders,
                loops=cfg.loops,
                batch_size=max(1, cfg.batch_size),
                max_count=cfg.max_accum_blunders,
            )
        )

    record = {
        "generation": int(cfg.generation),
        "total_params": model.total_params(),
        "base_params": model.base_params(),
        "expert_params": model.expert_params(),
        "expert_count": len(model.experts),
        "games_played": len(sparring.games),
        "blunders_mined": len(active_blunders),
        "uncovered_blunders": len(uncovered_indices),
        "blunder_fix_acc_before": blunder_before["blunder_fix_acc"],
        "blunder_fix_acc_after": blunder_after["blunder_fix_acc"],
        "val_nll_before": val_before["val_nll"],
        "val_nll_after": val_after["val_nll"],
        "val_nll_delta": val_nll_delta,
        "gen0_val_nll_delta": gen0_val_nll_delta,
        "val_top1_acc_before": val_before["val_top1_acc"],
        "val_top1_acc_after": val_after["val_top1_acc"],
        "expert_activation_rate_val": val_after["expert_activation_rate"],
        "motif_neighbors_used": motif_neighbors_used,
        "motif_val_before": motif_val_before,
        "motif_val_after": motif_val_after,
        "motif_val_delta": motif_val_delta,
        "fresh_distill_used": fresh_distill_used,
        "sf_val_ce_before": sf_val_before["sf_val_ce"] if sf_val_before is not None else None,
        "sf_val_ce_after": sf_val_after["sf_val_ce"] if sf_val_after is not None else None,
        "sf_val_ce_delta": sf_val_ce_delta,
        "sf_val_top1_before": sf_val_before["sf_val_top1"] if sf_val_before is not None else None,
        "sf_val_top1_after": sf_val_after["sf_val_top1"] if sf_val_after is not None else None,
        "sf_val_top3_before": sf_val_before["sf_val_top3"] if sf_val_before is not None else None,
        "sf_val_top3_after": sf_val_after["sf_val_top3"] if sf_val_after is not None else None,
        "sf_val_entropy_before": sf_val_before["sf_val_entropy"] if sf_val_before is not None else None,
        "sf_val_entropy_after": sf_val_after["sf_val_entropy"] if sf_val_after is not None else None,
        "sf_val_entropy_delta": sf_val_entropy_delta,
        "sf_motif_val_ce_before": sf_motif_val_ce_before,
        "sf_motif_val_ce_after": sf_motif_val_ce_after,
        "sf_motif_val_ce_delta": sf_motif_val_ce_delta,
        "skipped_train_steps": skipped_train_steps,
        "match_wdl": match_wdl,
        "match_score": sparring.score,
        "est_elo": sparring.est_elo,
        "avg_ms_per_move": sparring.avg_ms_per_move,
        "committed": committed,
        "rollback_reason": rollback_reason,
        "checkpoint_path": checkpoint_path,
    }
    _append_ledger_record(out_dir, record)
    return record


def run_recursive_learning(
    base_ckpt: str | Path,
    val_shard: str | Path,
    output_dir: str | Path,
    engine: EngineAdapter,
    generations: int = 3,
    base_cfg: GenerationConfig | None = None,
    val_positions: int = 256,
    replay_positions: int = 128,
    device: str = "cpu",
    final_sparring: bool = False,
    analyzer: EngineAdapter | None = None,
    replay_shard: str | Path | None = None,
    baseline_sparring: bool = False,
    eval_games: int | None = None,
    motif_pool_size: int = 0,
    sf_val_games: int = 0,
) -> dict[str, Any]:
    """Run multi-generation recursive learning without ever modifying base_ckpt on disk."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, base_meta = load_v3_checkpoint(base_ckpt, device=device)
    cfg_template = base_cfg if base_cfg is not None else GenerationConfig()

    val_prompts, val_targets = unpack_fen_shard(
        val_shard,
        max_positions=val_positions,
        seed=cfg_template.seed,
    )
    replay_prompts: torch.Tensor | None = None
    replay_base_logits: torch.Tensor | None = None
    if int(replay_positions) > 0:
        if replay_shard is not None:
            replay_prompts, _ = unpack_fen_shard(
                replay_shard,
                max_positions=replay_positions,
                seed=cfg_template.seed + 777,
            )
        elif val_prompts.shape[0] > 0:
            replay_prompts, _ = unpack_fen_shard(
                val_shard,
                max_positions=replay_positions,
                seed=cfg_template.seed + 7919,
            )
        if replay_prompts is not None and replay_prompts.shape[0] > 0:
            replay_base_logits = _compute_base_last_logits(
                model,
                replay_prompts,
                loops=cfg_template.loops,
                batch_size=max(1, cfg_template.batch_size),
            )

    if replay_prompts is not None and replay_prompts.numel() > 0:
        calib_prompts = replay_prompts
    elif replay_shard is not None:
        calib_prompts, _ = unpack_fen_shard(
            replay_shard,
            max_positions=256,
            seed=cfg_template.seed + 777,
        )
    else:
        calib_prompts = val_prompts
    calibrate_routing_mean(
        model,
        calib_prompts,
        batch_size=max(1, cfg_template.batch_size),
    )

    gen0_val_nll = float(
        evaluate_fen_dataset(
            model,
            val_prompts,
            val_targets,
            loops=cfg_template.loops,
            batch_size=max(1, cfg_template.batch_size),
        )["val_nll"]
    )
    motif_pool: MotifPool | None = None
    if int(motif_pool_size) > 0:
        motif_pool = MotifPool.from_shard(
            model,
            replay_shard if replay_shard is not None else val_shard,
            max_positions=int(motif_pool_size),
            seed=cfg_template.seed + 555,
            batch_size=128,
        )

    eval_n_games = (
        int(eval_games)
        if (eval_games is not None and int(eval_games) > 0)
        else int(cfg_template.n_games)
    )
    eval_seed = int(cfg_template.seed) + 99999
    openings_arg = DIVERSE_OPENINGS if cfg_template.diverse_openings else None

    sf_val_examples: list[BlunderExample] | None = None
    if int(sf_val_games) > 0:
        if openings_arg is not None:
            half = len(openings_arg) // 2
            sf_val_openings: tuple[str, ...] | None = tuple(
                openings_arg[half:] + openings_arg[:half]
            )
        else:
            sf_val_openings = None
        sf_val_match = run_sparring_match(
            model=model,
            engine=engine,
            n_games=int(sf_val_games),
            opp_elo=cfg_template.opp_elo,
            skill_level=cfg_template.skill_level,
            loops=cfg_template.loops,
            temp=cfg_template.temp,
            blunder_cp=cfg_template.blunder_cp,
            play_time_s=cfg_template.play_time_s,
            analyze_time_s=cfg_template.analyze_time_s,
            max_plies=cfg_template.max_plies,
            seed=int(cfg_template.seed) + 55555,
            openings=sf_val_openings,
            analyzer=analyzer,
            multipv=cfg_template.multipv,
            workers=cfg_template.sparring_workers,
        )
        sf_val_dedup: list[BlunderExample] = []
        seen_sf_val_fens: set[str] = set()
        for ex in sf_val_match.analyzed_positions:
            if ex.fen not in seen_sf_val_fens:
                seen_sf_val_fens.add(ex.fen)
                sf_val_dedup.append(ex)
        sf_val_examples = sf_val_dedup

    baseline_check: dict[str, Any] | None = None
    if baseline_sparring:
        base_match = run_sparring_match(
            model=model,
            engine=engine,
            n_games=eval_n_games,
            opp_elo=cfg_template.opp_elo,
            skill_level=cfg_template.skill_level,
            loops=cfg_template.loops,
            temp=cfg_template.temp,
            blunder_cp=cfg_template.blunder_cp,
            play_time_s=cfg_template.play_time_s,
            analyze_time_s=cfg_template.analyze_time_s,
            max_plies=cfg_template.max_plies,
            seed=eval_seed,
            openings=openings_arg,
            analyzer=analyzer,
            workers=cfg_template.sparring_workers,
        )
        baseline_check = {
            "n_games": eval_n_games,
            "seed": eval_seed,
            "match_wdl": f"{base_match.wins}-{base_match.draws}-{base_match.losses}",
            "match_score": base_match.score,
            "est_elo": base_match.est_elo,
            "blunders_mined": len(base_match.blunders),
            "avg_ms_per_move": base_match.avg_ms_per_move,
        }
        print(
            f"[baseline] n_games={eval_n_games} | wdl={baseline_check['match_wdl']} "
            f"| score={baseline_check['match_score']:.3f} | elo={baseline_check['est_elo']} "
            f"| blunders={baseline_check['blunders_mined']}"
        )

    records: list[dict[str, Any]] = []
    accum_buf: list[BlunderExample] = []
    fresh_pool: list[BlunderExample] | None = [] if cfg_template.use_fresh_distill else None
    for gen_idx in range(1, int(generations) + 1):
        gen_cfg = replace(
            cfg_template,
            generation=gen_idx,
            seed=int(cfg_template.seed) + gen_idx * 1000,
        )
        next_unresolved: list[BlunderExample] | None = (
            [] if cfg_template.accum_blunders else None
        )
        rec = run_generation(
            model=model,
            engine=engine,
            output_dir=out_dir,
            cfg=gen_cfg,
            val_prompts=val_prompts,
            val_targets=val_targets,
            replay_prompts=replay_prompts,
            replay_base_logits=replay_base_logits,
            base_meta=base_meta,
            analyzer=analyzer,
            gen0_val_nll=gen0_val_nll,
            motif_pool=motif_pool,
            prior_blunders=accum_buf if cfg_template.accum_blunders else None,
            unresolved_out=next_unresolved,
            fresh_pool=fresh_pool,
            sf_val_examples=sf_val_examples,
        )
        if cfg_template.accum_blunders and next_unresolved is not None:
            accum_buf = next_unresolved
        records.append(rec)
        status = "COMMIT" if rec["committed"] else f"ROLLBACK ({rec['rollback_reason']})"
        print(
            f"[gen {gen_idx:03d}] {status} | experts={rec['expert_count']} "
            f"| blunders={rec['blunders_mined']} "
            f"| fix={rec['blunder_fix_acc_before']:.1f}%->{rec['blunder_fix_acc_after']:.1f}% "
            f"| val_nll_delta={rec['val_nll_delta']:+.4f} | wdl={rec['match_wdl']}"
        )

    final_check: dict[str, Any] | None = None
    if final_sparring:
        post_match = run_sparring_match(
            model=model,
            engine=engine,
            n_games=eval_n_games,
            opp_elo=cfg_template.opp_elo,
            skill_level=cfg_template.skill_level,
            loops=cfg_template.loops,
            temp=cfg_template.temp,
            blunder_cp=cfg_template.blunder_cp,
            play_time_s=cfg_template.play_time_s,
            analyze_time_s=cfg_template.analyze_time_s,
            max_plies=cfg_template.max_plies,
            seed=eval_seed,
            openings=openings_arg,
            analyzer=analyzer,
            workers=cfg_template.sparring_workers,
        )
        final_check = {
            "n_games": eval_n_games,
            "seed": eval_seed,
            "match_wdl": f"{post_match.wins}-{post_match.draws}-{post_match.losses}",
            "match_score": post_match.score,
            "est_elo": post_match.est_elo,
            "blunders_mined": len(post_match.blunders),
            "avg_ms_per_move": post_match.avg_ms_per_move,
        }
        print(
            f"[final] n_games={eval_n_games} | wdl={final_check['match_wdl']} "
            f"| score={final_check['match_score']:.3f} | elo={final_check['est_elo']} "
            f"| blunders={final_check['blunders_mined']}"
        )

    eval_delta: dict[str, Any] | None = None
    if baseline_check is not None and final_check is not None:
        eval_delta = {
            "score_delta": float(final_check["match_score"] - baseline_check["match_score"]),
            "elo_delta": (
                float(final_check["est_elo"] - baseline_check["est_elo"])
                if (final_check["est_elo"] is not None and baseline_check["est_elo"] is not None)
                else None
            ),
            "blunder_delta": int(final_check["blunders_mined"] - baseline_check["blunders_mined"]),
        }

    summary: dict[str, Any] = {
        "base_ckpt": str(base_ckpt),
        "val_shard": str(val_shard),
        "replay_shard": str(replay_shard) if replay_shard is not None else None,
        "mean_centered_routing": model.has_routing_mean(),
        "gen0_val_nll": gen0_val_nll,
        "motif_pool_size": int(motif_pool_size),
        "sf_val_games": int(sf_val_games),
        "sf_val_positions": len(sf_val_examples) if sf_val_examples is not None else 0,
        "final_fresh_pool_size": len(fresh_pool) if fresh_pool is not None else 0,
        "generations_requested": int(generations),
        "generations_committed": sum(1 for r in records if r["committed"]),
        "final_expert_count": len(model.experts),
        "final_total_params": model.total_params(),
        "final_base_params": model.base_params(),
        "final_expert_params": model.expert_params(),
        "records": records,
        "baseline_sparring": baseline_check,
        "final_sparring": final_check,
        "eval_delta": eval_delta,
        "config": asdict(cfg_template),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Mimi-Chess v3 recursive Stockfish learning with forgetting guard and Commit Gate."
    )
    parser.add_argument("--base-ckpt", type=Path, required=True, help="Path to frozen v2/v3 base checkpoint.")
    parser.add_argument("--val-shard", type=Path, required=True, help="Path to packed uint16 FEN validation shard.")
    parser.add_argument("--replay-shard", type=Path, default=None, help="Optional packed uint16 FEN shard for KL replay & routing calibration.")
    parser.add_argument("--stockfish", type=Path, required=True, help="Path to Stockfish UCI binary.")
    parser.add_argument("--output-dir", type=Path, default=Path("v3_runs/default"), help="Output directory for checkpoints and ledger.")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--n-games", type=int, default=6)
    parser.add_argument("--opp-elo", type=int, default=1320)
    parser.add_argument("--skill-level", type=int, default=None)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--temp", type=float, default=0.15)
    parser.add_argument("--blunder-cp", type=float, default=150.0)
    parser.add_argument("--play-time-s", type=float, default=0.05)
    parser.add_argument("--analyze-time-s", type=float, default=0.05)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--max-clusters", type=int, default=2)
    parser.add_argument("--min-cluster-size", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--min-threshold", type=float, default=0.45)
    parser.add_argument("--max-threshold", type=float, default=0.92)
    parser.add_argument("--threshold-margin", type=float, default=0.05)
    parser.add_argument("--train-steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--forget-limit", type=float, default=0.02)
    parser.add_argument("--min-blunder-acc-gain", type=float, default=0.0)
    parser.add_argument("--val-positions", type=int, default=256)
    parser.add_argument("--replay-positions", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--hash-mb", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-games", type=int, default=None)
    parser.add_argument("--baseline-sparring", action="store_true")
    parser.add_argument("--final-sparring", action="store_true")
    parser.add_argument("--multipv", type=int, default=1)
    parser.add_argument("--cp-temp", type=float, default=80.0)
    parser.add_argument("--motif-pool-size", type=int, default=0)
    parser.add_argument("--motif-neighbors", type=int, default=768)
    parser.add_argument("--motif-weight", type=float, default=1.0)
    parser.add_argument(
        "--motif-kl-weight",
        type=float,
        default=0.0,
        help="Active-Cone Trust-Region KL regularization weight on retrieved motif neighbors (default: 0.0).",
    )
    parser.add_argument("--blunder-weight", type=float, default=1.0)
    parser.add_argument("--novelty-max-sim", type=float, default=0.95)
    parser.add_argument("--cumulative-forget-limit", type=float, default=None)
    parser.add_argument("--require-val-improve", action="store_true")
    parser.add_argument("--accum-blunders", action="store_true")
    parser.add_argument("--filter-covered-blunders", action="store_true")
    parser.add_argument(
        "--candidate-clusters",
        type=int,
        default=0,
        help="Number of candidate clusters before novelty filtering (0 uses --max-clusters).",
    )
    parser.add_argument(
        "--sparring-workers",
        type=int,
        default=1,
        help="Number of parallel worker threads / Stockfish engines for sparring matches (default: 1).",
    )
    parser.add_argument(
        "--diverse-openings",
        action="store_true",
        help="Use the 24-opening DIVERSE_OPENINGS suite for sparring and SF validation.",
    )
    parser.add_argument(
        "--use-fresh-distill",
        action="store_true",
        help="Enable cone-matched fresh Stockfish MultiPV distillation from sparring positions.",
    )
    parser.add_argument(
        "--fresh-distill-k",
        type=int,
        default=512,
        help="Maximum cone-matched fresh Stockfish distillation examples per generation (default: 512).",
    )
    parser.add_argument(
        "--fresh-distill-weight",
        type=float,
        default=1.5,
        help="Loss weight on fresh Stockfish MultiPV soft CE distillation (default: 1.5).",
    )
    parser.add_argument(
        "--fresh-distill-kl-weight",
        type=float,
        default=1.0,
        help="Active-Cone Trust-Region KL regularization weight on fresh distillation examples (default: 1.0).",
    )
    parser.add_argument(
        "--no-cp-loss-weighting",
        action="store_false",
        dest="cp_loss_weighting",
        default=True,
        help="Disable centipawn-loss importance weighting on fresh Stockfish distillation examples.",
    )
    parser.add_argument(
        "--max-fresh-pool",
        type=int,
        default=4096,
        help="Maximum deduplicated fresh analyzed positions retained across generations (default: 4096).",
    )
    parser.add_argument(
        "--sf-val-games",
        type=int,
        default=0,
        help="Number of disjoint held-out sparring games mined once before Gen 1 for SF validation (default: 0).",
    )
    parser.add_argument(
        "--best-move-ce-weight",
        type=float,
        default=0.0,
        help="Loss weight on hard best-move CE over fresh Stockfish distillation examples (default: 0.0).",
    )
    parser.add_argument(
        "--require-sf-top1-non-regress",
        action="store_true",
        help="Require held-out SF validation top-1 and top-3 accuracy not to regress to commit.",
    )
    parser.add_argument(
        "--max-sf-entropy-delta",
        type=float,
        default=None,
        help="Maximum allowed held-out SF validation entropy increase to commit (default: None).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = GenerationConfig(
        generation=1,
        n_games=args.n_games,
        opp_elo=args.opp_elo,
        skill_level=args.skill_level,
        loops=args.loops,
        temp=args.temp,
        blunder_cp=args.blunder_cp,
        play_time_s=args.play_time_s,
        analyze_time_s=args.analyze_time_s,
        max_plies=args.max_plies,
        max_clusters=args.max_clusters,
        min_cluster_size=args.min_cluster_size,
        rank=args.rank,
        alpha=args.alpha,
        min_threshold=args.min_threshold,
        max_threshold=args.max_threshold,
        threshold_margin=args.threshold_margin,
        train_steps=args.train_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        kl_weight=args.kl_weight,
        batch_size=args.batch_size,
        forget_limit=args.forget_limit,
        min_blunder_acc_gain=args.min_blunder_acc_gain,
        seed=args.seed,
        multipv=args.multipv,
        cp_temp=args.cp_temp,
        motif_neighbors=args.motif_neighbors,
        motif_weight=args.motif_weight,
        motif_kl_weight=args.motif_kl_weight,
        blunder_weight=args.blunder_weight,
        novelty_max_sim=args.novelty_max_sim,
        cumulative_forget_limit=args.cumulative_forget_limit,
        require_val_improve=args.require_val_improve,
        accum_blunders=args.accum_blunders,
        filter_covered_blunders=args.filter_covered_blunders,
        candidate_clusters=args.candidate_clusters,
        sparring_workers=args.sparring_workers,
        diverse_openings=args.diverse_openings,
        use_fresh_distill=args.use_fresh_distill,
        fresh_distill_k=args.fresh_distill_k,
        fresh_distill_weight=args.fresh_distill_weight,
        fresh_distill_kl_weight=args.fresh_distill_kl_weight,
        cp_loss_weighting=args.cp_loss_weighting,
        max_fresh_pool=args.max_fresh_pool,
        best_move_ce_weight=args.best_move_ce_weight,
        require_sf_top1_non_regress=args.require_sf_top1_non_regress,
        max_sf_entropy_delta=args.max_sf_entropy_delta,
    )

    with StockfishEngine(args.stockfish, threads=args.threads, hash_mb=args.hash_mb) as engine:
        run_recursive_learning(
            base_ckpt=args.base_ckpt,
            val_shard=args.val_shard,
            output_dir=args.output_dir,
            engine=engine,
            generations=args.generations,
            base_cfg=cfg,
            val_positions=args.val_positions,
            replay_positions=args.replay_positions,
            device=args.device,
            final_sparring=args.final_sparring,
            replay_shard=args.replay_shard,
            baseline_sparring=args.baseline_sparring,
            eval_games=args.eval_games,
            motif_pool_size=args.motif_pool_size,
            sf_val_games=args.sf_val_games,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
