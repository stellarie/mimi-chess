"""Deterministic unit and integration tests for Mimi-Chess v3 learning pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import app as mimi_app
from chess_vocab import (
    FEN_POS_LEN,
    FEN_PROMPT_LEN,
    MOVE_TO_ID,
    PAD_ID,
    encode_fen_prompt,
)
from expert_bank import GrowingLoopedDecoder, load_v3_checkpoint, save_v3_checkpoint
from model_infer import Config, Decoder
from v3_learn import (
    GenerationConfig,
    MotifPool,
    _compute_model_last_logits,
    _retrieve_fresh_cone_examples,
    build_arg_parser,
    cluster_blunders_and_calibrate,
    evaluate_fen_dataset,
    evaluate_sf_distill_set,
    run_generation,
    run_recursive_learning,
    train_new_experts,
    unpack_fen_shard,
)
from v3_sparring import (
    DIVERSE_OPENINGS,
    OPENINGS,
    BlunderExample,
    EngineAdapter,
    EngineAnalysis,
    StockfishEngine,
    choose_mimi_move,
    choose_mimi_moves_batch,
    logistic_elo,
    mle_elo,
    play_sparring_game,
    run_search_games_multiprocess,
    run_search_games_parallel,
    run_sparring_match,
)

TINY_CFG = Config(
    vocab_size=2048,
    hidden=32,
    n_layers=4,
    n_prelude=1,
    n_coda=1,
    n_loops=2,
    n_heads=4,
    n_kv_heads=1,
    ffn=64,
    ctx=128,
)

REQUIRED_LEDGER_FIELDS = {
    "generation",
    "total_params",
    "base_params",
    "expert_params",
    "expert_count",
    "games_played",
    "blunders_mined",
    "blunder_fix_acc_before",
    "blunder_fix_acc_after",
    "val_nll_before",
    "val_nll_after",
    "val_nll_delta",
    "match_wdl",
    "match_score",
    "est_elo",
    "avg_ms_per_move",
    "committed",
    "rollback_reason",
    "checkpoint_path",
}


class MockEngine:
    """In-process deterministic EngineAdapter with zero subprocesses."""

    def __init__(self, score_cp: float = 150.0) -> None:
        self.score_cp = float(score_cp)
        self.configured_calls: list[tuple[int | None, int | None]] = []
        self.analyzed_fens: list[str] = []
        self.analyzed_terminal_count: int = 0
        self.closed: bool = False

    def configure(
        self,
        elo: int | None = None,
        skill_level: int | None = None,
    ) -> None:
        self.configured_calls.append((elo, skill_level))

    def play(self, board: chess.Board, time_limit_s: float) -> chess.Move:
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        if not legal:
            raise RuntimeError("No legal moves in MockEngine.play")
        return legal[0]

    def analyze(self, board: chess.Board, time_limit_s: float) -> EngineAnalysis:
        if board.is_game_over():
            self.analyzed_terminal_count += 1
        self.analyzed_fens.append(board.fen())
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        best_uci = legal[-1].uci() if legal else ""
        # Returning +score_cp from side-to-move's POV makes cp_loss = 2 * score_cp
        # whenever Mimi plays a move other than best_uci.
        return EngineAnalysis(best_move_uci=best_uci, score_cp=self.score_cp)

    def close(self) -> None:
        self.closed = True


def _make_tiny_base(seed: int = 1234) -> Decoder:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base = Decoder(TINY_CFG)
        with torch.no_grad():
            for p in base.parameters():
                if p.ndim >= 2:
                    torch.nn.init.normal_(p, mean=0.0, std=0.02)
                else:
                    p.fill_(1.0)
        return base


def _make_tiny_model(seed: int = 1234) -> GrowingLoopedDecoder:
    base = _make_tiny_base(seed=seed)
    return GrowingLoopedDecoder(base, top_k=2, freeze_base=True)


def _write_packed_fen_shard(
    path: Path,
    n_rows: int = 2,
    row_len: int = 512,
    positions_per_row: int = 7,
    opening_offset: int = 0,
) -> tuple[list[list[int]], list[int]]:
    """Write a synthetic uint16 packed 512-token FEN shard and return expected prompts/targets."""
    expected_prompts: list[list[int]] = []
    expected_targets: list[int] = []
    rows: list[np.ndarray] = []

    total_needed = n_rows * positions_per_row
    boards: list[chess.Board] = []
    for _, ucis in OPENINGS:
        b = chess.Board()
        for uci in ucis:
            b.push(chess.Move.from_uci(uci))
            boards.append(b.copy())
        for _ in range(4):
            legal = sorted(b.legal_moves, key=lambda m: m.uci())
            if not legal:
                break
            b.push(legal[0])
            boards.append(b.copy())

    idx = int(opening_offset)
    for _ in range(n_rows):
        row = np.full(row_len, PAD_ID, dtype=np.uint16)
        offset = 0
        for _ in range(positions_per_row):
            b = boards[idx % len(boards)]
            idx += 1
            prompt = encode_fen_prompt(b)
            legal = sorted(b.legal_moves, key=lambda m: m.uci())
            target_id = MOVE_TO_ID[legal[0].uci()]
            expected_prompts.append(prompt)
            expected_targets.append(target_id)
            row[offset : offset + FEN_PROMPT_LEN] = np.array(prompt, dtype=np.uint16)
            row[offset + FEN_PROMPT_LEN] = np.uint16(target_id)
            offset += FEN_POS_LEN
        assert offset == positions_per_row * FEN_POS_LEN
        rows.append(row)

    assert len(expected_prompts) == total_needed
    np.concatenate(rows).tofile(path)
    return expected_prompts, expected_targets


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_blunder_extractor_and_sparring_match() -> None:
    model = _make_tiny_model(seed=101)
    engine = MockEngine(score_cp=150.0)
    assert isinstance(engine, EngineAdapter)

    summary = run_sparring_match(
        model=model,
        engine=engine,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=16,
        seed=42,
    )

    assert len(summary.games) == 2
    assert summary.wins + summary.draws + summary.losses == 2
    assert summary.est_elo is not None
    assert engine.analyzed_terminal_count == 0
    assert len(summary.blunders) > 0

    for blunder in summary.blunders:
        assert isinstance(blunder, BlunderExample)
        board = chess.Board(blunder.fen)
        assert board.is_valid()
        assert blunder.mimi_move_uci in MOVE_TO_ID
        assert blunder.best_move_uci in MOVE_TO_ID
        assert blunder.mimi_move_uci != blunder.best_move_uci
        assert blunder.cp_loss >= 150.0
        assert blunder.phase in {"opening", "middlegame", "endgame"}

    # Negative-threshold check: cp_loss < blunder_cp must record zero blunders
    low_loss_engine = MockEngine(score_cp=50.0)
    low_loss_summary = run_sparring_match(
        model=model,
        engine=low_loss_engine,
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=10,
        seed=42,
    )
    assert len(low_loss_summary.blunders) == 0

    # Elo helpers: 0%, 50%, 100% logistic_elo and multi-opponent mle_elo
    elo_low, clamped_low = logistic_elo(1320.0, 0.0, 6)
    elo_mid, clamped_mid = logistic_elo(1320.0, 0.5, 6)
    elo_high, clamped_high = logistic_elo(1320.0, 1.0, 6)
    assert clamped_low is True and elo_low < 1320.0
    assert clamped_mid is False and abs(elo_mid - 1320.0) < 1e-6
    assert clamped_high is True and elo_high > 1320.0

    est_mle = mle_elo([(1320.0, 4.0, 6), (1500.0, 2.0, 6)])
    assert est_mle is not None
    assert 1300.0 < est_mle < 1520.0

    # Forced single-move position: 1. e4 f6 2. Qh5+ leaves Black with only g7g6
    forced_engine = MockEngine(score_cp=150.0)
    forced_res = play_sparring_game(
        model=model,
        engine=forced_engine,
        opening_name="ForcedReply",
        opening_ucis=["e2e4", "f7f6", "d1h5"],
        mimi_is_white=False,
        loops=2,
        temp=0.0,
        max_plies=4,
        seed=42,
    )
    assert forced_res.mimi_moves == 1
    assert forced_res.moves_uci[-1] == "g7g6"
    assert len(forced_engine.analyzed_fens) == 0
    assert forced_engine.analyzed_terminal_count == 0

    # Terminal board (Fool's Mate): analyze() must never be called
    term_engine = MockEngine(score_cp=150.0)
    term_res = play_sparring_game(
        model=model,
        engine=term_engine,
        opening_name="FoolsMate",
        opening_ucis=["f2f3", "e7e5", "g2g4", "d8h4"],
        mimi_is_white=True,
        loops=2,
        temp=0.0,
        max_plies=10,
        seed=42,
    )
    assert term_res.result == "loss"
    assert term_res.termination == "checkmate"
    assert len(term_engine.analyzed_fens) == 0
    assert term_engine.analyzed_terminal_count == 0


def test_unpack_fen_shard(tmp_path: Path) -> None:
    shard_path = tmp_path / "val_shard.bin"
    expected_prompts, expected_targets = _write_packed_fen_shard(shard_path, n_rows=2)

    prompts, targets = unpack_fen_shard(shard_path)
    assert prompts.shape == (14, FEN_PROMPT_LEN)
    assert targets.shape == (14,)
    assert prompts.dtype == torch.long
    assert targets.dtype == torch.long
    assert prompts.tolist() == expected_prompts
    assert targets.tolist() == expected_targets

    sub_p1, sub_t1 = unpack_fen_shard(shard_path, max_positions=5, seed=7)
    sub_p2, sub_t2 = unpack_fen_shard(shard_path, max_positions=5, seed=7)
    assert sub_p1.shape == (5, FEN_PROMPT_LEN)
    assert sub_t1.shape == (5,)
    assert torch.equal(sub_p1, sub_p2)
    assert torch.equal(sub_t1, sub_t2)


def test_run_generation_commit_path(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=202)
    base_snapshot = {k: v.detach().clone() for k, v in model.base.state_dict().items()}

    shard_path = tmp_path / "val.bin"
    _write_packed_fen_shard(shard_path, n_rows=2)
    val_prompts, val_targets = unpack_fen_shard(shard_path)

    engine = MockEngine(score_cp=150.0)
    cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=25,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=0.5,
        seed=42,
    )

    out_dir = tmp_path / "run_commit"
    rec = run_generation(
        model=model,
        engine=engine,
        output_dir=out_dir,
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        replay_prompts=val_prompts,
    )

    # Base weights must remain bit-identical
    for name, before_tensor in base_snapshot.items():
        assert torch.equal(before_tensor, model.base.state_dict()[name]), (
            f"Base weight mutated: {name}"
        )

    assert rec["committed"] is True
    assert rec["rollback_reason"] is None
    assert rec["blunders_mined"] > 0
    assert rec["blunder_fix_acc_after"] > rec["blunder_fix_acc_before"]
    assert rec["val_nll_delta"] <= cfg.forget_limit
    assert (out_dir / "gen_001.pt").exists()
    assert (out_dir / "latest.pt").exists()

    ledger_lines = (out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 1
    parsed = json.loads(ledger_lines[0])
    assert REQUIRED_LEDGER_FIELDS.issubset(parsed.keys())
    assert parsed["committed"] is True
    assert parsed["checkpoint_path"] == str(out_dir / "gen_001.pt")


def test_run_generation_rollback_path(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=303)
    pre_expert_count = len(model.experts)
    pre_total_params = model.total_params()

    shard_path = tmp_path / "val.bin"
    _write_packed_fen_shard(shard_path, n_rows=2)
    val_prompts, val_targets = unpack_fen_shard(shard_path)

    engine = MockEngine(score_cp=150.0)
    cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=-1e6,  # Force Commit Gate failure (impossible for finite NLL delta)
        seed=42,
    )

    out_dir = tmp_path / "run_rollback"
    rec = run_generation(
        model=model,
        engine=engine,
        output_dir=out_dir,
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        replay_prompts=val_prompts,
    )

    assert rec["committed"] is False
    assert rec["rollback_reason"] == "forgetting_limit_exceeded"
    assert rec["checkpoint_path"] is None
    assert len(model.experts) == pre_expert_count
    assert model.total_params() == pre_total_params
    assert not (out_dir / "gen_001.pt").exists()
    assert not (out_dir / "latest.pt").exists()

    ledger_lines = (out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 1
    parsed = json.loads(ledger_lines[0])
    assert parsed["committed"] is False
    assert parsed["rollback_reason"] == "forgetting_limit_exceeded"


def test_run_generation_deterministic_under_global_rng_scramble(tmp_path: Path) -> None:
    shard_path = tmp_path / "val.bin"
    _write_packed_fen_shard(shard_path, n_rows=2)
    val_prompts, val_targets = unpack_fen_shard(shard_path)

    cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=0.5,
        seed=42,
    )

    model1 = _make_tiny_model(seed=505)
    rec1 = run_generation(
        model=model1,
        engine=MockEngine(score_cp=150.0),
        output_dir=tmp_path / "det_run_1",
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        replay_prompts=val_prompts,
    )

    model2 = _make_tiny_model(seed=505)
    # Scramble global torch RNG right before the second run_generation call
    _ = torch.randn(999)

    rec2 = run_generation(
        model=model2,
        engine=MockEngine(score_cp=150.0),
        output_dir=tmp_path / "det_run_2",
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        replay_prompts=val_prompts,
    )

    assert rec1["val_nll_after"] == rec2["val_nll_after"]
    assert rec1["blunder_fix_acc_after"] == rec2["blunder_fix_acc_after"]


def test_run_recursive_learning_multi_gen(tmp_path: Path) -> None:
    # Save synthetic base v2 checkpoint (no "v3" key)
    base = _make_tiny_base(seed=404)
    base_ckpt = tmp_path / "base_v2.pt"
    torch.save(
        {
            "config": TINY_CFG.dict(),
            "state_dict": base.state_dict(),
            "mode": "fen",
            "step": 100,
        },
        base_ckpt,
    )
    base_sha_before = _sha256(base_ckpt)

    val_shard = tmp_path / "val_fen.bin"
    _write_packed_fen_shard(val_shard, n_rows=2)

    out_dir = tmp_path / "recursive_out"
    engine = MockEngine(score_cp=150.0)
    base_cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=12,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=25,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=0.5,
        novelty_max_sim=1.0,
        seed=42,
    )

    summary = run_recursive_learning(
        base_ckpt=base_ckpt,
        val_shard=val_shard,
        output_dir=out_dir,
        engine=engine,
        generations=2,
        base_cfg=base_cfg,
        val_positions=14,
        replay_positions=14,
        device="cpu",
    )

    assert summary["generations_requested"] == 2
    assert summary["generations_committed"] == 2
    assert len(summary["records"]) == 2

    rec1, rec2 = summary["records"]
    assert rec1["committed"] is True
    assert rec2["committed"] is True
    assert rec1["base_params"] < rec1["total_params"] < rec2["total_params"]
    assert rec1["expert_count"] < rec2["expert_count"]

    ledger_lines = (out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 2
    for line in ledger_lines:
        parsed = json.loads(line)
        assert REQUIRED_LEDGER_FIELDS.issubset(parsed.keys())

    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    summary_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_disk["generations_requested"] == 2
    assert summary_disk["generations_committed"] == 2

    # Base checkpoint on disk must be untouched
    assert _sha256(base_ckpt) == base_sha_before


def test_cluster_blunders_outlier_safe_threshold() -> None:
    dim = 16
    e0 = torch.zeros(dim, dtype=torch.float32)
    e0[0] = 1.0
    e1 = torch.zeros(dim, dtype=torch.float32)
    e1[1] = 1.0
    e2 = torch.zeros(dim, dtype=torch.float32)
    e2[2] = 1.0

    # 7 tight embeddings near e0 + 1 distant outlier (~0.10 cos sim to e0)
    tight = [e0 + 0.01 * (i + 1) * e2 for i in range(7)]
    outlier = 0.10 * e0 + (1.0 - 0.10**2) ** 0.5 * e1
    embeddings = torch.stack(tight + [outlier], dim=0)

    # Replay embeddings whose 0.90 quantile cosine sim to e0 is ~0.50
    replay_list = [0.50 * e0 + (1.0 - 0.50**2) ** 0.5 * e2 for _ in range(10)]
    replay_embeddings = torch.stack(replay_list, dim=0)

    clusters = cluster_blunders_and_calibrate(
        embeddings=embeddings,
        max_clusters=1,
        min_cluster_size=1,
        replay_embeddings=replay_embeddings,
        seed=42,
    )
    assert len(clusters) == 1
    c = clusters[0]
    assert "p25_sim" in c
    assert c["threshold"] > c["min_sim"]
    assert c["threshold"] >= 0.50
    assert c["threshold"] < c["mean_sim"]


def test_separate_replay_shard_and_routing_mean_resume(tmp_path: Path) -> None:
    base = _make_tiny_base(seed=606)
    base_ckpt = tmp_path / "base_v2.pt"
    torch.save(
        {
            "config": TINY_CFG.dict(),
            "state_dict": base.state_dict(),
            "mode": "fen",
            "step": 100,
        },
        base_ckpt,
    )

    val_shard = tmp_path / "val_shard.bin"
    replay_shard = tmp_path / "replay_shard.bin"
    _write_packed_fen_shard(val_shard, n_rows=2, opening_offset=0)
    _write_packed_fen_shard(replay_shard, n_rows=2, opening_offset=17)

    base_cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=12,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=0.5,
        seed=42,
    )

    out_dir = tmp_path / "run_separate_replay"
    summary = run_recursive_learning(
        base_ckpt=base_ckpt,
        val_shard=val_shard,
        replay_shard=replay_shard,
        output_dir=out_dir,
        engine=MockEngine(score_cp=150.0),
        generations=1,
        base_cfg=base_cfg,
        val_positions=14,
        replay_positions=14,
        device="cpu",
    )

    assert summary["replay_shard"] == str(replay_shard)
    assert summary["mean_centered_routing"] is True

    latest_ckpt = out_dir / "latest.pt"
    assert latest_ckpt.exists()
    loaded_model, _ = load_v3_checkpoint(latest_ckpt, device="cpu")
    assert loaded_model.has_routing_mean() is True

    replay_prompts, _ = unpack_fen_shard(
        replay_shard,
        max_positions=14,
        seed=base_cfg.seed + 777,
    )
    with torch.no_grad():
        expected_mean = loaded_model.raw_prelude_embedding(replay_prompts).mean(dim=0)
    assert torch.allclose(loaded_model.routing_mean, expected_mean, atol=1e-5)

    # Save v3 checkpoint with custom non-zero routing_mean and verify resume preserves it
    custom_mean = torch.full((TINY_CFG.hidden,), 0.42, dtype=torch.float32)
    loaded_model.set_routing_mean(custom_mean)
    custom_ckpt = tmp_path / "custom_v3.pt"
    save_v3_checkpoint(loaded_model, custom_ckpt)

    out_dir_resume = tmp_path / "run_resume_custom_mean"
    run_recursive_learning(
        base_ckpt=custom_ckpt,
        val_shard=val_shard,
        replay_shard=replay_shard,
        output_dir=out_dir_resume,
        engine=MockEngine(score_cp=150.0),
        generations=1,
        base_cfg=base_cfg,
        val_positions=14,
        replay_positions=14,
        device="cpu",
    )

    resumed_model, _ = load_v3_checkpoint(out_dir_resume / "latest.pt", device="cpu")
    assert torch.equal(resumed_model.routing_mean, custom_mean)


def test_baseline_vs_final_sparring_and_cli_flags(tmp_path: Path) -> None:
    base = _make_tiny_base(seed=707)
    base_ckpt = tmp_path / "base_v2.pt"
    torch.save(
        {
            "config": TINY_CFG.dict(),
            "state_dict": base.state_dict(),
            "mode": "fen",
            "step": 100,
        },
        base_ckpt,
    )

    val_shard = tmp_path / "val_shard.bin"
    _write_packed_fen_shard(val_shard, n_rows=2)

    base_cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=12,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=0.5,
        seed=42,
    )

    out_dir = tmp_path / "run_eval_delta"
    run_recursive_learning(
        base_ckpt=base_ckpt,
        val_shard=val_shard,
        output_dir=out_dir,
        engine=MockEngine(score_cp=150.0),
        generations=1,
        base_cfg=base_cfg,
        val_positions=14,
        replay_positions=14,
        device="cpu",
        baseline_sparring=True,
        final_sparring=True,
        eval_games=2,
    )

    summary_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    baseline = summary_disk["baseline_sparring"]
    final = summary_disk["final_sparring"]
    delta = summary_disk["eval_delta"]

    assert isinstance(baseline, dict)
    assert isinstance(final, dict)
    assert isinstance(delta, dict)

    required_eval_fields = {
        "n_games",
        "seed",
        "match_wdl",
        "match_score",
        "est_elo",
        "blunders_mined",
        "avg_ms_per_move",
    }
    assert required_eval_fields.issubset(baseline.keys())
    assert required_eval_fields.issubset(final.keys())
    assert baseline["n_games"] == 2
    assert final["n_games"] == 2
    assert baseline["seed"] == final["seed"]

    assert {"score_delta", "elo_delta", "blunder_delta"}.issubset(delta.keys())
    assert abs(delta["score_delta"] - (final["match_score"] - baseline["match_score"])) < 1e-9
    assert delta["blunder_delta"] == final["blunders_mined"] - baseline["blunders_mined"]

    args = build_arg_parser().parse_args(
        [
            "--base-ckpt",
            str(base_ckpt),
            "--val-shard",
            str(val_shard),
            "--stockfish",
            "stockfish.exe",
            "--replay-shard",
            str(val_shard),
            "--eval-games",
            "4",
            "--baseline-sparring",
        ]
    )
    assert args.replay_shard == val_shard
    assert args.eval_games == 4
    assert args.baseline_sparring is True


def test_review_mc_guards_legacy_resume_replay_zero_and_diffuse_cluster(
    tmp_path: Path,
) -> None:
    val_shard = tmp_path / "val_shard.bin"
    replay_shard = tmp_path / "replay_shard.bin"
    _write_packed_fen_shard(val_shard, n_rows=2, opening_offset=0)
    _write_packed_fen_shard(replay_shard, n_rows=2, opening_offset=17)

    base_cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=12,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=0.5,
        seed=42,
    )

    # (a) Legacy v3 checkpoint with 1 pre-existing expert and routing_mean == 0
    # must preserve routing_mean == 0 (has_routing_mean() is False) on resume.
    legacy_model = _make_tiny_model(seed=808)
    proto = torch.zeros(TINY_CFG.hidden, dtype=torch.float32)
    proto[0] = 1.0
    legacy_model.spawn_expert(
        prototype=proto,
        threshold=0.5,
        rank=4,
        name="legacy_expert_0",
        generation=0,
        n_samples=2,
    )
    assert legacy_model.has_routing_mean() is False
    legacy_ckpt = tmp_path / "legacy_v3.pt"
    save_v3_checkpoint(legacy_model, legacy_ckpt)

    legacy_out = tmp_path / "run_legacy_resume"
    legacy_summary = run_recursive_learning(
        base_ckpt=legacy_ckpt,
        val_shard=val_shard,
        replay_shard=replay_shard,
        output_dir=legacy_out,
        engine=MockEngine(score_cp=150.0),
        generations=1,
        base_cfg=base_cfg,
        val_positions=14,
        replay_positions=14,
        device="cpu",
    )
    assert legacy_summary["mean_centered_routing"] is False
    resumed_legacy, _ = load_v3_checkpoint(legacy_out / "latest.pt", device="cpu")
    assert resumed_legacy.has_routing_mean() is False
    assert torch.all(resumed_legacy.routing_mean == 0)

    # (b) Fresh 0-expert checkpoint with replay_shard and replay_positions=0
    # still calibrates routing_mean from replay_shard (not val_shard).
    fresh_base = _make_tiny_base(seed=809)
    fresh_ckpt = tmp_path / "fresh_v2.pt"
    torch.save(
        {
            "config": TINY_CFG.dict(),
            "state_dict": fresh_base.state_dict(),
            "mode": "fen",
            "step": 100,
        },
        fresh_ckpt,
    )
    replay_zero_out = tmp_path / "run_replay_zero"
    replay_zero_summary = run_recursive_learning(
        base_ckpt=fresh_ckpt,
        val_shard=val_shard,
        replay_shard=replay_shard,
        output_dir=replay_zero_out,
        engine=MockEngine(score_cp=150.0),
        generations=1,
        base_cfg=base_cfg,
        val_positions=14,
        replay_positions=0,
        device="cpu",
    )
    assert replay_zero_summary["mean_centered_routing"] is True
    loaded_rz, _ = load_v3_checkpoint(replay_zero_out / "latest.pt", device="cpu")
    assert loaded_rz.has_routing_mean() is True

    replay_calib_prompts, _ = unpack_fen_shard(
        replay_shard,
        max_positions=256,
        seed=base_cfg.seed + 777,
    )
    val_calib_prompts, _ = unpack_fen_shard(
        val_shard,
        max_positions=14,
        seed=base_cfg.seed,
    )
    with torch.no_grad():
        expected_replay_mean = loaded_rz.raw_prelude_embedding(replay_calib_prompts).mean(dim=0)
        val_mean = loaded_rz.raw_prelude_embedding(val_calib_prompts).mean(dim=0)
    assert torch.allclose(loaded_rz.routing_mean, expected_replay_mean, atol=1e-5)
    assert not torch.allclose(loaded_rz.routing_mean, val_mean, atol=1e-5)

    # (c) Diffuse cluster (mean_sim < min_threshold while max_sim > min_threshold)
    # keeps threshold >= min_threshold instead of collapsing below min_threshold.
    dim = 16
    diffuse_vecs = []
    # 1 vector aligned with e0 + 9 orthogonal basis vectors -> prototype is proportional to
    # e0 + e1 + ... + e9, so every vector has sim = 1/sqrt(10) ~ 0.316; boost 1 vector
    # to have sim > 0.45 while mean_sim stays < 0.45.
    e0 = torch.zeros(dim, dtype=torch.float32)
    e0[0] = 1.0
    diffuse_vecs.append(e0)
    for axis in range(1, 10):
        v = torch.zeros(dim, dtype=torch.float32)
        v[axis] = 1.0
        diffuse_vecs.append(v)
    # Add a second e0-aligned vector so prototype tilts toward e0:
    # prototype ~ 2*e0 + e1 + ... + e9 (norm = sqrt(13) ~ 3.606)
    # sim(e0, proto) = 2 / sqrt(13) ~ 0.555 > 0.45
    # sim(e_k, proto) = 1 / sqrt(13) ~ 0.277
    # mean_sim = (2*0.555 + 9*0.277) / 11 ~ 0.328 < 0.45
    diffuse_vecs.append(e0)
    diffuse_embs = torch.stack(diffuse_vecs, dim=0)

    clusters = cluster_blunders_and_calibrate(
        embeddings=diffuse_embs,
        max_clusters=1,
        min_cluster_size=1,
        min_threshold=0.45,
        seed=42,
    )
    assert len(clusters) == 1
    c = clusters[0]
    assert c["mean_sim"] < 0.45
    assert c["threshold"] >= 0.45


def test_train_new_experts_handles_top_k_crowding_without_crash() -> None:
    model = _make_tiny_model(seed=909)
    base_snapshot = {k: v.detach().clone() for k, v in model.base.state_dict().items()}

    board = chess.Board()
    legal = sorted(board.legal_moves, key=lambda m: m.uci())
    blunder = BlunderExample(
        fen=board.fen(),
        mimi_move_uci=legal[0].uci(),
        best_move_uci=legal[-1].uci(),
        cp_loss=200.0,
        eval_before_cp=50.0,
        eval_after_cp=-150.0,
        ply=1,
        phase="opening",
        game_idx=0,
    )

    prompt = torch.tensor([encode_fen_prompt(board)], dtype=torch.long)
    with torch.no_grad():
        emb = model.raw_prelude_embedding(prompt)[0]

    # Spawn 2 frozen experts with exact prototype match (gate == 1.0) to saturate top_k=2.
    model.spawn_expert(
        prototype=emb,
        threshold=0.1,
        rank=4,
        name="frozen_crowd_0",
        generation=1,
        n_samples=2,
    )
    model.spawn_expert(
        prototype=emb,
        threshold=0.1,
        rank=4,
        name="frozen_crowd_1",
        generation=1,
        n_samples=2,
    )
    model.freeze_all_experts()

    # Spawn a 3rd trainable expert with an opposite prototype and high threshold so it
    # is crowded out / never fires on the blunder batch, yielding loss.requires_grad == False.
    model.spawn_expert(
        prototype=-emb,
        threshold=0.99,
        rank=4,
        name="trainable_crowded_out",
        generation=2,
        n_samples=1,
    )

    stats = train_new_experts(
        model=model,
        blunders=[blunder],
        cluster_indices=[[0]],
        steps=3,
        loops=2,
        batch_size=1,
        kl_weight=0.0,
        seed=42,
    )

    assert stats["steps"] == 3
    assert stats["skipped_steps"] == 3
    assert stats["trainable_params"] > 0
    for name, before_tensor in base_snapshot.items():
        assert torch.equal(before_tensor, model.base.state_dict()[name]), (
            f"Base weight mutated: {name}"
        )


class _MultiPVMockEngine(MockEngine):
    """In-process MultiPV-aware mock engine."""

    def analyze(
        self,
        board: chess.Board,
        time_limit_s: float,
        multipv: int = 1,
    ) -> EngineAnalysis:
        if board.is_game_over():
            self.analyzed_terminal_count += 1
        self.analyzed_fens.append(board.fen())
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        best_uci = legal[-1].uci() if legal else ""
        k = max(1, int(multipv))
        top_moves: list[tuple[str, float]] = []
        if k > 1 and legal:
            for idx, mv in enumerate(reversed(legal[-k:])):
                top_moves.append((mv.uci(), self.score_cp - 25.0 * idx))
            top_moves.append(("z9z9", -50.0))
        return EngineAnalysis(
            best_move_uci=best_uci,
            score_cp=self.score_cp,
            top_moves=top_moves,
        )


class _StubSimpleEngine:
    """In-process stub for chess.engine.SimpleEngine (zero subprocesses)."""

    def __init__(self) -> None:
        self.configured: list[dict[str, object]] = []

    def configure(self, options: dict[str, object]) -> None:
        self.configured.append(dict(options))

    def analyse(
        self,
        board: chess.Board,
        limit: object,
        multipv: int | None = None,
    ) -> object:
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        if multipv is not None and int(multipv) > 1:
            k = min(int(multipv), len(legal))
            return [
                {
                    "score": chess.engine.PovScore(
                        chess.engine.Cp(120 - 30 * i), board.turn
                    ),
                    "pv": [legal[-(i + 1)]],
                }
                for i in range(k)
            ]
        return {
            "score": chess.engine.PovScore(chess.engine.Cp(120), board.turn),
            "pv": [legal[-1]],
        }


def test_multipv_blunder_roundtrip_sparring_and_stockfish_stub() -> None:
    board = chess.Board()
    legal = sorted(board.legal_moves, key=lambda m: m.uci())
    orig = BlunderExample(
        fen=board.fen(),
        mimi_move_uci=legal[0].uci(),
        best_move_uci=legal[-1].uci(),
        cp_loss=200.0,
        eval_before_cp=100.0,
        eval_after_cp=-100.0,
        game_idx=0,
        ply=1,
        phase="opening",
        top_moves=[(legal[-1].uci(), 100.0), (legal[-2].uci(), 70.0)],
    )
    as_d = orig.to_dict()
    restored = BlunderExample.from_dict(as_d)
    assert restored.top_moves == orig.top_moves

    legacy_d = dict(as_d)
    legacy_d.pop("top_moves")
    restored_legacy = BlunderExample.from_dict(legacy_d)
    assert restored_legacy.top_moves == []

    # MultiPV-aware mock engine populates valid MOVE_TO_ID top_moves
    model = _make_tiny_model(seed=1101)
    mpv_engine = _MultiPVMockEngine(score_cp=150.0)
    mpv_summary = run_sparring_match(
        model=model,
        engine=mpv_engine,
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=12,
        seed=42,
        multipv=3,
    )
    assert len(mpv_summary.blunders) > 0
    for b in mpv_summary.blunders:
        assert len(b.top_moves) >= 2
        assert all(uci != "z9z9" for uci, _cp in b.top_moves)
        for uci, _cp in b.top_moves:
            assert uci in MOVE_TO_ID

    # Legacy 2-arg MockEngine falls back cleanly when multipv=3 is requested
    legacy_engine = MockEngine(score_cp=150.0)
    legacy_summary = run_sparring_match(
        model=model,
        engine=legacy_engine,
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=12,
        seed=42,
        multipv=3,
    )
    assert len(legacy_summary.blunders) > 0
    for b in legacy_summary.blunders:
        assert b.top_moves == []

    # StockfishEngine.analyze MultiPV parsing with in-process stub (zero subprocesses)
    sf = StockfishEngine.__new__(StockfishEngine)
    sf._threads = 1
    sf._hash_mb = 16
    sf._elo = None
    sf._skill_level = None
    sf._engine = _StubSimpleEngine()  # type: ignore[assignment]

    res_mpv = sf.analyze(board, time_limit_s=0.01, multipv=3)
    assert len(res_mpv.top_moves) == 3
    assert res_mpv.best_move_uci == res_mpv.top_moves[0][0]
    assert res_mpv.score_cp == res_mpv.top_moves[0][1]
    assert [cp for _, cp in res_mpv.top_moves] == [120.0, 90.0, 60.0]

    res_single = sf.analyze(board, time_limit_s=0.01, multipv=1)
    assert res_single.top_moves == []
    assert res_single.best_move_uci == legal[-1].uci()
    assert res_single.score_cp == 120.0


def test_train_new_experts_soft_multipv_and_motif_loss() -> None:
    board = chess.Board()
    legal = sorted(board.legal_moves, key=lambda m: m.uci())
    m1, m2 = legal[-1].uci(), legal[-2].uci()
    id1, id2 = MOVE_TO_ID[m1], MOVE_TO_ID[m2]
    prompt = torch.tensor([encode_fen_prompt(board)], dtype=torch.long)

    # (a) Soft MultiPV targets raise combined probability mass on top-2 moves
    model_soft = _make_tiny_model(seed=1201)
    with torch.no_grad():
        emb = model_soft.board_embedding(prompt)[0]
    model_soft.spawn_expert(
        prototype=emb,
        threshold=0.1,
        rank=4,
        name="soft_exp",
        generation=1,
        n_samples=1,
    )
    with torch.no_grad():
        probs_before = torch.softmax(model_soft(prompt, n_loops=2)[0, -1].float(), dim=-1)
        mass_before = float((probs_before[id1] + probs_before[id2]).item())

    blunder_soft = BlunderExample(
        fen=board.fen(),
        mimi_move_uci=legal[0].uci(),
        best_move_uci=m1,
        cp_loss=200.0,
        eval_before_cp=100.0,
        eval_after_cp=-100.0,
        game_idx=0,
        ply=1,
        phase="opening",
        top_moves=[(m1, 100.0), (m2, 70.0)],
    )
    train_new_experts(
        model=model_soft,
        blunders=[blunder_soft],
        cluster_indices=[[0]],
        steps=25,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=1,
        seed=42,
        cp_temp=80.0,
    )
    with torch.no_grad():
        probs_after = torch.softmax(model_soft(prompt, n_loops=2)[0, -1].float(), dim=-1)
        mass_after = float((probs_after[id1] + probs_after[id2]).item())
    assert mass_after > mass_before

    # (b) Fallback to 1-hot CE when top_moves is empty
    model_hard = _make_tiny_model(seed=1202)
    with torch.no_grad():
        emb_h = model_hard.board_embedding(prompt)[0]
    model_hard.spawn_expert(
        prototype=emb_h,
        threshold=0.1,
        rank=4,
        name="hard_exp",
        generation=1,
        n_samples=1,
    )
    with torch.no_grad():
        p1_before = float(torch.softmax(model_hard(prompt, n_loops=2)[0, -1].float(), dim=-1)[id1].item())
    blunder_hard = BlunderExample(
        fen=board.fen(),
        mimi_move_uci=legal[0].uci(),
        best_move_uci=m1,
        cp_loss=200.0,
        eval_before_cp=100.0,
        eval_after_cp=-100.0,
        game_idx=0,
        ply=1,
        phase="opening",
        top_moves=[],
    )
    train_new_experts(
        model=model_hard,
        blunders=[blunder_hard],
        cluster_indices=[[0]],
        steps=25,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=1,
        seed=42,
        cp_temp=80.0,
    )
    with torch.no_grad():
        p1_after = float(torch.softmax(model_hard(prompt, n_loops=2)[0, -1].float(), dim=-1)[id1].item())
    assert p1_after > p1_before

    # (c) Motif-neighborhood CE loss lowers NLL on motif examples
    model_motif = _make_tiny_model(seed=1203)
    with torch.no_grad():
        emb_m = model_motif.board_embedding(prompt)[0]
    model_motif.spawn_expert(
        prototype=emb_m,
        threshold=0.1,
        rank=4,
        name="motif_exp",
        generation=1,
        n_samples=1,
    )
    motif_prompts = prompt.clone()
    motif_targets = torch.tensor([id2], dtype=torch.long)
    nll_before = evaluate_fen_dataset(model_motif, motif_prompts, motif_targets, loops=2)["val_nll"]
    train_new_experts(
        model=model_motif,
        blunders=[blunder_hard],
        cluster_indices=[[0]],
        steps=25,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=1,
        seed=42,
        motif_prompts=motif_prompts,
        motif_targets=motif_targets,
        motif_weight=1.0,
        blunder_weight=0.0,
    )
    nll_after = evaluate_fen_dataset(model_motif, motif_prompts, motif_targets, loops=2)["val_nll"]
    assert nll_after < nll_before


def test_motif_pool_from_shard_and_retrieve(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=1301)
    shard_path = tmp_path / "motif_shard.bin"
    _write_packed_fen_shard(shard_path, n_rows=2)

    pool = MotifPool.from_shard(model, shard_path, max_positions=14, seed=42, batch_size=8)
    assert pool.prompts.shape == (14, FEN_PROMPT_LEN)
    assert pool.targets.shape == (14,)
    assert pool.embeddings.shape == (14, TINY_CFG.hidden)

    proto = pool.embeddings[0]
    proto_norm = torch.nn.functional.normalize(proto, dim=0, eps=1e-8)
    all_sims = pool.embeddings @ proto_norm
    sorted_sims, _ = torch.sort(all_sims, descending=True)
    # Threshold strictly below top-5 (or median) to test filtering + max_k capping
    thr = float(sorted_sims[5].item())

    mp, mt = pool.retrieve(proto, threshold=thr, max_k=3)
    assert mp.shape == (3, FEN_PROMPT_LEN)
    assert mt.shape == (3,)
    with torch.no_grad():
        ret_embs = model.board_embedding(mp)
        ret_sims = (ret_embs @ proto_norm).tolist()
    assert all(s > thr for s in ret_sims)
    assert ret_sims == sorted(ret_sims, reverse=True)

    # Empty return when nothing exceeds threshold
    empty_p, empty_t = pool.retrieve(proto, threshold=1.01, max_k=5)
    assert empty_p.shape == (0, FEN_PROMPT_LEN)
    assert empty_t.shape == (0,)


def test_run_generation_novelty_spacing_skip(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=1401)
    shard_path = tmp_path / "val.bin"
    _write_packed_fen_shard(shard_path, n_rows=2)
    val_prompts, val_targets = unpack_fen_shard(shard_path)

    # Pre-mine blunders with the same seed/engine to get the exact cluster prototype
    probe_summary = run_sparring_match(
        model=model,
        engine=MockEngine(score_cp=150.0),
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        seed=42,
    )
    assert len(probe_summary.blunders) > 0
    b_prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(b.fen)) for b in probe_summary.blunders],
        dtype=torch.long,
    )
    with torch.no_grad():
        b_embs = model.board_embedding(b_prompts)
    clusters = cluster_blunders_and_calibrate(
        b_embs,
        max_clusters=1,
        min_cluster_size=1,
        seed=42,
    )
    assert len(clusters) == 1
    model.spawn_expert(
        prototype=clusters[0]["prototype"],
        threshold=clusters[0]["threshold"],
        rank=4,
        name="existing_motif_expert",
        generation=0,
        n_samples=len(clusters[0]["indices"]),
    )
    assert len(model.experts) == 1

    cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=10,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=0.5,
        novelty_max_sim=0.80,
        seed=42,
    )
    out_dir = tmp_path / "run_novelty_skip"
    rec = run_generation(
        model=model,
        engine=MockEngine(score_cp=150.0),
        output_dir=out_dir,
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        gen0_val_nll=7.0,
    )
    assert rec["committed"] is False
    assert rec["rollback_reason"] == "no_novel_motifs"
    assert rec["expert_count"] == 1
    assert len(model.experts) == 1

    ledger = json.loads((out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()[0])
    for key in ("motif_neighbors_used", "gen0_val_nll_delta", "skipped_train_steps"):
        assert key in ledger


def test_run_generation_cumulative_forgetting_gate_rollback(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=1501)
    shard_path = tmp_path / "val.bin"
    _write_packed_fen_shard(shard_path, n_rows=2)
    val_prompts, val_targets = unpack_fen_shard(shard_path)

    cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=1.0,
        batch_size=8,
        forget_limit=10.0,
        cumulative_forget_limit=0.0,
        seed=42,
    )
    out_dir = tmp_path / "run_cum_forget"
    rec = run_generation(
        model=model,
        engine=MockEngine(score_cp=150.0),
        output_dir=out_dir,
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        gen0_val_nll=0.0,  # Well below val_before["val_nll"]
    )
    assert rec["committed"] is False
    assert rec["rollback_reason"] == "cumulative_forgetting_limit_exceeded"
    assert rec["expert_count"] == 0
    assert len(model.experts) == 0
    assert rec["gen0_val_nll_delta"] is not None
    assert rec["gen0_val_nll_delta"] > 0.0

    ledger = json.loads((out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert ledger["gen0_val_nll_delta"] == rec["gen0_val_nll_delta"]


def test_run_generation_require_val_improve_gate(tmp_path: Path) -> None:
    cfg_req = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=20,
        lr=2e-2,
        kl_weight=0.0,
        batch_size=8,
        forget_limit=10.0,
        require_val_improve=True,
        seed=42,
    )

    # Probe exact mined blunders for seed=1601 so we can construct deterministic val sets
    model_probe = _make_tiny_model(seed=1601)
    probe = run_sparring_match(
        model=model_probe,
        engine=MockEngine(score_cp=150.0),
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        seed=42,
    )
    blunder_val_prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(b.fen)) for b in probe.blunders],
        dtype=torch.long,
    )
    conflicting_val_targets = torch.tensor(
        [MOVE_TO_ID[b.mimi_move_uci] for b in probe.blunders],
        dtype=torch.long,
    )
    aligned_val_targets = torch.tensor(
        [MOVE_TO_ID[b.best_move_uci] for b in probe.blunders],
        dtype=torch.long,
    )

    # (a) Rollback when blunder_fix_acc improves within forget_limit yet val_nll worsens
    model_rb = _make_tiny_model(seed=1601)
    rec_rb = run_generation(
        model=model_rb,
        engine=MockEngine(score_cp=150.0),
        output_dir=tmp_path / "run_req_val_rb",
        cfg=cfg_req,
        val_prompts=blunder_val_prompts,
        val_targets=conflicting_val_targets,
    )
    assert rec_rb["blunder_fix_acc_after"] > rec_rb["blunder_fix_acc_before"]
    assert rec_rb["val_nll_delta"] >= 0.0
    assert rec_rb["committed"] is False
    assert rec_rb["rollback_reason"] == "no_val_improvement"
    assert len(model_rb.experts) == 0

    # (b) Commit when val_nll_delta < 0.0
    model_ok = _make_tiny_model(seed=1601)
    rec_ok = run_generation(
        model=model_ok,
        engine=MockEngine(score_cp=150.0),
        output_dir=tmp_path / "run_req_val_ok",
        cfg=cfg_req,
        val_prompts=blunder_val_prompts,
        val_targets=aligned_val_targets,
    )
    assert rec_ok["val_nll_delta"] < 0.0
    assert rec_ok["committed"] is True
    assert rec_ok["rollback_reason"] is None
    assert len(model_ok.experts) == 1

    # (c) Regression: when a trained prior expert already exists and co-fires on motif val boards,
    # motif_val_before is evaluated BEFORE spawning the new expert so zero-init dilution cannot
    # fool require_val_improve into falsely committing.
    assert GenerationConfig().novelty_max_sim == 0.95
    cfg_dilute = GenerationConfig(
        generation=2,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=1,
        lr=1e-4,
        kl_weight=0.0,
        batch_size=8,
        forget_limit=10.0,
        novelty_max_sim=1.0,
        require_val_improve=True,
        seed=42,
    )
    rec_dilute = run_generation(
        model=model_ok,
        engine=MockEngine(score_cp=150.0),
        output_dir=tmp_path / "run_req_val_dilute",
        cfg=cfg_dilute,
        val_prompts=blunder_val_prompts,
        val_targets=aligned_val_targets,
    )
    assert rec_dilute["committed"] is False
    assert rec_dilute["val_nll_delta"] >= 0.0
    assert len(model_ok.experts) == 1


def test_cli_v31_flags() -> None:
    parser = build_arg_parser()
    defaults = parser.parse_args(
        ["--base-ckpt", "base.pt", "--val-shard", "val.bin", "--stockfish", "sf"]
    )
    assert defaults.multipv == 1
    assert defaults.cp_temp == 80.0
    assert defaults.motif_pool_size == 0
    assert defaults.motif_neighbors == 768
    assert defaults.motif_weight == 1.0
    assert defaults.blunder_weight == 1.0
    assert defaults.novelty_max_sim == 0.95
    assert defaults.cumulative_forget_limit is None
    assert defaults.require_val_improve is False
    assert defaults.accum_blunders is False

    overrides = parser.parse_args(
        [
            "--base-ckpt",
            "base.pt",
            "--val-shard",
            "val.bin",
            "--stockfish",
            "sf",
            "--multipv",
            "3",
            "--cp-temp",
            "60.0",
            "--motif-pool-size",
            "5000",
            "--motif-neighbors",
            "256",
            "--motif-weight",
            "0.5",
            "--blunder-weight",
            "1.5",
            "--novelty-max-sim",
            "0.85",
            "--cumulative-forget-limit",
            "0.05",
            "--require-val-improve",
            "--accum-blunders",
        ]
    )
    assert overrides.multipv == 3
    assert overrides.cp_temp == 60.0
    assert overrides.motif_pool_size == 5000
    assert overrides.motif_neighbors == 256
    assert overrides.motif_weight == 0.5
    assert overrides.blunder_weight == 1.5
    assert overrides.novelty_max_sim == 0.85
    assert overrides.cumulative_forget_limit == 0.05
    assert overrides.require_val_improve is True
    assert overrides.accum_blunders is True


def test_filter_covered_blunders_partial_and_full_coverage(tmp_path: Path) -> None:
    val_shard = tmp_path / "val.bin"
    _write_packed_fen_shard(val_shard, n_rows=2, positions_per_row=7, opening_offset=0)
    val_prompts, val_targets = unpack_fen_shard(val_shard)

    # Probe deterministic mined blunders from MockEngine
    model_probe = _make_tiny_model(seed=1701)
    probe = run_sparring_match(
        model=model_probe,
        engine=MockEngine(score_cp=150.0),
        n_games=3,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=16,
        seed=42,
    )
    assert len(probe.blunders) >= 4
    b_prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(b.fen)) for b in probe.blunders],
        dtype=torch.long,
    )
    with torch.no_grad():
        raw_mean = model_probe.raw_prelude_embedding(b_prompts).mean(dim=0)
    model_probe.set_routing_mean(raw_mean)
    with torch.no_grad():
        b_embs = model_probe.board_embedding(b_prompts)

    two_clusters = cluster_blunders_and_calibrate(
        b_embs,
        max_clusters=2,
        min_cluster_size=1,
        seed=42,
    )
    assert len(two_clusters) == 2

    # (a) Partial coverage: pre-spawn an expert matching a strict subset of blunders
    model_partial = _make_tiny_model(seed=1701)
    model_partial.set_routing_mean(raw_mean)
    covered_proto = two_clusters[0]["prototype"]
    model_partial.spawn_expert(
        prototype=covered_proto,
        threshold=float(two_clusters[0]["threshold"]),
        rank=4,
        name="existing_partial",
        generation=0,
        n_samples=len(two_clusters[0]["indices"]),
    )
    with torch.no_grad():
        _, top_gates, _ = model_partial.route(b_embs)
        uncovered_mask = (top_gates.max(dim=-1).values <= 0.0).detach().cpu()
        uncovered_indices = torch.nonzero(uncovered_mask, as_tuple=False).flatten().tolist()
    n_uncovered = len(uncovered_indices)
    assert 0 < n_uncovered < len(b_embs)

    expected_uncovered_clusters = cluster_blunders_and_calibrate(
        b_embs[uncovered_indices],
        max_clusters=1,
        min_cluster_size=1,
        seed=42,
    )
    assert len(expected_uncovered_clusters) == 1
    expected_uncovered_proto = torch.nn.functional.normalize(
        expected_uncovered_clusters[0]["prototype"].float(), dim=0, eps=1e-8
    )

    out_partial = tmp_path / "run_filter_partial"
    cfg_partial = GenerationConfig(
        generation=1,
        n_games=3,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=16,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=0.0,
        batch_size=8,
        forget_limit=10.0,
        novelty_max_sim=0.80,
        filter_covered_blunders=True,
        seed=42,
    )
    rec_partial = run_generation(
        model=model_partial,
        engine=MockEngine(score_cp=150.0),
        output_dir=out_partial,
        cfg=cfg_partial,
        val_prompts=val_prompts,
        val_targets=val_targets,
    )
    assert rec_partial["blunders_mined"] == len(b_embs)
    assert rec_partial["uncovered_blunders"] == n_uncovered
    assert rec_partial["committed"] is True
    assert rec_partial["expert_count"] == 2
    assert len(model_partial.experts) == 2

    new_proto = torch.nn.functional.normalize(
        model_partial.experts[-1].prototype.detach().float().cpu(), dim=0, eps=1e-8
    )
    old_proto = torch.nn.functional.normalize(
        model_partial.experts[0].prototype.detach().float().cpu(), dim=0, eps=1e-8
    )
    assert float((new_proto @ expected_uncovered_proto).item()) > 0.999
    assert float((new_proto @ old_proto).item()) <= 0.80

    ledger_lines = (out_partial / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 1
    persisted = json.loads(ledger_lines[0])
    assert persisted["uncovered_blunders"] == n_uncovered

    # (b) Full coverage: pre-spawn an expert covering ALL blunders (threshold=-1.1)
    model_full = _make_tiny_model(seed=1701)
    model_full.set_routing_mean(raw_mean)
    model_full.spawn_expert(
        prototype=covered_proto,
        threshold=-1.1,
        rank=4,
        name="existing_full",
        generation=0,
        n_samples=len(b_embs),
    )
    out_full = tmp_path / "run_filter_full"
    rec_full = run_generation(
        model=model_full,
        engine=MockEngine(score_cp=150.0),
        output_dir=out_full,
        cfg=cfg_partial,
        val_prompts=val_prompts,
        val_targets=val_targets,
    )
    assert rec_full["committed"] is False
    assert rec_full["rollback_reason"] == "no_novel_motifs"
    assert rec_full["uncovered_blunders"] == 0
    assert len(model_full.experts) == 1


def test_candidate_clusters_selects_largest_novel_cluster(tmp_path: Path) -> None:
    val_shard = tmp_path / "val.bin"
    _write_packed_fen_shard(val_shard, n_rows=2, positions_per_row=7, opening_offset=0)
    val_prompts, val_targets = unpack_fen_shard(val_shard)

    model_probe = _make_tiny_model(seed=1702)
    probe = run_sparring_match(
        model=model_probe,
        engine=MockEngine(score_cp=150.0),
        n_games=3,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=16,
        seed=42,
    )
    assert len(probe.blunders) >= 4
    b_prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(b.fen)) for b in probe.blunders],
        dtype=torch.long,
    )
    with torch.no_grad():
        raw_mean = model_probe.raw_prelude_embedding(b_prompts).mean(dim=0)
    model_probe.set_routing_mean(raw_mean)
    with torch.no_grad():
        b_embs = model_probe.board_embedding(b_prompts)

    cand_clusters = cluster_blunders_and_calibrate(
        b_embs,
        max_clusters=4,
        min_cluster_size=1,
        seed=42,
    )
    cand_clusters = sorted(cand_clusters, key=lambda c: len(c["indices"]), reverse=True)
    assert len(cand_clusters) >= 2

    largest_proto = torch.nn.functional.normalize(
        cand_clusters[0]["prototype"].float(), dim=0, eps=1e-8
    )
    novelty_max_sim = 0.85
    expected_cluster = None
    for cand in cand_clusters[1:]:
        cand_proto = torch.nn.functional.normalize(cand["prototype"].float(), dim=0, eps=1e-8)
        if float((cand_proto @ largest_proto).item()) <= novelty_max_sim:
            expected_cluster = cand
            break
    assert expected_cluster is not None
    expected_proto = torch.nn.functional.normalize(
        expected_cluster["prototype"].float(), dim=0, eps=1e-8
    )

    model = _make_tiny_model(seed=1702)
    model.set_routing_mean(raw_mean)
    model.spawn_expert(
        prototype=largest_proto,
        threshold=0.5,
        rank=4,
        name="existing_largest",
        generation=0,
        n_samples=len(cand_clusters[0]["indices"]),
    )

    cfg = GenerationConfig(
        generation=1,
        n_games=3,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=16,
        max_clusters=1,
        candidate_clusters=4,
        min_cluster_size=1,
        rank=4,
        train_steps=15,
        lr=2e-2,
        kl_weight=0.0,
        batch_size=8,
        forget_limit=10.0,
        novelty_max_sim=novelty_max_sim,
        filter_covered_blunders=False,
        seed=42,
    )
    rec = run_generation(
        model=model,
        engine=MockEngine(score_cp=150.0),
        output_dir=tmp_path / "run_cand_clusters",
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
    )
    assert rec["committed"] is True
    assert rec["expert_count"] == 2
    assert len(model.experts) == 2

    spawned_proto = torch.nn.functional.normalize(
        model.experts[-1].prototype.detach().float().cpu(), dim=0, eps=1e-8
    )
    assert float((spawned_proto @ expected_proto).item()) > 0.999
    assert float((spawned_proto @ largest_proto).item()) <= novelty_max_sim


def test_cli_v32_flags_and_zero_scheduler_warnings() -> None:
    parser = build_arg_parser()
    defaults = parser.parse_args(
        ["--base-ckpt", "base.pt", "--val-shard", "val.bin", "--stockfish", "sf"]
    )
    assert defaults.filter_covered_blunders is False
    assert defaults.candidate_clusters == 0

    overrides = parser.parse_args(
        [
            "--base-ckpt",
            "base.pt",
            "--val-shard",
            "val.bin",
            "--stockfish",
            "sf",
            "--filter-covered-blunders",
            "--candidate-clusters",
            "6",
        ]
    )
    assert overrides.filter_covered_blunders is True
    assert overrides.candidate_clusters == 6

    # Skipped-step train_new_experts call must emit zero lr_scheduler.step() warnings
    model = _make_tiny_model(seed=1703)
    board = chess.Board()
    legal = sorted(board.legal_moves, key=lambda m: m.uci())
    blunder = BlunderExample(
        fen=board.fen(),
        mimi_move_uci=legal[0].uci(),
        best_move_uci=legal[-1].uci(),
        cp_loss=200.0,
        eval_before_cp=50.0,
        eval_after_cp=-150.0,
        ply=1,
        phase="opening",
        game_idx=0,
    )
    prompt = torch.tensor([encode_fen_prompt(board)], dtype=torch.long)
    with torch.no_grad():
        emb = model.raw_prelude_embedding(prompt)[0]
    model.spawn_expert(
        prototype=-emb,
        threshold=0.99,
        rank=4,
        name="never_fires",
        generation=1,
        n_samples=1,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = train_new_experts(
            model=model,
            blunders=[blunder],
            cluster_indices=[[0]],
            steps=3,
            loops=2,
            batch_size=1,
            kl_weight=0.0,
            seed=42,
        )
    assert stats["steps"] == 3
    assert stats["skipped_steps"] == 3
    scheduler_warnings = [
        w for w in caught if "lr_scheduler.step()" in str(w.message)
    ]
    assert scheduler_warnings == []


def test_choose_mimi_moves_batch_parity() -> None:
    model = _make_tiny_model(seed=1801)
    model.eval()

    # Empty board list returns []
    assert choose_mimi_moves_batch(model, [], loops=2, temp=0.0) == []

    # Build >= 4 distinct boards from openings
    boards: list[chess.Board] = []
    for _, ucis in OPENINGS[:5]:
        b = chess.Board()
        for uci in ucis:
            b.push(chess.Move.from_uci(uci))
        boards.append(b)
    assert len(boards) == 5

    # Greedy (temp=0.0) matches choose_mimi_move move-for-move
    batch_greedy = choose_mimi_moves_batch(model, boards, loops=2, temp=0.0)
    assert len(batch_greedy) == len(boards)
    for board, (batch_mv, batch_ms) in zip(boards, batch_greedy):
        single_mv, _ = choose_mimi_move(model, board, loops=2, temp=0.0)
        assert batch_mv == single_mv
        assert batch_ms >= 0.0

    # Seeded sampling (temp=0.2) matches choose_mimi_move with identically seeded generators
    batch_gens = [
        torch.Generator(device="cpu").manual_seed(100 + i)
        for i in range(len(boards))
    ]
    batch_sampled = choose_mimi_moves_batch(
        model,
        boards,
        loops=2,
        temp=0.2,
        generators=batch_gens,
    )
    assert len(batch_sampled) == len(boards)
    for i, (board, (batch_mv, _)) in enumerate(zip(boards, batch_sampled)):
        single_gen = torch.Generator(device="cpu").manual_seed(100 + i)
        single_mv, _ = choose_mimi_move(
            model,
            board,
            loops=2,
            temp=0.2,
            generator=single_gen,
        )
        assert batch_mv == single_mv

    # Mismatched generators length raises ValueError
    with pytest.raises(ValueError, match="generators length"):
        choose_mimi_moves_batch(
            model,
            boards,
            loops=2,
            temp=0.2,
            generators=[torch.Generator(device="cpu").manual_seed(1)],
        )


def test_run_sparring_match_parallel_parity_and_cleanup() -> None:
    model = _make_tiny_model(seed=1802)
    model.eval()

    def _blunder_tuples(summary) -> list[tuple]:
        return [
            (
                b.fen,
                b.mimi_move_uci,
                b.best_move_uci,
                b.cp_loss,
                b.game_idx,
                b.ply,
                b.phase,
            )
            for b in summary.blunders
        ]

    # Verify parity for both temp=0.0 and temp=0.15
    for temp in (0.0, 0.15):
        seq_engine = MockEngine(score_cp=150.0)
        seq_summary = run_sparring_match(
            model=model,
            engine=seq_engine,
            n_games=6,
            opp_elo=1320,
            loops=2,
            temp=temp,
            blunder_cp=150.0,
            max_plies=14,
            seed=42,
            workers=1,
        )

        par_engine = MockEngine(score_cp=150.0)
        spawned: list[MockEngine] = []

        def _make_clone() -> MockEngine:
            clone = MockEngine(score_cp=150.0)
            spawned.append(clone)
            return clone

        par_summary = run_sparring_match(
            model=model,
            engine=par_engine,
            n_games=6,
            opp_elo=1320,
            loops=2,
            temp=temp,
            blunder_cp=150.0,
            max_plies=14,
            seed=42,
            workers=4,
            engine_factory=_make_clone,
        )

        assert par_summary.wins == seq_summary.wins
        assert par_summary.draws == seq_summary.draws
        assert par_summary.losses == seq_summary.losses
        assert par_summary.score == seq_summary.score
        assert par_summary.est_elo == seq_summary.est_elo
        assert len(par_summary.games) == len(seq_summary.games) == 6
        for pg, sg in zip(par_summary.games, seq_summary.games):
            assert pg.game_idx == sg.game_idx
            assert pg.moves_uci == sg.moves_uci
            assert pg.plies == sg.plies
            assert pg.result == sg.result
            assert pg.termination == sg.termination
        assert _blunder_tuples(par_summary) == _blunder_tuples(seq_summary)

        # Pool lifecycle and terminal-analysis checks
        assert len(spawned) == 3
        assert par_engine.closed is False
        assert par_engine.analyzed_terminal_count == 0
        for clone in spawned:
            assert clone.configured_calls == par_engine.configured_calls
            assert clone.closed is True
            assert clone.analyzed_terminal_count == 0

    # Clean sequential fallback when workers=4 and engine_factory=None on MockEngine
    fb_engine = MockEngine(score_cp=150.0)
    fb_summary = run_sparring_match(
        model=model,
        engine=fb_engine,
        n_games=6,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        seed=42,
        workers=4,
        engine_factory=None,
    )
    ref_summary = run_sparring_match(
        model=model,
        engine=MockEngine(score_cp=150.0),
        n_games=6,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=14,
        seed=42,
        workers=1,
    )
    assert fb_summary.wins == ref_summary.wins
    assert fb_summary.draws == ref_summary.draws
    assert fb_summary.losses == ref_summary.losses
    assert fb_summary.score == ref_summary.score
    assert [g.moves_uci for g in fb_summary.games] == [g.moves_uci for g in ref_summary.games]
    assert fb_engine.closed is False

    # Exception cleanup: failing clone propagates RuntimeError and still closes all clones
    class _FailingMockEngine(MockEngine):
        def play(self, board: chess.Board, time_limit_s: float) -> chess.Move:
            raise RuntimeError("injected play failure")

        def analyze(self, board: chess.Board, time_limit_s: float) -> EngineAnalysis:
            raise RuntimeError("injected analyze failure")

    err_slot0 = MockEngine(score_cp=150.0)
    err_spawned: list[MockEngine] = []

    def _make_err_clone() -> MockEngine:
        clone = _FailingMockEngine(score_cp=150.0)
        err_spawned.append(clone)
        return clone

    with pytest.raises(RuntimeError, match="injected (play|analyze) failure"):
        run_sparring_match(
            model=model,
            engine=err_slot0,
            n_games=6,
            opp_elo=1320,
            loops=2,
            temp=0.0,
            blunder_cp=150.0,
            max_plies=14,
            seed=42,
            workers=4,
            engine_factory=_make_err_clone,
        )

    assert len(err_spawned) == 3
    assert err_slot0.closed is False
    assert all(clone.closed is True for clone in err_spawned)


def test_run_search_games_parallel_parity_and_cleanup() -> None:
    model = _make_tiny_model(seed=1803)
    model.eval()

    def _deterministic_move_fn(
        mdl, board: chess.Board, history: list[str], mimi_color: str
    ) -> tuple[chess.Move, float]:
        return choose_mimi_move(mdl, board, loops=2, temp=0.0)

    seq_engine = MockEngine(score_cp=150.0)
    seq_res = run_search_games_parallel(
        model=model,
        move_fn=_deterministic_move_fn,
        engine=seq_engine,
        n_games=6,
        opp_elo=1500,
        max_plies=14,
        workers=1,
    )

    threads_before = torch.get_num_threads()
    par_engine = MockEngine(score_cp=150.0)
    spawned: list[MockEngine] = []

    def _make_clone() -> MockEngine:
        clone = MockEngine(score_cp=150.0)
        spawned.append(clone)
        return clone

    par_res = run_search_games_parallel(
        model=model,
        move_fn=_deterministic_move_fn,
        engine=par_engine,
        n_games=6,
        opp_elo=1500,
        max_plies=14,
        workers=4,
        engine_factory=_make_clone,
    )

    assert torch.get_num_threads() == threads_before
    assert len(spawned) == 3
    assert par_engine.closed is False
    assert all(clone.closed is True for clone in spawned)

    for key in (
        "opp_elo",
        "n_games",
        "wins",
        "draws",
        "losses",
        "wdl",
        "score",
        "score_pct",
        "est_elo",
        "elo_clamped",
        "avg_plies",
    ):
        assert par_res[key] == seq_res[key], f"Mismatch on key {key}"

    assert len(par_res["games"]) == len(seq_res["games"]) == 6
    for pg, sg in zip(par_res["games"], seq_res["games"]):
        assert pg["game_idx"] == sg["game_idx"]
        assert pg["moves_uci"] == sg["moves_uci"]
        assert pg["plies"] == sg["plies"]
        assert pg["result"] == sg["result"]
        assert pg["termination"] == sg["termination"]

    # Exception cleanup: threads restored and clones closed when move_fn raises
    err_slot0 = MockEngine(score_cp=150.0)
    err_spawned: list[MockEngine] = []

    def _make_err_clone() -> MockEngine:
        clone = MockEngine(score_cp=150.0)
        err_spawned.append(clone)
        return clone

    def _failing_move_fn(
        mdl, board: chess.Board, history: list[str], mimi_color: str
    ) -> tuple[chess.Move, float]:
        raise RuntimeError("injected move_fn failure")

    with pytest.raises(RuntimeError, match="injected move_fn failure"):
        run_search_games_parallel(
            model=model,
            move_fn=_failing_move_fn,
            engine=err_slot0,
            n_games=6,
            opp_elo=1500,
            max_plies=14,
            workers=4,
            engine_factory=_make_err_clone,
        )

    assert torch.get_num_threads() == threads_before
    assert len(err_spawned) == 3
    assert err_slot0.closed is False
    assert all(clone.closed is True for clone in err_spawned)


def test_cli_sparring_workers_and_generation_config() -> None:
    assert GenerationConfig().sparring_workers == 1

    parser = build_arg_parser()
    defaults = parser.parse_args(
        ["--base-ckpt", "base.pt", "--val-shard", "val.bin", "--stockfish", "sf"]
    )
    assert defaults.sparring_workers == 1

    overrides = parser.parse_args(
        [
            "--base-ckpt",
            "base.pt",
            "--val-shard",
            "val.bin",
            "--stockfish",
            "sf",
            "--sparring-workers",
            "6",
        ]
    )
    assert overrides.sparring_workers == 6


def _mp_test_move_fn(
    model: GrowingLoopedDecoder,
    board: chess.Board,
    history: list[str],
    mimi_color: str,
    loops: int = 2,
) -> tuple[chess.Move, float]:
    return choose_mimi_move(model, board, loops=loops, temp=0.0)


def _mp_test_failing_move_fn(
    model: GrowingLoopedDecoder,
    board: chess.Board,
    history: list[str],
    mimi_color: str,
) -> tuple[chess.Move, float]:
    raise RuntimeError("intentional worker failure")


def _mp_test_engine_factory() -> MockEngine:
    return MockEngine(score_cp=150.0)


def test_run_search_games_multiprocess_parity_and_errors(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=2401)
    model.eval()
    ckpt_path = tmp_path / "tiny_v3.pt"
    save_v3_checkpoint(model, ckpt_path, meta={"mode": "fen"})

    tests_dir = Path(__file__).resolve().parent
    threads_before = torch.get_num_threads()

    seq_res = run_search_games_multiprocess(
        ckpt_path=ckpt_path,
        move_fn_import="test_v3_learning:_mp_test_move_fn",
        move_fn_kwargs={"loops": 2},
        engine_factory_import="test_v3_learning:_mp_test_engine_factory",
        n_games=4,
        opp_elo=1500,
        max_plies=12,
        workers=1,
        torch_threads_per_worker=1,
        extra_sys_paths=[tests_dir],
    )
    assert torch.get_num_threads() == threads_before

    mp_res = run_search_games_multiprocess(
        ckpt_path=ckpt_path,
        move_fn_import="test_v3_learning:_mp_test_move_fn",
        move_fn_kwargs={"loops": 2},
        engine_factory_import="test_v3_learning:_mp_test_engine_factory",
        n_games=4,
        opp_elo=1500,
        max_plies=12,
        workers=2,
        torch_threads_per_worker=1,
        extra_sys_paths=[tests_dir],
    )

    for key in (
        "opp_elo",
        "n_games",
        "wins",
        "draws",
        "losses",
        "wdl",
        "score",
        "score_pct",
        "est_elo",
        "elo_clamped",
        "avg_plies",
    ):
        assert mp_res[key] == seq_res[key], f"Mismatch on key {key}"

    assert len(mp_res["games"]) == len(seq_res["games"]) == 4
    for mg, sg in zip(mp_res["games"], seq_res["games"]):
        for gkey in (
            "game_idx",
            "opening",
            "mimi_color",
            "moves_uci",
            "plies",
            "result",
            "termination",
        ):
            assert mg[gkey] == sg[gkey], f"Mismatch on game key {gkey}"

    # n_games=0 returns clean empty summary dict
    empty_res = run_search_games_multiprocess(
        ckpt_path=ckpt_path,
        move_fn_import="test_v3_learning:_mp_test_move_fn",
        engine_factory_import="test_v3_learning:_mp_test_engine_factory",
        n_games=0,
        opp_elo=1500,
        workers=2,
        extra_sys_paths=[tests_dir],
    )
    assert empty_res["n_games"] == 0
    assert empty_res["wins"] == 0
    assert empty_res["draws"] == 0
    assert empty_res["losses"] == 0
    assert empty_res["games"] == []

    # Invalid engine args: neither or both supplied raise ValueError
    with pytest.raises(ValueError, match="exactly one"):
        run_search_games_multiprocess(
            ckpt_path=ckpt_path,
            move_fn_import="test_v3_learning:_mp_test_move_fn",
            n_games=2,
            workers=1,
            extra_sys_paths=[tests_dir],
        )

    with pytest.raises(ValueError, match="exactly one"):
        run_search_games_multiprocess(
            ckpt_path=ckpt_path,
            move_fn_import="test_v3_learning:_mp_test_move_fn",
            stockfish_path=tmp_path / "fake_sf",
            engine_factory_import="test_v3_learning:_mp_test_engine_factory",
            n_games=2,
            workers=1,
            extra_sys_paths=[tests_dir],
        )

    # Worker exception propagation
    with pytest.raises(RuntimeError, match="intentional worker failure"):
        run_search_games_multiprocess(
            ckpt_path=ckpt_path,
            move_fn_import="test_v3_learning:_mp_test_failing_move_fn",
            engine_factory_import="test_v3_learning:_mp_test_engine_factory",
            n_games=2,
            opp_elo=1500,
            max_plies=8,
            workers=2,
            torch_threads_per_worker=1,
            extra_sys_paths=[tests_dir],
        )


def test_app_search_move_for_model_and_state_restore() -> None:
    orig_model = mimi_app.state.model
    orig_meta = mimi_app.state.meta
    sentinel_model = object()
    sentinel_meta = {"mode": "sentinel"}
    model = _make_tiny_model(seed=2402)
    model.eval()
    board = chess.Board()

    try:
        mimi_app.state.model = sentinel_model
        mimi_app.state.meta = sentinel_meta

        mv_d2, ms_d2 = mimi_app.search_move_for_model(
            model=model,
            board=board,
            move_history=[],
            mimi_color="white",
            depth=2,
            beam=2,
            loops=2,
            max_nodes=64,
            max_time_s=5.0,
        )
        assert isinstance(mv_d2, chess.Move)
        assert mv_d2 in board.legal_moves
        assert ms_d2 > 0.0
        assert mimi_app.state.model is sentinel_model
        assert mimi_app.state.meta is sentinel_meta

        mv_d0, ms_d0 = mimi_app.search_move_for_model(
            model=model,
            board=board,
            move_history=[],
            mimi_color="white",
            depth=0,
            loops=2,
        )
        assert isinstance(mv_d0, chess.Move)
        assert mv_d0 in board.legal_moves
        assert ms_d0 > 0.0
        assert mimi_app.state.model is sentinel_model
        assert mimi_app.state.meta is sentinel_meta

        # Terminal checkmate board raises ValueError and still restores state
        mate_board = chess.Board()
        for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
            mate_board.push(chess.Move.from_uci(uci))
        assert mate_board.is_checkmate()

        with pytest.raises(ValueError, match="no legal moves"):
            mimi_app.search_move_for_model(
                model=model,
                board=mate_board,
                move_history=["f2f3", "e7e5", "g2g4", "d8h4"],
                mimi_color="white",
                depth=2,
                beam=2,
                loops=2,
            )
        assert mimi_app.state.model is sentinel_model
        assert mimi_app.state.meta is sentinel_meta
    finally:
        mimi_app.state.model = orig_model
        mimi_app.state.meta = orig_meta


def test_motif_trust_region_kl_ledger_and_cli(tmp_path: Path) -> None:
    # 1. Active-Cone Trust-Region KL strictly reduces KL divergence on motif_prompts
    model_no_kl = _make_tiny_model(seed=2403)
    model_with_kl = _make_tiny_model(seed=2403)

    blunders: list[BlunderExample] = []
    motif_prompt_rows: list[list[int]] = []
    motif_target_ids: list[int] = []
    for idx, (_, ucis) in enumerate(OPENINGS[:4]):
        b = chess.Board()
        for uci in ucis:
            b.push(chess.Move.from_uci(uci))
        legal = sorted(b.legal_moves, key=lambda m: m.uci())
        blunders.append(
            BlunderExample(
                fen=b.fen(),
                mimi_move_uci=legal[0].uci(),
                best_move_uci=legal[-1].uci(),
                cp_loss=200.0,
                eval_before_cp=50.0,
                eval_after_cp=-150.0,
                game_idx=idx,
                ply=len(ucis),
                phase="opening",
            )
        )
        b.push(legal[0])
        legal_next = sorted(b.legal_moves, key=lambda m: m.uci())
        motif_prompt_rows.append(encode_fen_prompt(b))
        motif_target_ids.append(MOVE_TO_ID[legal_next[0].uci()])

    motif_prompts = torch.tensor(motif_prompt_rows, dtype=torch.long)
    motif_targets = torch.tensor(motif_target_ids, dtype=torch.long)

    ref_logits = _compute_model_last_logits(model_no_kl, motif_prompts, loops=2, batch_size=8)
    proto = F.normalize(torch.ones(TINY_CFG.hidden, dtype=torch.float32), dim=0)

    for mdl in (model_no_kl, model_with_kl):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(999)
            mdl.spawn_expert(
                prototype=proto,
                threshold=-1.0,
                rank=4,
                name="kl_test_expert",
                generation=1,
                n_samples=len(blunders),
            )
        mdl.freeze_all()
        for p in mdl.experts[-1].parameters():
            p.requires_grad = True

    train_new_experts(
        model=model_no_kl,
        blunders=blunders,
        cluster_indices=[list(range(len(blunders)))],
        steps=20,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=4,
        seed=77,
        motif_prompts=motif_prompts,
        motif_targets=motif_targets,
        motif_weight=0.0,
        motif_kl_weight=0.0,
        motif_ref_logits=None,
    )
    train_new_experts(
        model=model_with_kl,
        blunders=blunders,
        cluster_indices=[list(range(len(blunders)))],
        steps=20,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=4,
        seed=77,
        motif_prompts=motif_prompts,
        motif_targets=motif_targets,
        motif_weight=0.0,
        motif_kl_weight=2.0,
        motif_ref_logits=ref_logits,
    )

    logits_no_kl = _compute_model_last_logits(model_no_kl, motif_prompts, loops=2, batch_size=8)
    logits_with_kl = _compute_model_last_logits(model_with_kl, motif_prompts, loops=2, batch_size=8)
    kl_no_kl = float(
        F.kl_div(
            F.log_softmax(logits_no_kl, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        ).item()
    )
    kl_with_kl = float(
        F.kl_div(
            F.log_softmax(logits_with_kl, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        ).item()
    )
    assert kl_with_kl < kl_no_kl

    # motif_ref_logits=None fallback works cleanly
    model_fb = _make_tiny_model(seed=2403)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(999)
        model_fb.spawn_expert(
            prototype=proto,
            threshold=-1.0,
            rank=4,
            name="kl_fb_expert",
            generation=1,
            n_samples=len(blunders),
        )
    model_fb.freeze_all()
    for p in model_fb.experts[-1].parameters():
        p.requires_grad = True
    fb_stats = train_new_experts(
        model=model_fb,
        blunders=blunders,
        cluster_indices=[list(range(len(blunders)))],
        steps=5,
        lr=1e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=4,
        seed=77,
        motif_prompts=motif_prompts,
        motif_targets=motif_targets,
        motif_weight=0.0,
        motif_kl_weight=1.0,
        motif_ref_logits=None,
    )
    assert fb_stats["steps"] == 5

    # 2. run_generation ledger telemetry for motif_val_before/after/delta
    val_shard = tmp_path / "val_motif.bin"
    _write_packed_fen_shard(val_shard, n_rows=2, positions_per_row=7)
    val_prompts, val_targets = unpack_fen_shard(val_shard)

    gen_dir = tmp_path / "gen_motif_kl"
    gen_model = _make_tiny_model(seed=2404)
    cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=10,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        min_threshold=-1.0,
        max_threshold=0.95,
        threshold_margin=0.0,
        train_steps=8,
        lr=1e-2,
        kl_weight=0.0,
        motif_kl_weight=1.0,
        require_val_improve=False,
        batch_size=8,
        seed=42,
    )
    rec = run_generation(
        model=gen_model,
        engine=MockEngine(score_cp=150.0),
        output_dir=gen_dir,
        cfg=cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
    )
    ledger_lines = [
        json.loads(line)
        for line in (gen_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger_lines) == 1
    assert ledger_lines[0]["motif_val_before"] == rec["motif_val_before"]
    assert isinstance(rec["motif_val_before"], float)
    assert isinstance(rec["motif_val_after"], float)
    assert rec["motif_val_delta"] == pytest.approx(
        rec["motif_val_after"] - rec["motif_val_before"]
    )

    # Early return (no_blunders_mined) records None for motif_val_*
    early_dir = tmp_path / "gen_no_blunders"
    early_cfg = GenerationConfig(
        generation=1,
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=99999.0,
        max_plies=8,
        motif_kl_weight=1.0,
        require_val_improve=False,
        seed=42,
    )
    early_rec = run_generation(
        model=_make_tiny_model(seed=2404),
        engine=MockEngine(score_cp=150.0),
        output_dir=early_dir,
        cfg=early_cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
    )
    assert early_rec["rollback_reason"] == "no_blunders_mined"
    assert early_rec["motif_val_before"] is None
    assert early_rec["motif_val_after"] is None
    assert early_rec["motif_val_delta"] is None

    # 3. GenerationConfig and CLI default/override
    assert GenerationConfig().motif_kl_weight == 0.0
    parser = build_arg_parser()
    defaults = parser.parse_args(
        ["--base-ckpt", "base.pt", "--val-shard", "val.bin", "--stockfish", "sf"]
    )
    assert defaults.motif_kl_weight == 0.0
    overrides = parser.parse_args(
        [
            "--base-ckpt",
            "base.pt",
            "--val-shard",
            "val.bin",
            "--stockfish",
            "sf",
            "--motif-kl-weight",
            "1.5",
        ]
    )
    assert overrides.motif_kl_weight == pytest.approx(1.5)


class _CloneableMultiPVMockEngine(_MultiPVMockEngine):
    """In-process MultiPV mock engine with clone_factory() and deterministic mixed cp_loss."""

    def __init__(
        self,
        score_cp: float = 150.0,
        low_cp: float | None = None,
        high_cp: float | None = None,
    ) -> None:
        super().__init__(score_cp=score_cp)
        self.low_cp = low_cp
        self.high_cp = high_cp

    def analyze(
        self,
        board: chess.Board,
        time_limit_s: float,
        multipv: int = 1,
    ) -> EngineAnalysis:
        if board.is_game_over():
            self.analyzed_terminal_count += 1
        self.analyzed_fens.append(board.fen())
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        best_uci = legal[-1].uci() if legal else ""
        if self.low_cp is not None and self.high_cp is not None:
            cp = float(self.low_cp if (board.ply() % 4 < 2) else self.high_cp)
        else:
            cp = self.score_cp
        k = max(1, int(multipv))
        top_moves: list[tuple[str, float]] = []
        if k > 1 and legal:
            for idx, mv in enumerate(reversed(legal[-k:])):
                top_moves.append((mv.uci(), cp - 25.0 * idx))
        return EngineAnalysis(
            best_move_uci=best_uci,
            score_cp=cp,
            top_moves=top_moves,
        )

    def clone_factory(self):
        score_cp = self.score_cp
        low_cp = self.low_cp
        high_cp = self.high_cp

        def _make() -> _CloneableMultiPVMockEngine:
            return _CloneableMultiPVMockEngine(
                score_cp=score_cp,
                low_cp=low_cp,
                high_cp=high_cp,
            )

        return _make


def test_diverse_openings_and_analyzed_positions_parity() -> None:
    assert len(OPENINGS) == 6
    assert isinstance(DIVERSE_OPENINGS, tuple)
    assert len(DIVERSE_OPENINGS) == 24

    names: set[str] = set()
    seqs: set[tuple[str, ...]] = set()
    fens: set[str] = set()
    for name, ucis in DIVERSE_OPENINGS:
        assert name not in names
        names.add(name)
        seq = tuple(ucis)
        assert len(seq) == 4
        assert seq not in seqs
        seqs.add(seq)
        board = chess.Board()
        for uci in seq:
            mv = chess.Move.from_uci(uci)
            assert mv in board.legal_moves
            board.push(mv)
        assert not board.is_game_over()
        fens.add(board.fen())
    assert len(fens) == 24

    model = _make_tiny_model(seed=2501)
    engine_1 = _CloneableMultiPVMockEngine(low_cp=50.0, high_cp=200.0)
    engine_4 = _CloneableMultiPVMockEngine(low_cp=50.0, high_cp=200.0)

    s1 = run_sparring_match(
        model=model,
        engine=engine_1,
        n_games=4,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=250.0,
        max_plies=14,
        seed=42,
        openings=DIVERSE_OPENINGS,
        multipv=3,
        workers=1,
    )
    s4 = run_sparring_match(
        model=model,
        engine=engine_4,
        n_games=4,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=250.0,
        max_plies=14,
        seed=42,
        openings=DIVERSE_OPENINGS,
        multipv=3,
        workers=4,
    )

    assert len(s1.blunders) > 0
    assert len(s1.analyzed_positions) >= len(s1.blunders)
    assert any(p.cp_loss < 250.0 for p in s1.analyzed_positions)
    assert all(b.cp_loss >= 250.0 for b in s1.blunders)

    s1_dict = s1.to_dict()
    assert "analyzed_positions" in s1_dict
    assert len(s1_dict["analyzed_positions"]) == len(s1.analyzed_positions)

    assert [g.game_idx for g in s1.games] == [g.game_idx for g in s4.games] == [0, 1, 2, 3]
    for list_1, list_4 in (
        (s1.blunders, s4.blunders),
        (s1.analyzed_positions, s4.analyzed_positions),
    ):
        assert len(list_1) == len(list_4)
        for ex1, ex4 in zip(list_1, list_4):
            assert ex1.game_idx == ex4.game_idx
            assert ex1.fen == ex4.fen
            assert ex1.mimi_move_uci == ex4.mimi_move_uci
            assert ex1.best_move_uci == ex4.best_move_uci
            assert ex1.cp_loss == pytest.approx(ex4.cp_loss)
            assert ex1.ply == ex4.ply
            assert ex1.phase == ex4.phase
            assert ex1.top_moves == ex4.top_moves


def test_sf_distill_eval_and_cone_training() -> None:
    model = _make_tiny_model(seed=2502)

    # 1. evaluate_sf_distill_set on empty list
    empty_metrics = evaluate_sf_distill_set(model, [], loops=2, batch_size=4)
    assert empty_metrics == {
        "sf_val_ce": 0.0,
        "sf_val_top1": 0.0,
        "sf_val_top3": 0.0,
        "sf_val_entropy": 0.0,
        "sf_val_activation_rate": 0.0,
    }

    # Build MultiPV + single-move fallback examples
    boards: list[chess.Board] = []
    for _, ucis in DIVERSE_OPENINGS[:4]:
        b = chess.Board()
        for uci in ucis:
            b.push(chess.Move.from_uci(uci))
        boards.append(b)

    examples: list[BlunderExample] = []
    for i, b in enumerate(boards):
        legal = sorted(b.legal_moves, key=lambda m: m.uci())
        m1, m2 = legal[-1].uci(), legal[-2].uci()
        top_moves = [(m1, 120.0), (m2, 80.0)] if i % 2 == 0 else []
        examples.append(
            BlunderExample(
                fen=b.fen(),
                mimi_move_uci=legal[0].uci(),
                best_move_uci=m1,
                cp_loss=180.0 if i % 2 == 0 else 40.0,
                eval_before_cp=120.0,
                eval_after_cp=-60.0,
                game_idx=0,
                ply=4 + i,
                phase="opening",
                top_moves=top_moves,
            )
        )

    cp_temp = 80.0
    metrics = evaluate_sf_distill_set(model, examples, loops=2, batch_size=2, cp_temp=cp_temp)
    prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(ex.fen)) for ex in examples],
        dtype=torch.long,
    )
    with torch.no_grad():
        logits = model(prompts, n_loops=2)[:, -1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
    expected_ces: list[float] = []
    for i, ex in enumerate(examples):
        q = torch.zeros(model.cfg.vocab_size, dtype=torch.float32)
        if ex.top_moves:
            ids = [MOVE_TO_ID[u] for u, _ in ex.top_moves]
            cps = torch.tensor([c for _, c in ex.top_moves], dtype=torch.float32)
            probs = torch.softmax((cps - cps.max()) / cp_temp, dim=0)
            for mid, p in zip(ids, probs.tolist()):
                q[mid] = p
        else:
            q[MOVE_TO_ID[ex.best_move_uci]] = 1.0
        expected_ces.append(float(-(q * log_probs[i]).sum().item()))

    assert metrics["sf_val_ce"] == pytest.approx(sum(expected_ces) / len(expected_ces), rel=1e-5)
    assert 0.0 <= metrics["sf_val_top1"] <= 100.0
    assert 0.0 <= metrics["sf_val_activation_rate"] <= 1.0

    # 2. _retrieve_fresh_cone_examples filtering, max_k, and descending similarity order
    proto = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    pool_embs = torch.tensor(
        [
            [0.40, 0.9165, 0.0, 0.0],  # sim ~0.40 (below 0.60 - 0.05 = 0.55)
            [0.80, 0.60, 0.0, 0.0],    # sim = 0.80
            [0.95, 0.3122, 0.0, 0.0],  # sim ~0.95
            [0.60, 0.80, 0.0, 0.0],    # sim = 0.60 (above 0.55)
        ],
        dtype=torch.float32,
    )
    retrieved = _retrieve_fresh_cone_examples(
        examples,
        pool_embs,
        proto,
        threshold=0.60,
        max_k=2,
        sim_slack=0.05,
    )
    assert len(retrieved) == 2
    assert [ex.fen for ex in retrieved] == [examples[2].fen, examples[1].fen]

    # 3. train_new_experts with distill_examples, cp_loss_weighting, and distill_kl_weight
    with torch.no_grad():
        emb_proto = model.board_embedding(prompts).mean(dim=0)
    ref_logits = _compute_model_last_logits(model, prompts, loops=2, batch_size=4)

    def _spawn_clone(seed: int) -> GrowingLoopedDecoder:
        m = _make_tiny_model(seed=seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(777)
            m.spawn_expert(
                prototype=emb_proto,
                threshold=-1.0,
                rank=4,
                name="distill_exp",
                generation=1,
                n_samples=len(examples),
            )
        m.freeze_all()
        for p in m.experts[-1].parameters():
            p.requires_grad = True
        return m

    model_no_kl = _spawn_clone(seed=2502)
    model_with_kl = _spawn_clone(seed=2502)
    ce_before = evaluate_sf_distill_set(model_with_kl, examples, loops=2, batch_size=4)["sf_val_ce"]

    train_new_experts(
        model=model_no_kl,
        blunders=examples[:1],
        cluster_indices=[[0]],
        steps=20,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=4,
        seed=99,
        distill_examples=examples,
        distill_weight=1.5,
        distill_kl_weight=0.0,
        distill_ref_logits=ref_logits,
        cp_loss_weighting=True,
    )
    train_new_experts(
        model=model_with_kl,
        blunders=examples[:1],
        cluster_indices=[[0]],
        steps=20,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=4,
        seed=99,
        distill_examples=examples,
        distill_weight=1.5,
        distill_kl_weight=2.0,
        distill_ref_logits=ref_logits,
        cp_loss_weighting=True,
    )

    ce_after = evaluate_sf_distill_set(model_with_kl, examples, loops=2, batch_size=4)["sf_val_ce"]
    assert ce_after < ce_before

    with torch.no_grad():
        logits_no_kl = model_no_kl(prompts, n_loops=2)[:, -1, :].float()
        logits_with_kl = model_with_kl(prompts, n_loops=2)[:, -1, :].float()
    kl_no_kl = float(
        F.kl_div(
            F.log_softmax(logits_no_kl, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        ).item()
    )
    kl_with_kl = float(
        F.kl_div(
            F.log_softmax(logits_with_kl, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        ).item()
    )
    assert kl_with_kl < kl_no_kl

    # distill_ref_logits=None fallback + blunder_weight=0.0
    model_fb = _spawn_clone(seed=2502)
    fb_stats = train_new_experts(
        model=model_fb,
        blunders=examples[:1],
        cluster_indices=[[0]],
        steps=5,
        lr=1e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=4,
        seed=99,
        blunder_weight=0.0,
        distill_examples=examples,
        distill_weight=1.5,
        distill_kl_weight=1.0,
        distill_ref_logits=None,
        cp_loss_weighting=True,
    )
    assert fb_stats["steps"] == 5

    # Mismatched distill_ref_logits row count raises ValueError
    with pytest.raises(ValueError, match="distill_ref_logits"):
        train_new_experts(
            model=model_fb,
            blunders=examples[:1],
            cluster_indices=[[0]],
            steps=2,
            lr=1e-2,
            kl_weight=0.0,
            loops=2,
            batch_size=4,
            seed=99,
            distill_examples=examples,
            distill_weight=1.5,
            distill_kl_weight=1.0,
            distill_ref_logits=ref_logits[:-1],
        )


def test_v35_fresh_distill_sf_val_gate_and_cli(tmp_path: Path) -> None:
    # 1. End-to-end run_recursive_learning with fresh distillation + SF validation
    base_model = _make_tiny_model(seed=2503)
    base_ckpt = tmp_path / "base_v35.pt"
    save_v3_checkpoint(base_model, base_ckpt, meta={"mode": "fen"})

    val_shard = tmp_path / "val_v35.bin"
    _write_packed_fen_shard(val_shard, n_rows=2, positions_per_row=7)

    out_dir = tmp_path / "v35_run"
    base_cfg = GenerationConfig(
        n_games=2,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=12,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        min_threshold=-1.0,
        max_threshold=0.95,
        threshold_margin=0.0,
        train_steps=8,
        lr=1e-2,
        kl_weight=0.0,
        batch_size=8,
        forget_limit=1.0,
        require_val_improve=False,
        multipv=3,
        diverse_openings=True,
        use_fresh_distill=True,
        fresh_distill_k=8,
        fresh_distill_weight=1.5,
        fresh_distill_kl_weight=0.5,
        cp_loss_weighting=True,
        max_fresh_pool=12,
        seed=42,
    )
    summary = run_recursive_learning(
        base_ckpt=base_ckpt,
        val_shard=val_shard,
        output_dir=out_dir,
        engine=_CloneableMultiPVMockEngine(score_cp=150.0),
        generations=2,
        base_cfg=base_cfg,
        val_positions=14,
        replay_positions=8,
        sf_val_games=2,
    )
    assert 0 < summary["final_fresh_pool_size"] <= 12
    assert summary["sf_val_positions"] > 0

    ledger_lines = [
        json.loads(line)
        for line in (out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger_lines) == 2
    sf_keys = (
        "fresh_distill_used",
        "sf_val_ce_before",
        "sf_val_ce_after",
        "sf_val_ce_delta",
        "sf_val_top1_before",
        "sf_val_top1_after",
        "sf_motif_val_ce_before",
        "sf_motif_val_ce_after",
        "sf_motif_val_ce_delta",
    )
    for rec in ledger_lines:
        for k in sf_keys:
            assert k in rec
        assert rec["fresh_distill_used"] > 0
        assert isinstance(rec["sf_val_ce_before"], float)
        assert isinstance(rec["sf_motif_val_ce_before"], float)

    # 2. SF-val improvement approves commit when val_nll_delta > 0 and <= forget_limit,
    #    AND rolls back with forgetting_limit_exceeded when forget_limit < val_nll_delta.
    gate_engine = _CloneableMultiPVMockEngine(score_cp=150.0)
    gate_model_a = _make_tiny_model(seed=2504)
    sf_probe = run_sparring_match(
        model=gate_model_a,
        engine=gate_engine,
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=10,
        seed=42,
        multipv=3,
    )
    sf_val_ex = sf_probe.analyzed_positions[:4]
    assert len(sf_val_ex) > 0

    # Construct Lichess val set with deliberately contrasting targets so training toward SF moves
    # improves SF-val CE while slightly increasing val_nll (val_nll_delta > 0).
    gate_val_prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(ex.fen)) for ex in sf_val_ex],
        dtype=torch.long,
    )
    gate_val_targets = torch.full((len(sf_val_ex),), 10, dtype=torch.long)

    gate_cfg_approve = GenerationConfig(
        generation=1,
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=10,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        min_threshold=-1.0,
        max_threshold=0.95,
        threshold_margin=0.0,
        train_steps=25,
        lr=5e-2,
        kl_weight=0.0,
        batch_size=4,
        forget_limit=5.0,
        require_val_improve=True,
        multipv=3,
        use_fresh_distill=True,
        fresh_distill_k=8,
        fresh_distill_weight=1.5,
        fresh_distill_kl_weight=0.0,
        seed=42,
    )
    rec_approve = run_generation(
        model=gate_model_a,
        engine=_CloneableMultiPVMockEngine(score_cp=150.0),
        output_dir=tmp_path / "gate_approve",
        cfg=gate_cfg_approve,
        val_prompts=gate_val_prompts,
        val_targets=gate_val_targets,
        fresh_pool=[],
        sf_val_examples=sf_val_ex,
    )
    assert rec_approve["val_nll_delta"] > 0.0
    assert rec_approve["sf_val_ce_delta"] is not None
    assert rec_approve["sf_val_ce_delta"] < 0.0
    assert rec_approve["committed"] is True
    assert rec_approve["rollback_reason"] is None

    # Tightening forget_limit below val_nll_delta must still roll back despite SF-val improvement
    gate_model_b = _make_tiny_model(seed=2504)
    gate_cfg_reject = GenerationConfig(
        **{
            **gate_cfg_approve.__dict__,
            "forget_limit": rec_approve["val_nll_delta"] * 0.5,
        }
    )
    rec_reject = run_generation(
        model=gate_model_b,
        engine=_CloneableMultiPVMockEngine(score_cp=150.0),
        output_dir=tmp_path / "gate_reject",
        cfg=gate_cfg_reject,
        val_prompts=gate_val_prompts,
        val_targets=gate_val_targets,
        fresh_pool=[],
        sf_val_examples=sf_val_ex,
    )
    assert rec_reject["sf_val_ce_delta"] is not None
    assert rec_reject["sf_val_ce_delta"] < 0.0
    assert rec_reject["committed"] is False
    assert rec_reject["rollback_reason"] == "forgetting_limit_exceeded"

    # 3. GenerationConfig defaults and build_arg_parser() defaults & overrides for all 8 CLI flags
    default_cfg = GenerationConfig()
    assert default_cfg.diverse_openings is False
    assert default_cfg.use_fresh_distill is False
    assert default_cfg.fresh_distill_k == 512
    assert default_cfg.fresh_distill_weight == pytest.approx(1.5)
    assert default_cfg.fresh_distill_kl_weight == pytest.approx(1.0)
    assert default_cfg.cp_loss_weighting is True
    assert default_cfg.max_fresh_pool == 4096

    parser = build_arg_parser()
    base_args = ["--base-ckpt", "base.pt", "--val-shard", "val.bin", "--stockfish", "sf"]
    defaults = parser.parse_args(base_args)
    assert defaults.diverse_openings is False
    assert defaults.use_fresh_distill is False
    assert defaults.fresh_distill_k == 512
    assert defaults.fresh_distill_weight == pytest.approx(1.5)
    assert defaults.fresh_distill_kl_weight == pytest.approx(1.0)
    assert defaults.cp_loss_weighting is True
    assert defaults.max_fresh_pool == 4096
    assert defaults.sf_val_games == 0

    overrides = parser.parse_args(
        base_args
        + [
            "--diverse-openings",
            "--use-fresh-distill",
            "--fresh-distill-k",
            "256",
            "--fresh-distill-weight",
            "2.25",
            "--fresh-distill-kl-weight",
            "0.5",
            "--no-cp-loss-weighting",
            "--max-fresh-pool",
            "1024",
            "--sf-val-games",
            "4",
        ]
    )
    assert overrides.diverse_openings is True
    assert overrides.use_fresh_distill is True
    assert overrides.fresh_distill_k == 256
    assert overrides.fresh_distill_weight == pytest.approx(2.25)
    assert overrides.fresh_distill_kl_weight == pytest.approx(0.5)
    assert overrides.cp_loss_weighting is False
    assert overrides.max_fresh_pool == 1024
    assert overrides.sf_val_games == 4


def test_v36_evaluate_sf_distill_top3_and_entropy() -> None:
    model = _make_tiny_model(seed=2601)

    empty_metrics = evaluate_sf_distill_set(model, [], loops=2, batch_size=4)
    assert empty_metrics == {
        "sf_val_ce": 0.0,
        "sf_val_top1": 0.0,
        "sf_val_top3": 0.0,
        "sf_val_entropy": 0.0,
        "sf_val_activation_rate": 0.0,
    }

    id_to_move = {v: k for k, v in MOVE_TO_ID.items()}
    boards: list[chess.Board] = []
    for _, ucis in DIVERSE_OPENINGS[:4]:
        b = chess.Board()
        for uci in ucis:
            b.push(chess.Move.from_uci(uci))
        boards.append(b)

    prompts = torch.tensor(
        [encode_fen_prompt(b) for b in boards],
        dtype=torch.long,
    )
    with torch.no_grad():
        logits = model(prompts, n_loops=2)[:, -1, :].float()
        top3_ids = torch.topk(logits, k=3, dim=-1).indices

    # Find a board whose exact 2nd-highest logit is a valid move token so top3 > top1
    second_move_uci: str | None = None
    second_idx = 0
    for i in range(len(boards)):
        cand_id = int(top3_ids[i, 1].item())
        if cand_id in id_to_move:
            second_move_uci = id_to_move[cand_id]
            second_idx = i
            break
    assert second_move_uci is not None

    examples: list[BlunderExample] = []
    for i, b in enumerate(boards):
        legal = sorted(b.legal_moves, key=lambda m: m.uci())
        best_uci = second_move_uci if i == second_idx else legal[-1].uci()
        m2 = legal[-2].uci()
        top_moves = [(best_uci, 120.0), (m2, 80.0)] if i % 2 == 0 else []
        examples.append(
            BlunderExample(
                fen=b.fen(),
                mimi_move_uci=legal[0].uci(),
                best_move_uci=best_uci,
                cp_loss=150.0,
                eval_before_cp=120.0,
                eval_after_cp=-30.0,
                game_idx=0,
                ply=4 + i,
                phase="opening",
                top_moves=top_moves,
            )
        )

    metrics = evaluate_sf_distill_set(model, examples, loops=2, batch_size=2, cp_temp=80.0)

    targets = torch.tensor([MOVE_TO_ID[ex.best_move_uci] for ex in examples], dtype=torch.long)
    log_probs = F.log_softmax(logits, dim=-1)
    probs = F.softmax(logits, dim=-1)
    ref_top1 = 100.0 * float((logits.argmax(dim=-1) == targets).float().mean().item())
    ref_top3 = 100.0 * float((top3_ids == targets.unsqueeze(-1)).any(dim=-1).float().mean().item())
    ref_entropy = float((-(probs * log_probs).sum(dim=-1)).mean().item())

    assert metrics["sf_val_top3"] > metrics["sf_val_top1"]
    assert metrics["sf_val_top1"] == pytest.approx(ref_top1, rel=1e-5)
    assert metrics["sf_val_top3"] == pytest.approx(ref_top3, rel=1e-5)
    assert metrics["sf_val_entropy"] == pytest.approx(ref_entropy, rel=1e-5)


def test_v36_train_best_move_ce_weight_modes() -> None:
    base_model = _make_tiny_model(seed=2602)

    examples: list[BlunderExample] = []
    for i, (_, ucis) in enumerate(DIVERSE_OPENINGS[:4]):
        b = chess.Board()
        for uci in ucis:
            b.push(chess.Move.from_uci(uci))
        legal = sorted(b.legal_moves, key=lambda m: m.uci())
        m1, m2 = legal[-1].uci(), legal[-2].uci()
        examples.append(
            BlunderExample(
                fen=b.fen(),
                mimi_move_uci=legal[0].uci(),
                best_move_uci=m1,
                cp_loss=180.0 if i % 2 == 0 else 40.0,
                eval_before_cp=120.0,
                eval_after_cp=-60.0,
                game_idx=0,
                ply=4 + i,
                phase="opening",
                top_moves=[(m1, 120.0), (m2, 80.0)],
            )
        )

    prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(ex.fen)) for ex in examples],
        dtype=torch.long,
    )
    targets = torch.tensor([MOVE_TO_ID[ex.best_move_uci] for ex in examples], dtype=torch.long)
    with torch.no_grad():
        emb_proto = base_model.board_embedding(prompts).mean(dim=0)

    def _spawn_clone() -> GrowingLoopedDecoder:
        m = _make_tiny_model(seed=2602)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(888)
            m.spawn_expert(
                prototype=emb_proto,
                threshold=-1.0,
                rank=4,
                name="best_ce_exp",
                generation=1,
                n_samples=len(examples),
            )
        m.freeze_all()
        for p in m.experts[-1].parameters():
            p.requires_grad = True
        return m

    def _hard_ce(m: GrowingLoopedDecoder) -> float:
        with torch.no_grad():
            logits = m(prompts, n_loops=2)[:, -1, :].float()
            return float(F.cross_entropy(logits, targets).item())

    # (a) Pure hard best-move mode with cp_loss_weighting=True and False
    for cp_w in (True, False):
        m = _spawn_clone()
        ce_before = _hard_ce(m)
        stats = train_new_experts(
            model=m,
            blunders=examples[:1],
            cluster_indices=[[0]],
            steps=15,
            lr=2e-2,
            kl_weight=0.0,
            loops=2,
            batch_size=4,
            seed=99,
            blunder_weight=0.0,
            distill_examples=examples,
            distill_weight=0.0,
            distill_kl_weight=0.0,
            cp_loss_weighting=cp_w,
            best_move_ce_weight=1.0,
        )
        assert stats["steps"] == 15
        assert _hard_ce(m) < ce_before

    # (b) Blended mode: distill_weight=1.0 + best_move_ce_weight=1.0 + cp_loss_weighting=True
    m_blend = _spawn_clone()
    ce_before_blend = _hard_ce(m_blend)
    stats_blend = train_new_experts(
        model=m_blend,
        blunders=examples[:1],
        cluster_indices=[[0]],
        steps=15,
        lr=2e-2,
        kl_weight=0.0,
        loops=2,
        batch_size=4,
        seed=99,
        blunder_weight=0.0,
        distill_examples=examples,
        distill_weight=1.0,
        distill_kl_weight=0.0,
        cp_loss_weighting=True,
        best_move_ce_weight=1.0,
    )
    assert stats_blend["steps"] == 15
    assert _hard_ce(m_blend) < ce_before_blend


def test_v36_anti_entropy_gate_telemetry_and_cli(tmp_path: Path) -> None:
    new_keys = (
        "sf_val_top3_before",
        "sf_val_top3_after",
        "sf_val_entropy_before",
        "sf_val_entropy_after",
        "sf_val_entropy_delta",
    )

    val_boards: list[chess.Board] = []
    for _, ucis in DIVERSE_OPENINGS[:4]:
        b = chess.Board()
        for uci in ucis:
            b.push(chess.Move.from_uci(uci))
        val_boards.append(b)
    val_prompts = torch.tensor([encode_fen_prompt(b) for b in val_boards], dtype=torch.long)
    val_targets = torch.tensor(
        [MOVE_TO_ID[sorted(b.legal_moves, key=lambda m: m.uci())[0].uci()] for b in val_boards],
        dtype=torch.long,
    )

    # (a) Early-return run_generation (blunder_cp=1e6, sf_val_examples=None) records None for all 5 keys
    early_dir = tmp_path / "early_return"
    early_cfg = GenerationConfig(
        generation=1,
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=1e6,
        max_plies=8,
        seed=42,
    )
    rec_early = run_generation(
        model=_make_tiny_model(seed=2603),
        engine=MockEngine(score_cp=150.0),
        output_dir=early_dir,
        cfg=early_cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        sf_val_examples=None,
    )
    early_ledger = json.loads((early_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()[0])
    for k in new_keys:
        assert rec_early[k] is None
        assert early_ledger[k] is None

    # Build held-out sf_val_examples on sparring positions initialized to pre-training model's exact top-1 move
    probe_model = _make_tiny_model(seed=2604)
    sf_probe = run_sparring_match(
        model=probe_model,
        engine=_CloneableMultiPVMockEngine(score_cp=150.0),
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=10,
        seed=42,
        multipv=3,
    )
    probe_positions = sf_probe.analyzed_positions[:4]
    assert len(probe_positions) > 0

    probe_prompts = torch.tensor(
        [encode_fen_prompt(chess.Board(ex.fen)) for ex in probe_positions],
        dtype=torch.long,
    )
    id_to_move = {v: k for k, v in MOVE_TO_ID.items()}
    with torch.no_grad():
        probe_logits = probe_model(probe_prompts, n_loops=2)[:, -1, :].float()
        probe_top3 = torch.topk(probe_logits, k=3, dim=-1).indices

    sf_val_ex: list[BlunderExample] = []
    for i, ex in enumerate(probe_positions):
        b = chess.Board(ex.fen)
        legal = sorted(b.legal_moves, key=lambda m: m.uci())
        best_uci = legal[0].uci()
        for tid in probe_top3[i].tolist():
            if int(tid) in id_to_move:
                best_uci = id_to_move[int(tid)]
                break
        sf_val_ex.append(
            BlunderExample(
                fen=ex.fen,
                mimi_move_uci=ex.mimi_move_uci,
                best_move_uci=best_uci,
                cp_loss=ex.cp_loss,
                eval_before_cp=ex.eval_before_cp,
                eval_after_cp=ex.eval_after_cp,
                game_idx=ex.game_idx,
                ply=ex.ply,
                phase=ex.phase,
                top_moves=[(best_uci, 100.0), (legal[-1].uci(), 50.0)],
            )
        )

    base_gate_cfg = GenerationConfig(
        generation=1,
        n_games=1,
        opp_elo=1320,
        loops=2,
        temp=0.0,
        blunder_cp=150.0,
        max_plies=10,
        max_clusters=1,
        min_cluster_size=1,
        rank=4,
        min_threshold=-1.0,
        max_threshold=0.95,
        threshold_margin=0.0,
        train_steps=25,
        lr=5e-2,
        kl_weight=0.0,
        batch_size=4,
        forget_limit=10.0,
        require_val_improve=False,
        multipv=3,
        use_fresh_distill=True,
        fresh_distill_k=8,
        fresh_distill_weight=1.5,
        fresh_distill_kl_weight=0.0,
        seed=42,
    )

    # (b) Normal run_generation with sf_val_examples records finite floats and exact entropy delta
    model_normal = _make_tiny_model(seed=2604)
    rec_normal = run_generation(
        model=model_normal,
        engine=_CloneableMultiPVMockEngine(score_cp=150.0),
        output_dir=tmp_path / "normal_run",
        cfg=base_gate_cfg,
        val_prompts=val_prompts,
        val_targets=val_targets,
        fresh_pool=[],
        sf_val_examples=sf_val_ex,
    )
    for k in new_keys:
        assert isinstance(rec_normal[k], float)
        assert np.isfinite(rec_normal[k])
    assert rec_normal["sf_val_entropy_delta"] == pytest.approx(
        rec_normal["sf_val_entropy_after"] - rec_normal["sf_val_entropy_before"],
        abs=1e-6,
    )

    # (c) Commit Gate rollback: entropy_flattening_detected when max_sf_entropy_delta < delta
    model_entropy_gate = _make_tiny_model(seed=2604)
    cfg_entropy_gate = GenerationConfig(
        **{
            **base_gate_cfg.__dict__,
            "max_sf_entropy_delta": rec_normal["sf_val_entropy_delta"] - 1e-3,
            "require_sf_top1_non_regress": False,
        }
    )
    rec_entropy = run_generation(
        model=model_entropy_gate,
        engine=_CloneableMultiPVMockEngine(score_cp=150.0),
        output_dir=tmp_path / "entropy_gate",
        cfg=cfg_entropy_gate,
        val_prompts=val_prompts,
        val_targets=val_targets,
        fresh_pool=[],
        sf_val_examples=sf_val_ex,
    )
    assert rec_entropy["committed"] is False
    assert rec_entropy["rollback_reason"] == "entropy_flattening_detected"
    assert len(model_entropy_gate.experts) == 0

    # (d) Commit Gate rollback: sf_top1_regressed when require_sf_top1_non_regress=True
    model_top1_gate = _make_tiny_model(seed=2604)
    cfg_top1_gate = GenerationConfig(
        **{
            **base_gate_cfg.__dict__,
            "max_sf_entropy_delta": None,
            "require_sf_top1_non_regress": True,
        }
    )
    rec_top1 = run_generation(
        model=model_top1_gate,
        engine=_CloneableMultiPVMockEngine(score_cp=150.0),
        output_dir=tmp_path / "top1_gate",
        cfg=cfg_top1_gate,
        val_prompts=val_prompts,
        val_targets=val_targets,
        fresh_pool=[],
        sf_val_examples=sf_val_ex,
    )
    assert rec_top1["committed"] is False
    assert rec_top1["rollback_reason"] == "sf_top1_regressed"
    assert len(model_top1_gate.experts) == 0

    # (e) GenerationConfig defaults and build_arg_parser() defaults & overrides
    default_cfg = GenerationConfig()
    assert default_cfg.best_move_ce_weight == pytest.approx(0.0)
    assert default_cfg.require_sf_top1_non_regress is False
    assert default_cfg.max_sf_entropy_delta is None

    parser = build_arg_parser()
    base_args = ["--base-ckpt", "base.pt", "--val-shard", "val.bin", "--stockfish", "sf"]
    defaults = parser.parse_args(base_args)
    assert defaults.best_move_ce_weight == pytest.approx(0.0)
    assert defaults.require_sf_top1_non_regress is False
    assert defaults.max_sf_entropy_delta is None

    overrides = parser.parse_args(
        base_args
        + [
            "--best-move-ce-weight",
            "0.75",
            "--require-sf-top1-non-regress",
            "--max-sf-entropy-delta",
            "0.15",
        ]
    )
    assert overrides.best_move_ce_weight == pytest.approx(0.75)
    assert overrides.require_sf_top1_non_regress is True
    assert overrides.max_sf_entropy_delta == pytest.approx(0.15)
