from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import expert_bank
from expert_bank import GrowingLoopedDecoder, load_v3_checkpoint, save_v3_checkpoint
import model_infer
from model_infer import Config, Decoder


def _tiny_config() -> Config:
    return Config(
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


def _make_base_decoder(seed: int = 1234) -> Decoder:
    torch.manual_seed(seed)
    cfg = _tiny_config()
    model = Decoder(cfg)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name or name.endswith(".n1.weight") or name.endswith(".n2.weight"):
                param.fill_(1.0)
            else:
                param.normal_(mean=0.0, std=0.02)
    model.eval()
    return model


def _sample_tokens(seed: int = 42, batch: int = 1, seq_len: int = 12) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2048, (batch, seq_len), generator=gen, dtype=torch.long)


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def _perturb_expert_lora_b(expert: expert_bank.SkillExpert, value: float = 0.25) -> None:
    with torch.no_grad():
        for adapter in expert.adapters.values():
            adapter.gate_up.lora_B.fill_(value)
            adapter.down.lora_B.fill_(value)


def test_zero_init_exact_equivalence_at_expert_birth() -> None:
    base = _make_base_decoder(seed=101)
    tokens = _sample_tokens(seed=202)

    with torch.no_grad():
        base_logits = base(tokens)

    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()
    proto = model.board_embedding(tokens)[0]
    model.spawn_expert(prototype=proto, threshold=0.5, rank=4, name="birth_expert")

    with torch.no_grad():
        v3_logits, routing_info = model.forward_with_routing(tokens)

    assert len(routing_info) == 1
    assert len(routing_info[0]) == 1
    assert routing_info[0][0]["expert_id"] == 0
    assert math.isclose(routing_info[0][0]["gate"], 1.0, abs_tol=1e-5)
    assert _max_abs_diff(v3_logits, base_logits) == 0.0


def test_monotonic_parameter_growth_and_freezing_invariants() -> None:
    base = _make_base_decoder(seed=103)
    tokens = _sample_tokens(seed=204)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)

    initial_base_params = model.base_params()
    assert model.expert_params() == 0
    assert model.total_params() == initial_base_params

    proto = model.board_embedding(tokens)[0]
    prev_total = model.total_params()
    prev_expert = model.expert_params()

    for idx in range(3):
        model.spawn_expert(
            prototype=proto,
            threshold=0.5,
            rank=4,
            name=f"exp_{idx}",
            generation=idx + 1,
        )
        assert model.base_params() == initial_base_params
        assert model.expert_params() > prev_expert
        assert model.total_params() > prev_total
        prev_total = model.total_params()
        prev_expert = model.expert_params()

        assert all(not p.requires_grad for p in model.base.parameters())
        for prior_idx in range(idx):
            assert all(not p.requires_grad for p in model.experts[prior_idx].parameters())
        assert all(p.requires_grad for p in model.experts[idx].parameters())

    base_before = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
    prior_before = [
        {k: v.detach().clone() for k, v in model.experts[i].state_dict().items()}
        for i in range(2)
    ]
    newest_before = {k: v.detach().clone() for k, v in model.experts[2].state_dict().items()}

    optimizer = torch.optim.SGD(model.trainable_parameters(), lr=0.1)
    optimizer.zero_grad()
    logits, routing_info = model.forward_with_routing(tokens, top_k=3)
    assert any(entry["expert_id"] == 2 for entry in routing_info[0])

    target = torch.zeros(tokens.shape[0], tokens.shape[1], dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
    loss.backward()
    optimizer.step()

    for k, v in model.base.state_dict().items():
        assert torch.equal(v, base_before[k]), f"base weight changed: {k}"
    for i in range(2):
        for k, v in model.experts[i].state_dict().items():
            assert torch.equal(v, prior_before[i][k]), f"prior expert {i} weight changed: {k}"

    newest_changed = any(
        not torch.equal(v, newest_before[k])
        for k, v in model.experts[2].state_dict().items()
    )
    assert newest_changed, "newest expert weights did not update after gradient step"


def test_prototype_routing_threshold_isolation() -> None:
    base = _make_base_decoder(seed=105)
    tokens_match = _sample_tokens(seed=206)
    tokens_other = _sample_tokens(seed=999)

    with torch.no_grad():
        base_logits_match = base(tokens_match)
        base_logits_other = base(tokens_other)

    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()
    emb_match = model.board_embedding(tokens_match)[0]
    emb_other = model.board_embedding(tokens_other)[0]
    sim_other = float(torch.dot(emb_match, emb_other).item())
    assert sim_other < 0.95

    expert = model.spawn_expert(
        prototype=emb_match,
        threshold=0.95,
        rank=4,
        name="tactical_fork",
    )
    _perturb_expert_lora_b(expert, value=0.25)

    with torch.no_grad():
        v3_match, routing_match = model.forward_with_routing(tokens_match)
        v3_other, routing_other = model.forward_with_routing(tokens_other)

    assert len(routing_match[0]) == 1
    assert routing_match[0][0]["expert_id"] == 0
    assert routing_match[0][0]["gate"] > 0.99
    assert _max_abs_diff(v3_match, base_logits_match) > 0.0

    assert routing_other[0] == []
    assert _max_abs_diff(v3_other, base_logits_other) == 0.0


def test_top_k_sparse_routing_cap() -> None:
    base = _make_base_decoder(seed=107)
    tokens = _sample_tokens(seed=208)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    proto = model.board_embedding(tokens)[0]
    for idx in range(4):
        model.spawn_expert(
            prototype=proto,
            threshold=0.5,
            rank=4,
            name=f"sparse_{idx}",
            generation=idx + 1,
        )

    single_expert_params = model.experts[0].param_count()
    assert model.total_params() == model.base_params() + 4 * single_expert_params
    assert model.active_params_upper_bound() == model.base_params() + 2 * single_expert_params

    with torch.no_grad():
        _, routing_info = model.forward_with_routing(tokens)

    assert len(routing_info) == 1
    assert len(routing_info[0]) == 2


def test_backward_compatible_v2_checkpoint_load(tmp_path: Path) -> None:
    base = _make_base_decoder(seed=109)
    tokens = _sample_tokens(seed=210)
    with torch.no_grad():
        expected_logits = base(tokens)

    ckpt_path = tmp_path / "v2_model.pt"
    torch.save(
        {
            "mode": "uci",
            "step": 42,
            "config": base.cfg.dict(),
            "state_dict": {k: v.detach().cpu() for k, v in base.state_dict().items()},
        },
        ckpt_path,
    )

    loaded, meta = model_infer.load_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded, Decoder)
    assert not isinstance(loaded, GrowingLoopedDecoder)
    assert "v3" not in meta
    assert meta["mode"] == "uci"
    assert meta["step"] == 42

    with torch.no_grad():
        loaded_logits = loaded(tokens)
    assert _max_abs_diff(loaded_logits, expected_logits) == 0.0


def test_v3_checkpoint_save_load_round_trip(tmp_path: Path) -> None:
    base = _make_base_decoder(seed=111)
    tokens = _sample_tokens(seed=212)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    proto = model.board_embedding(tokens)[0]
    exp0 = model.spawn_expert(
        prototype=proto,
        threshold=0.6,
        rank=4,
        name="endgame_king",
        generation=1,
        n_samples=16,
        notes="synthetic test expert 0",
    )
    _perturb_expert_lora_b(exp0, value=0.2)

    exp1 = model.spawn_expert(
        prototype=-proto,
        threshold=0.8,
        rank=4,
        name="opening_trap",
        generation=2,
        n_samples=8,
        notes="synthetic test expert 1",
    )
    _perturb_expert_lora_b(exp1, value=-0.15)

    with torch.no_grad():
        expected_logits, expected_routing = model.forward_with_routing(tokens)
    expected_summary = model.brain_summary()

    ckpt_path = tmp_path / "v3_model.pt"
    save_v3_checkpoint(
        model,
        ckpt_path,
        meta={"mode": "uci", "step": 100, "generation": 2},
    )

    loaded_infer, meta_infer = model_infer.load_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded_infer, GrowingLoopedDecoder)
    assert meta_infer["v3"] is True
    assert meta_infer["generation"] == 2
    assert loaded_infer.brain_summary() == expected_summary

    with torch.no_grad():
        logits_infer, routing_infer = loaded_infer.forward_with_routing(tokens)
    assert _max_abs_diff(logits_infer, expected_logits) == 0.0
    assert routing_infer == expected_routing
    for orig_exp, loaded_exp in zip(model.experts, loaded_infer.experts):
        assert torch.equal(loaded_exp.prototype, orig_exp.prototype)
        assert loaded_exp.spec.threshold == orig_exp.spec.threshold

    loaded_bank, meta_bank = load_v3_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded_bank, GrowingLoopedDecoder)
    assert meta_bank["architecture"] == "v3_growing_experts"
    assert meta_bank["expert_count"] == 2
    assert loaded_bank.brain_summary() == expected_summary

    with torch.no_grad():
        logits_bank, routing_bank = loaded_bank.forward_with_routing(tokens)
    assert _max_abs_diff(logits_bank, expected_logits) == 0.0
    assert routing_bank == expected_routing
    for orig_exp, loaded_exp in zip(model.experts, loaded_bank.experts):
        assert torch.equal(loaded_exp.prototype, orig_exp.prototype)
        assert loaded_exp.spec.threshold == orig_exp.spec.threshold


def test_v3_experts_alias_and_malformed_payload_validation(tmp_path: Path) -> None:
    base = _make_base_decoder(seed=113)
    tokens = _sample_tokens(seed=214)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    proto = model.board_embedding(tokens)[0]
    exp = model.spawn_expert(
        prototype=proto,
        threshold=0.6,
        rank=4,
        name="alias_expert",
        generation=1,
    )
    _perturb_expert_lora_b(exp, value=0.2)

    with torch.no_grad():
        expected_logits, expected_routing = model.forward_with_routing(tokens)

    ckpt = model.to_checkpoint_dict(meta={"mode": "uci", "step": 7})
    alias_ckpt = dict(ckpt)
    alias_ckpt["v3_experts"] = alias_ckpt.pop("v3")

    loaded_alias = GrowingLoopedDecoder.from_checkpoint_dict(alias_ckpt, device="cpu")
    loaded_alias.eval()
    assert len(loaded_alias.experts) == 1
    with torch.no_grad():
        alias_logits, alias_routing = loaded_alias.forward_with_routing(tokens)
    assert _max_abs_diff(alias_logits, expected_logits) == 0.0
    assert alias_routing == expected_routing

    alias_path = tmp_path / "v3_alias.pt"
    torch.save(alias_ckpt, alias_path)
    loaded_file, meta = load_v3_checkpoint(alias_path, device="cpu")
    assert meta["architecture"] == "v3_growing_experts"
    assert meta["expert_count"] == 1
    assert len(loaded_file.experts) == 1

    base_only = {
        "config": base.cfg.dict(),
        "state_dict": {k: v.detach().cpu() for k, v in base.state_dict().items()},
    }
    for key in ("v3", "v3_experts"):
        for bad_payload in (None, "corrupt", {}, {"experts": "not-a-list"}):
            bad_ckpt = dict(base_only)
            bad_ckpt[key] = bad_payload
            with pytest.raises(ValueError, match="Malformed v3 checkpoint payload"):
                GrowingLoopedDecoder.from_checkpoint_dict(bad_ckpt, device="cpu")


def test_mean_centered_routing_geometry_and_expert_isolation() -> None:
    base = _make_base_decoder(seed=115)
    tokens_a = _sample_tokens(seed=216)
    tokens_b = _sample_tokens(seed=917)

    with torch.no_grad():
        base_logits_a = base(tokens_a)
        base_logits_b = base(tokens_b)

    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    assert torch.equal(model.routing_mean, torch.zeros(model.cfg.hidden, dtype=torch.float32))
    assert model.has_routing_mean() is False
    assert model.brain_summary()["mean_centered_routing"] is False

    raw_a = model.raw_prelude_embedding(tokens_a)[0]
    raw_b = model.raw_prelude_embedding(tokens_b)[0]
    expected_emb_a = F.normalize(raw_a.unsqueeze(0), dim=-1, eps=1e-8)
    assert _max_abs_diff(model.board_embedding(tokens_a), expected_emb_a) == 0.0

    with pytest.raises(ValueError, match="Expected routing_mean"):
        model.set_routing_mean(torch.zeros(7))

    model.set_routing_mean(0.5 * (raw_a + raw_b))
    assert model.has_routing_mean() is True
    assert model.brain_summary()["mean_centered_routing"] is True

    emb_a = model.board_embedding(tokens_a)[0]
    emb_b = model.board_embedding(tokens_b)[0]
    centered_cos = float((emb_a * emb_b).sum().item())
    assert centered_cos < -0.99

    expert = model.spawn_expert(
        prototype=emb_a,
        threshold=0.5,
        rank=4,
        name="centered_expert",
    )
    _perturb_expert_lora_b(expert, value=0.25)

    with torch.no_grad():
        logits_a, routing_a = model.forward_with_routing(tokens_a)
        logits_b, routing_b = model.forward_with_routing(tokens_b)

    assert len(routing_a) == 1
    assert len(routing_a[0]) == 1
    assert routing_a[0][0]["expert_id"] == 0
    assert routing_a[0][0]["gate"] > 0.99
    assert _max_abs_diff(logits_a, base_logits_a) > 0.0

    assert routing_b == [[]]
    assert _max_abs_diff(logits_b, base_logits_b) == 0.0


def test_routing_mean_checkpoint_round_trip_and_missing_key_compat(tmp_path: Path) -> None:
    base = _make_base_decoder(seed=119)
    tokens_a = _sample_tokens(seed=220)
    tokens_b = _sample_tokens(seed=821)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    raw_a = model.raw_prelude_embedding(tokens_a)[0]
    raw_b = model.raw_prelude_embedding(tokens_b)[0]
    model.set_routing_mean(0.5 * (raw_a + raw_b))

    emb_a = model.board_embedding(tokens_a)[0]
    exp = model.spawn_expert(
        prototype=emb_a,
        threshold=0.5,
        rank=4,
        name="mean_rt_expert",
        generation=1,
    )
    _perturb_expert_lora_b(exp, value=0.2)

    with torch.no_grad():
        expected_logits, expected_routing = model.forward_with_routing(tokens_a)

    ckpt_path = tmp_path / "v3_routing_mean.pt"
    save_v3_checkpoint(model, ckpt_path, meta={"mode": "uci", "step": 55})

    loaded_infer, _ = model_infer.load_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded_infer, GrowingLoopedDecoder)
    assert torch.equal(loaded_infer.routing_mean, model.routing_mean)
    assert loaded_infer.brain_summary()["mean_centered_routing"] is True
    with torch.no_grad():
        logits_infer, routing_infer = loaded_infer.forward_with_routing(tokens_a)
    assert _max_abs_diff(logits_infer, expected_logits) == 0.0
    assert routing_infer == expected_routing

    loaded_bank, _ = load_v3_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded_bank, GrowingLoopedDecoder)
    assert torch.equal(loaded_bank.routing_mean, model.routing_mean)
    assert loaded_bank.brain_summary()["mean_centered_routing"] is True
    with torch.no_grad():
        logits_bank, routing_bank = loaded_bank.forward_with_routing(tokens_a)
    assert _max_abs_diff(logits_bank, expected_logits) == 0.0
    assert routing_bank == expected_routing

    # Older v3 checkpoint without "routing_mean" defaults cleanly to zeros.
    legacy_ckpt = model.to_checkpoint_dict(meta={"mode": "uci", "step": 55})
    del legacy_ckpt["v3"]["routing_mean"]
    loaded_legacy = GrowingLoopedDecoder.from_checkpoint_dict(legacy_ckpt, device="cpu")
    assert torch.equal(
        loaded_legacy.routing_mean,
        torch.zeros(model.cfg.hidden, dtype=torch.float32),
    )
    assert loaded_legacy.brain_summary()["mean_centered_routing"] is False


def test_hardened_v3_validation_and_v3_experts_fallback() -> None:
    base = _make_base_decoder(seed=123)
    tokens = _sample_tokens(seed=224)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    proto = model.board_embedding(tokens)[0]
    exp = model.spawn_expert(
        prototype=proto,
        threshold=0.5,
        rank=4,
        name="fallback_expert",
        generation=1,
    )
    _perturb_expert_lora_b(exp, value=0.2)

    with torch.no_grad():
        expected_logits, expected_routing = model.forward_with_routing(tokens)

    valid_ckpt = model.to_checkpoint_dict(meta={"mode": "uci", "step": 9})
    valid_entry = valid_ckpt["v3"]["experts"][0]

    malformed_entries = [
        "not-a-dict",
        {k: v for k, v in valid_entry.items() if k != "spec"},
        {k: v for k, v in valid_entry.items() if k != "prototype"},
        {k: v for k, v in valid_entry.items() if k != "adapters"},
        {
            **valid_entry,
            "spec": {"expert_id": 0},  # missing required ExpertSpec fields
        },
    ]
    for bad_entry in malformed_entries:
        bad_ckpt = {
            **valid_ckpt,
            "v3": {
                **valid_ckpt["v3"],
                "experts": [bad_entry],
            },
        }
        with pytest.raises(ValueError, match="Malformed v3 checkpoint payload"):
            GrowingLoopedDecoder.from_checkpoint_dict(bad_ckpt, device="cpu")

    for bad_rm in ("not-a-tensor", torch.zeros(7)):
        bad_ckpt = {
            **valid_ckpt,
            "v3": {
                **valid_ckpt["v3"],
                "routing_mean": bad_rm,
            },
        }
        with pytest.raises(ValueError, match="Malformed v3 checkpoint payload"):
            GrowingLoopedDecoder.from_checkpoint_dict(bad_ckpt, device="cpu")

    fallback_ckpt = {
        **valid_ckpt,
        "v3": None,
        "v3_experts": valid_ckpt["v3"],
    }
    loaded = GrowingLoopedDecoder.from_checkpoint_dict(fallback_ckpt, device="cpu")
    loaded.eval()
    assert len(loaded.experts) == 1
    assert loaded.experts[0].spec.name == "fallback_expert"
    with torch.no_grad():
        fb_logits, fb_routing = loaded.forward_with_routing(tokens)
    assert _max_abs_diff(fb_logits, expected_logits) == 0.0
    assert fb_routing == expected_routing


def test_gate_sum_normalization_prevents_over_amplification() -> None:
    base = _make_base_decoder(seed=125)
    tokens = _sample_tokens(seed=226)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    proto = model.board_embedding(tokens)[0]
    exp0 = model.spawn_expert(
        prototype=proto,
        threshold=0.5,
        rank=4,
        name="single_norm",
        generation=1,
    )
    _perturb_expert_lora_b(exp0, value=0.25)

    # 1 expert firing (raw gate = 1.0): unnormalized and sum <= 1.0.
    with torch.no_grad():
        _, single_gates, single_route = model.route(proto.unsqueeze(0))
        single_logits, single_fwd_routing = model.forward_with_routing(tokens)

    assert single_gates.shape == (1, 1)
    assert math.isclose(float(single_gates[0, 0].item()), 1.0, abs_tol=1e-5)
    assert float(single_gates.sum().item()) <= 1.0 + 1e-6
    assert len(single_route[0]) == 1
    assert math.isclose(single_route[0][0]["gate"], 1.0, abs_tol=1e-5)
    assert len(single_fwd_routing[0]) == 1
    assert math.isclose(single_fwd_routing[0][0]["gate"], 1.0, abs_tol=1e-5)

    # 2 experts firing with raw gate sum <= 1.0: gates remain unnormalized.
    low_sum_model = GrowingLoopedDecoder(_make_base_decoder(seed=126), top_k=2, freeze_base=True)
    low_sum_model.eval()
    hidden = low_sum_model.cfg.hidden
    e0 = torch.zeros(hidden, dtype=torch.float32)
    e1 = torch.zeros(hidden, dtype=torch.float32)
    e2 = torch.zeros(hidden, dtype=torch.float32)
    e0[0] = 1.0
    e1[1] = 1.0
    e2[2] = 1.0
    orth = math.sqrt(1.0 - 0.7 * 0.7)
    p0 = 0.7 * e0 + orth * e1
    p1 = 0.7 * e0 + orth * e2
    low_sum_model.spawn_expert(prototype=p0, threshold=0.5, rank=4, name="low_a", generation=1)
    low_sum_model.spawn_expert(prototype=p1, threshold=0.5, rank=4, name="low_b", generation=2)

    with torch.no_grad():
        _, low_gates, low_route = low_sum_model.route(e0.unsqueeze(0))

    assert low_gates.shape == (1, 2)
    assert math.isclose(float(low_gates[0, 0].item()), 0.4, abs_tol=1e-5)
    assert math.isclose(float(low_gates[0, 1].item()), 0.4, abs_tol=1e-5)
    assert math.isclose(float(low_gates.sum().item()), 0.8, abs_tol=1e-5)
    assert len(low_route[0]) == 2
    assert all(math.isclose(entry["gate"], 0.4, abs_tol=1e-5) for entry in low_route[0])
    assert sum(entry["gate"] for entry in low_route[0]) <= 1.0 + 1e-6

    # 2 experts co-firing with raw gate sum > 1.0 (raw [1.0, 1.0] -> normalized [0.5, 0.5]).
    exp1 = model.spawn_expert(
        prototype=proto,
        threshold=0.5,
        rank=4,
        name="cofire_norm",
        generation=2,
    )
    exp1.load_state_dict(exp0.state_dict())

    with torch.no_grad():
        _, dual_gates, dual_route = model.route(proto.unsqueeze(0))
        dual_logits, dual_fwd_routing = model.forward_with_routing(tokens)

    assert dual_gates.shape == (1, 2)
    assert math.isclose(float(dual_gates[0, 0].item()), 0.5, abs_tol=1e-5)
    assert math.isclose(float(dual_gates[0, 1].item()), 0.5, abs_tol=1e-5)
    assert math.isclose(float(dual_gates.sum().item()), 1.0, abs_tol=1e-5)
    assert len(dual_route[0]) == 2
    assert sum(entry["gate"] for entry in dual_route[0]) <= 1.0 + 1e-6
    assert len(dual_fwd_routing[0]) == 2
    assert all(math.isclose(entry["gate"], 0.5, abs_tol=1e-5) for entry in dual_fwd_routing[0])
    assert sum(entry["gate"] for entry in dual_fwd_routing[0]) <= 1.0 + 1e-6
    assert _max_abs_diff(dual_logits, single_logits) < 1e-5


def test_max_prototype_similarity() -> None:
    base = _make_base_decoder(seed=127)
    model = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)
    model.eval()

    hidden = model.cfg.hidden
    e0 = torch.zeros(hidden, dtype=torch.float32)
    e1 = torch.zeros(hidden, dtype=torch.float32)
    e0[0] = 1.0
    e1[1] = 1.0

    assert model.max_prototype_similarity(e0) == -1.0

    model.spawn_expert(prototype=e0, threshold=0.5, rank=4, name="proto_e0", generation=1)
    assert math.isclose(model.max_prototype_similarity(3.5 * e0), 1.0, abs_tol=1e-5)
    assert math.isclose(model.max_prototype_similarity(e1), 0.0, abs_tol=1e-5)
    assert math.isclose(model.max_prototype_similarity(-e0), -1.0, abs_tol=1e-5)
    with pytest.raises(ValueError, match="Expected prototype of shape"):
        model.max_prototype_similarity(torch.zeros(7))

    model.spawn_expert(prototype=e1, threshold=0.5, rank=4, name="proto_e1", generation=2)
    assert math.isclose(model.max_prototype_similarity(e1), 1.0, abs_tol=1e-5)
    assert math.isclose(model.max_prototype_similarity(-e0), 0.0, abs_tol=1e-5)

