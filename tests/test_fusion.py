"""Late-fusion invariants."""
from __future__ import annotations

import itertools

import pytest
from multimodal import DEFAULT_WEIGHTS, ModalitySignal, fuse_signals


def sig(name, score, conf=0.8):
    return ModalitySignal(name=name, score=score, confidence=conf, label=name)


def test_no_active_signals_is_uncertain() -> None:
    v = fuse_signals([sig("text", 0.9, conf=0.0), sig("metadata", 0.1, conf=0.0)])
    assert v.label == "UNCERTAIN" and v.confidence == 0.0 and v.weights == {}


def test_empty_input_is_uncertain() -> None:
    assert fuse_signals([]).label == "UNCERTAIN"


def test_zero_confidence_signals_are_dropped_and_weights_renormalised() -> None:
    v = fuse_signals([sig("text", 0.9), sig("metadata", 0.8), sig("image_text_match", 0.0, conf=0.0)])
    assert "image_text_match" not in v.weights
    assert sum(v.weights.values()) == pytest.approx(1.0, abs=0.01)


def test_agreeing_modalities_give_a_verdict() -> None:
    assert fuse_signals([sig("text", 0.95), sig("metadata", 0.85)]).label == "REAL"
    assert fuse_signals([sig("text", 0.05), sig("metadata", 0.15)]).label == "FAKE"


def test_middle_scores_are_uncertain() -> None:
    assert fuse_signals([sig("text", 0.5), sig("metadata", 0.5)]).label == "UNCERTAIN"


def test_strong_disagreement_forces_uncertain_even_if_weighted_average_is_confident() -> None:
    v = fuse_signals([sig("text", 0.99, conf=0.95), sig("metadata", 0.05, conf=0.6)])
    assert v.label == "UNCERTAIN"


def test_disagreement_halves_confidence() -> None:
    agree = fuse_signals([sig("text", 0.6), sig("metadata", 0.62)])
    clash = fuse_signals([sig("text", 0.95), sig("metadata", 0.30)])
    assert clash.confidence < agree.confidence


def test_fused_score_is_a_probability_and_order_independent() -> None:
    signals = [sig("text", 0.9), sig("metadata", 0.7), sig("image_forensics", 0.6, 0.4)]
    results = {round(fuse_signals(list(p)).score, 9) for p in itertools.permutations(signals)}
    assert len(results) == 1
    assert 0.0 <= results.pop() <= 1.0


@pytest.mark.parametrize("name", ["text", "metadata", "image_text_match"])
def test_raising_one_modality_never_lowers_the_fused_score(name) -> None:
    base = [sig("text", 0.5), sig("metadata", 0.5), sig("image_text_match", 0.5)]
    lo = fuse_signals(base).score
    raised = [sig(n, 0.7 if n == name else 0.5) for n in ("text", "metadata", "image_text_match")]
    assert fuse_signals(raised).score >= lo


def test_text_outweighs_the_other_modalities_by_default() -> None:
    assert DEFAULT_WEIGHTS["text"] > max(v for k, v in DEFAULT_WEIGHTS.items() if k != "text")


def test_custom_weights_are_honoured() -> None:
    s = [sig("text", 0.9), sig("metadata", 0.4)]
    text_heavy = fuse_signals(s, weights={"text": 1.0, "metadata": 0.0}).score
    meta_heavy = fuse_signals(s, weights={"text": 0.0, "metadata": 1.0}).score
    assert text_heavy > meta_heavy


def test_unknown_modality_names_carry_no_weight() -> None:
    v = fuse_signals([sig("text", 0.9), sig("mystery", 0.0, conf=1.0)])
    assert "mystery" in v.weights and v.weights["mystery"] == 0.0


def test_to_dict_round_trips() -> None:
    d = fuse_signals([sig("text", 0.9), sig("metadata", 0.8)]).to_dict()
    assert {"label", "score", "confidence", "weights", "signals"} <= d.keys()
    assert d["signals"][0]["name"] == "text"
