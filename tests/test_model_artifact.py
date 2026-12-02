"""The committed model must load on the pinned scikit-learn and honour the contract app.py relies on."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pipe():
    return joblib.load(ROOT / "models" / "fake_news_model.joblib")


def test_pickle_was_trained_with_the_pinned_sklearn_version(pipe) -> None:
    import sklearn

    pinned = next(
        line.split("==")[1].split("#")[0].strip()
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line.lower().startswith("scikit-learn==")
    )
    trained = pipe.__getstate__()["_sklearn_version"]
    assert trained == pinned == sklearn.__version__


def test_class_order_matches_the_app_which_reads_proba_index_1_as_real(pipe) -> None:
    assert list(pipe.classes_) == [0, 1]  # 0 = FAKE, 1 = REAL (train.py report order)


def test_predict_proba_contract(pipe) -> None:
    texts = ["The Senate approved the budget on Tuesday.", "SHOCKING secret they don't want you to see!!"]
    proba = pipe.predict_proba(texts)
    assert proba.shape == (2, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert ((0 <= proba) & (proba <= 1)).all()


def test_tfidf_vocabulary_respects_the_configured_cap(pipe) -> None:
    assert len(pipe.named_steps["tfidf"].vocabulary_) <= 50_000


def test_lr_coefficients_exist_for_the_explanation_panel(pipe) -> None:
    lr = pipe.named_steps["clf"].named_estimators_["lr"]
    assert lr.coef_.shape[0] == 1
