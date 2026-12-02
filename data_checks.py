"""Training-data sanity checks (no heavy dependencies, so they are unit-testable)."""
from __future__ import annotations

import pandas as pd


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def leakage_report(train_texts, test_texts) -> dict:
    """How many test articles also appear (exactly, after whitespace/case
    normalisation) in the training set.

    Duplicated articles across a random split inflate accuracy: the model is
    scored on text it has already memorised. This is reported on every training
    run; use ``--dedupe`` to remove duplicates before splitting.
    """
    train_set = {_norm(t) for t in train_texts}
    test_norm = [_norm(t) for t in test_texts]
    overlap = sum(1 for t in test_norm if t in train_set)
    n = len(test_norm)
    return {
        "test_rows": n,
        "test_rows_also_in_train": overlap,
        "test_overlap_pct": round(100.0 * overlap / n, 2) if n else 0.0,
    }


def dedupe_texts(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Drop rows whose normalised text already appeared; keeps the first one."""
    keys = df[text_col].map(_norm)
    return df.loc[~keys.duplicated(keep="first")].reset_index(drop=True)
