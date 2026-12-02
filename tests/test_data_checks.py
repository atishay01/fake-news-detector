import pandas as pd
from data_checks import dedupe_texts, leakage_report


def test_leakage_counts_exact_duplicates_ignoring_case_and_whitespace() -> None:
    train = ["Breaking: Markets rally", "Another  story here"]
    test = ["breaking:   markets RALLY", "Totally new article"]
    r = leakage_report(train, test)
    assert r == {"test_rows": 2, "test_rows_also_in_train": 1, "test_overlap_pct": 50.0}


def test_no_overlap_and_empty_test() -> None:
    assert leakage_report(["a"], ["b"])["test_overlap_pct"] == 0.0
    assert leakage_report(["a"], [])["test_overlap_pct"] == 0.0


def test_dedupe_keeps_first_and_resets_index() -> None:
    df = pd.DataFrame({"text": ["Same story", "same   STORY", "Different"], "label": [1, 0, 1]})
    out = dedupe_texts(df)
    assert list(out["text"]) == ["Same story", "Different"]
    assert list(out.index) == [0, 1]
