"""Source-domain scoring. Regression tests for the ``lstrip("www.")`` bug."""
from __future__ import annotations

import multimodal as mm
import pytest

CREDS = mm._load_source_credibility()


@pytest.mark.parametrize(
    "url,host",
    [
        ("https://www.wsj.com/articles/x", "wsj.com"),
        ("https://wsj.com/x", "wsj.com"),
        ("https://www.washingtonpost.com/a", "washingtonpost.com"),
        ("https://www.wired.com/story", "wired.com"),
        ("reuters.com/world/article", "reuters.com"),  # pasted without a scheme
        ("www.bbc.co.uk/news", "bbc.co.uk"),
        ("https://user:pw@www.nytimes.com:8443/x?y=1#z", "nytimes.com"),
        ("HTTPS://WWW.CNN.COM./x", "cnn.com"),  # case + trailing dot
    ],
)
def test_host_extraction(url, host) -> None:
    assert mm._host_of(url) == host


@pytest.mark.parametrize("bad", [None, "", "   ", "https://", "http://[::1"])
def test_host_extraction_rejects_junk(bad) -> None:
    assert mm._host_of(bad) is None


def test_domains_starting_with_w_are_no_longer_misread() -> None:
    """wsj.com / washingtonpost.com were scored 'unknown'; the satire site was neutral."""
    wsj, _ = mm._score_source("https://www.wsj.com/x", CREDS)
    wapo, _ = mm._score_source("https://www.washingtonpost.com/x", CREDS)
    low, _ = mm._score_source("https://www.worldnewsdailyreport.com/x", CREDS)
    assert wsj == pytest.approx(0.75)
    assert wapo > 0.5
    assert low == pytest.approx(0.20)  # was 0.5 ("unknown") before the fix


def test_every_listed_domain_scores_as_its_own_tier() -> None:
    """Whatever the domain's first letter, listing it must actually take effect."""
    tier_score = {"trusted": 0.90, "mainstream": 0.75, "mixed": 0.50, "low": 0.20, "satire": 0.10}
    domains = {d: t for d, t in CREDS.items() if not d.startswith("_")}
    assert len(domains) >= 40
    for domain, tier in domains.items():
        for url in (f"https://{domain}/a", f"https://www.{domain}/a", f"{domain}/a"):
            score, label = mm._score_source(url, CREDS)
            assert score == pytest.approx(tier_score[tier]), (url, label)


def test_subdomains_match_their_parent_and_lookalikes_do_not() -> None:
    assert mm._score_source("https://edition.cnn.com/x", CREDS)[0] > 0.5
    assert mm._score_source("https://cnn.com.evil.example/x", CREDS)[0] == 0.5
    assert mm._score_source("https://notcnn.com/x", CREDS)[0] == 0.5


def test_metadata_keys_in_the_json_are_never_treated_as_domains() -> None:
    assert mm._score_source("https://_comment/x", CREDS)[0] in (0.5, None)


def test_no_url_means_no_source_signal() -> None:
    assert mm._score_source(None, CREDS)[0] is None
    assert mm._score_source("", CREDS)[0] is None
