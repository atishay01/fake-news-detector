"""Metadata heuristics and image forensics."""
from __future__ import annotations

from io import BytesIO

import multimodal as mm
import pytest
from PIL import Image

NEUTRAL = (
    "The Senate voted on Tuesday to approve the budget after weeks of negotiation. "
    "Senator Maria Lopez said the agreement protects funding for rural hospitals. "
    "Republican leader Tom Whitaker criticised the timing but supported the final bill. "
    "The White House said President Daniels would sign it before the end of the week. "
) * 3


def test_empty_text_has_zero_confidence() -> None:
    s = mm.analyze_metadata("   ")
    assert s.confidence == 0.0 and s.name == "metadata"


def test_clickbait_scores_lower_than_sober_reporting() -> None:
    bait = "SHOCKING!! You won't believe this INSANE secret they exposed!! Doctors hate it!!"
    assert mm.analyze_metadata(bait).score < mm.analyze_metadata(NEUTRAL).score


def test_secretary_is_not_flagged_as_the_clickbait_word_secret() -> None:
    s = mm.analyze_metadata("The Secretary of State met allies in Brussels on Monday.")
    assert s.details["clickbait_hits"] == 0


def test_a_trusted_source_raises_and_a_satire_source_lowers_the_score() -> None:
    trusted = mm.analyze_metadata(NEUTRAL, "https://www.reuters.com/x").score
    plain = mm.analyze_metadata(NEUTRAL, None).score
    satire = mm.analyze_metadata(NEUTRAL, "https://www.theonion.com/x").score
    assert satire < plain < trusted


def test_score_is_always_a_probability() -> None:
    for text in ("a", NEUTRAL, "!!!??? " * 50, "WORD " * 300):
        assert 0.0 <= mm.analyze_metadata(text).score <= 1.0


def _image(fmt: str, size=(800, 600)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(buf, format=fmt)
    return buf.getvalue()


def test_forensics_decodes_real_images() -> None:
    jpeg = mm.analyze_image_forensics(_image("JPEG"))
    png = mm.analyze_image_forensics(_image("PNG"))
    assert jpeg.details["format"] == "JPEG" and png.details["format"] == "PNG"
    assert jpeg.score > png.score  # photographs rank above screenshots
    assert all(0.0 <= x.score <= 1.0 for x in (jpeg, png))


def test_forensics_handles_garbage_bytes_without_crashing() -> None:
    s = mm.analyze_image_forensics(b"this is not an image")
    assert s.label == "Could not decode image"
    assert 0.0 < s.confidence <= 1.0
