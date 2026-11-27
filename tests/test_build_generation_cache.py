"""Tests for the generation-cache builder script."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_generation_cache import missing_videos  # noqa: E402


def test_missing_videos_skips_cached(tmp_path):
    v, c = tmp_path / "v", tmp_path / "c"
    v.mkdir()
    c.mkdir()
    (v / "b.mp4").touch()
    (v / "a.mp4").touch()
    (c / "a_hands.npz").touch()
    assert missing_videos(v, c) == [v / "b.mp4"]


def test_missing_videos_without_cache_dir(tmp_path):
    v = tmp_path / "v"
    v.mkdir()
    (v / "b.mp4").touch()
    (v / "a.mp4").touch()
    assert missing_videos(v, tmp_path / "nope") == [v / "a.mp4", v / "b.mp4"]
