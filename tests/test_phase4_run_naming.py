"""Offline regressions for per-reel names and explicit checkpoint resumption."""
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import uuid

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comfy"))
from phase4 import continuation


def test_new_ids_and_explicit_resume(tmp_path):
    a = continuation.reserve_run_root(tmp_path, "auto")
    b = continuation.reserve_run_root(tmp_path, "auto")
    c = continuation.reserve_run_root(tmp_path, "auto:Temple-Shake")
    d = continuation.reserve_run_root(tmp_path, "")
    assert len({a, b, c, d}) == 4
    assert c.name.startswith("Temple-Shake-")
    (a / "manifest.json").write_text("existing")
    assert continuation.reserve_run_root(tmp_path, a.name) == a
    assert (a / "manifest.json").read_text() == "existing"
    assert len(list(tmp_path.iterdir())) == 4


def test_collision_and_parallel_reservations(tmp_path):
    colliding = uuid.UUID(int=0)
    unique = uuid.UUID(hex="123456789abc" + "0" * 20)
    (tmp_path / ("gtrg-" + colliding.hex[:12])).mkdir()
    with patch.object(continuation.uuid, "uuid4", side_effect=[colliding, unique]):
        path = continuation.reserve_run_root(tmp_path, "auto")
    assert path.name == "gtrg-123456789abc"
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(lambda _: continuation.reserve_run_root(tmp_path, "auto"), range(32)))
    assert len(set(paths)) == 32


@pytest.mark.parametrize("name", ["../escape", "auto:../escape", "auto:", "auto:" + "x"*52, "bad/name"])
def test_invalid_names_do_not_create_directories(tmp_path, name):
    with pytest.raises(ValueError):
        continuation.reserve_run_root(tmp_path, name)
    assert not list(tmp_path.iterdir())


def test_default_and_cache_invalidation():
    assert continuation.Continuous.INPUT_TYPES()["required"]["run_name"][1]["default"] == "auto"
    assert math.isnan(continuation.Continuous.IS_CHANGED())
