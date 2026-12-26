import json
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from audio_analyze.gtrg_rhythmic_editor import build_checkpoint_editorial_plan

ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path):
    root = tmp_path / "output" / "ASMO_1_4" / "pilot"
    root.mkdir(parents=True)
    audio = tmp_path / "original.wav"
    audio.touch()
    base = root / "continuous-draft.mp4"
    base.touch()
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")
    windows = [{"index": i+1, "start": i*48, "end": (i+1)*48, "count": 48}
               for i in range(2)]
    write(root / "manifest.json", {"key": "test", "config": {
        "fps": 24, "windows": windows, "inputs": {"audio": str(audio)}}})
    write(root / "status.json", {"state": "complete_draft", "completed_scenes": 2,
          "export": {"path": str(base), "fps": 24, "frames": 96,
                     "sha256": __import__("hashlib").sha256(b"").hexdigest()}})
    for i, window in enumerate(windows, 1):
        scene = root / f"scene_{i:03}"
        scene.mkdir()
        (scene / "scene.mkv").touch()
        source = scene / "plan.json"
        write(source, {"results": [{"scene": {"start": (i-1)*2, "end": i*2},
                "tap_sync": {"primary_sync_targets_relative_seconds": [0.5]}}],
            "editorial_audio_markers": {"audio_path": str(audio),
                 "tap_accent_candidates": [{"time": 0.5, "tap_score": 1},
                                           {"time": 2.5, "tap_score": 1}]}})
        write(scene / "accepted.json", {"key": "test", "window": window,
             "source_plan": str(source), "hashes": {"scene.mkv": "fixture"},
             "quality_status": "draft"})
    return root


def test_completed_run(tmp_path):
    root = fixture(tmp_path)
    plan = build_checkpoint_editorial_plan(root, overlay_seconds=0.5)
    assert plan["total_frames"] == 96
    assert plan["fps"] == 24
    assert [r["start"] for r in plan["tracks"]["V2"]] == [12, 60]
    assert len(plan["checkpoint_provenance"]) == 2
    assert plan["media_decoded"] is False


def test_legacy_checkpoint(tmp_path):
    root = fixture(tmp_path)
    source = root / "scene_002" / "plan.json"
    data = json.loads(source.read_text())
    del data["editorial_audio_markers"]
    source.write_text(json.dumps(data))
    plan = build_checkpoint_editorial_plan(root)
    assert [r["start"] for r in plan["tracks"]["V2"]] == [12, 60]
    assert plan["checkpoint_provenance"][1]["marker_source"] == "legacy_selected_targets_unweighted"


def test_wrong_scene_rejected(tmp_path):
    root = fixture(tmp_path)
    source = root / "scene_002" / "accepted.json"
    data = json.loads(source.read_text())
    data["key"] = "another-run"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="another run"):
        build_checkpoint_editorial_plan(root)


def test_incomplete_run_rejected(tmp_path):
    root = fixture(tmp_path)
    status = root / "status.json"
    status.write_text('{"state":"rendering"}')
    with pytest.raises(ValueError, match="completed"):
        build_checkpoint_editorial_plan(root)


def test_enabled_node_uses_run(tmp_path):
    root = fixture(tmp_path)
    spec = importlib.util.spec_from_file_location("editor_test", ROOT / "comfy/custom_nodes/ComfyUI_GTRG_Diagnostics/__init__.py")
    node_module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"server": types.SimpleNamespace(PromptServer=types.SimpleNamespace()),
        "folder_paths": types.SimpleNamespace(get_output_directory=lambda: str(tmp_path / "output"))}):
        spec.loader.exec_module(node_module)
        run = node_module._snapshot(root.name)
        with patch.object(node_module, "_report_dir", return_value=tmp_path):
            output = node_module.GTRGRhythmicEditor().execute(
                {"repo": str(ROOT)}, True, "", "[]", "", 10, 30, 0, 1, .25, 1, .35, True, run=run, performance_accents=True)
    plan = json.loads(Path(output["result"][0]).read_text())
    assert plan["fps"] == 24 and plan["total_frames"] == 96
    assert len(plan["tracks"]["V2"]) == 2
    assert any(r["effect"] == "performance_accent" for r in plan["tracks"]["V3"])

