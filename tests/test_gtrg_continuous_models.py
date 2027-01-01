"""CPU regression for the saved AAOContinuous model selection."""
import copy
import sys
from types import SimpleNamespace

import pytest

from test_gtrg_model_selection import c, projection, workflow


def test_saved_continuous_model_is_a_valid_choice():
    prompt = projection(workflow())
    model = prompt["31"]["inputs"]["model"]
    assert model == c.LTX
    assert model in c.Continuous.INPUT_TYPES()["required"]["model"][0]
    child = c.capture_selected_canvas(prompt, "31", model)
    assert child["4"]["inputs"]["ckpt_name"] == model
    assert child["31"]["inputs"]["output_path"] == ["30", 0]


@pytest.mark.parametrize("model", [c.LTX, c.LTX_DISTILLED, c.LTX25, c.LTX2, c.FAST, c.FAST_DEV])
def test_all_choices_reach_preflight_and_compile_on_cpu(monkeypatch, model):
    class ReachedPreflight(Exception):
        pass

    def stop_at_preflight(*args):
        raise ReachedPreflight

    monkeypatch.setattr(c, "preflight_model_files", stop_at_preflight)
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "server", SimpleNamespace(PromptServer=object))
    prompt = projection(workflow())
    prompt["31"]["inputs"]["model"] = model
    original = copy.deepcopy(prompt)
    assert model in c.Continuous.INPUT_TYPES()["required"]["model"][0]
    with pytest.raises(ReachedPreflight):
        c.Continuous().execute({"seeds": ["seed.png"]}, model, 4, 24, 2, 1, "auto", prompt=prompt, unique_id="31")
    child = c.capture_selected_canvas(prompt, "31", model)
    assert child["31"]["inputs"]["model"] == model
    assert prompt == original


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="supported LTX model"):
        c.Continuous().execute({}, "unknown.safetensors", 4, 24, 2, 1, "auto")


def test_installer_recognizes_only_exact_previous_routed_build(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("model_installer", root / "scripts/install_gtrg_model_selection.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    comfy = tmp_path / "ComfyUI"
    adapter = comfy / "custom_nodes/ComfyUI_AudioAnalyze_RenderBridge/phase4"
    adapter.mkdir(parents=True)
    (comfy / "main.py").touch()
    backup = comfy / "user/gtrg_node_backups/model-selection-test"
    backup.mkdir(parents=True)
    baseline = {name: ("baseline " + name).encode() for name in installer.FILES}
    for name, data in baseline.items():
        (backup / name).write_bytes(data)
    monkeypatch.setattr(installer, "RECOVERED", {k: installer.digest(v) for k, v in baseline.items()})
    current = {
        "continuation.py": b"Select a supported LTX model in AAOContinuous",
        "timeline.py": b"ROUTED_MODELS = (*FAST_MODELS, LTX2, LTX, LTX_DISTILLED, LTX25)",
    }

    def compile_update(original, repo):
        if original != baseline:
            raise ValueError("Unrecognized adapter")
        return current

    monkeypatch.setattr(installer, "compile_update", compile_update)
    previous = {
        "continuation.py": b"Select an LTX Video 2B or original LTX-2 19B model",
        "timeline.py": b"ROUTED_MODELS = (*FAST_MODELS, LTX2)",
    }
    monkeypatch.setattr(installer, "compile_previous_update", lambda original, repo: previous)
    for name, data in previous.items():
        (adapter / name).write_bytes(data)
    assert installer.install(tmp_path)["status"] == "ready"
    (adapter / "timeline.py").write_bytes(previous["timeline.py"] + b" user edit")
    with pytest.raises(ValueError, match="Unrecognized"):
        installer.install(tmp_path)
