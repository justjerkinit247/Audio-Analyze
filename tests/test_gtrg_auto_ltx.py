"""CPU-only checks for automatic LTX selection on the existing controller."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_gtrg_model_selection import c


class Paths:
    def __init__(self, root, files):
        self.root = root
        self.files = files

    def get_user_directory(self):
        return str(self.root)

    def get_filename_list(self, category):
        return self.files.get(category, [])

    def get_full_path(self, category, name):
        return str(self.root / name) if name in self.files.get(category, []) else None


def paths(tmp_path):
    return Paths(tmp_path, {
        "checkpoints": [c.FAST, c.FAST_DEV, c.LTX, c.LTX_DISTILLED, c.LTX2],
        "unet_gguf": [c.LTX25],
        "text_encoders": [c.FAST_ENCODER, c.LTX2_ENCODER],
        "clip_gguf": [c.LTX25_CLIP],
        "vae": [c.LTX25_VIDEO_VAE, c.LTX25_AUDIO_VAE],
    })


@pytest.mark.parametrize("model,family,source", [
    (c.FAST, "ltxv096_distilled", "checkpoints"),
    (c.FAST_DEV, "ltxv096_dev", "checkpoints"),
    (c.LTX, "ltx23_dev", "checkpoints"),
    (c.LTX_DISTILLED, "ltx23_distilled", "checkpoints"),
    (c.LTX2, "ltx2_distilled", "checkpoints"),
    (c.LTX25, "ltx25_distilled", "diffusion_models"),
])
def test_resolve_and_compile_without_changing_editor(tmp_path, model, family, source):
    local = paths(tmp_path)
    before = copy.deepcopy(local.files)
    spec = c.resolve_auto_model(f"auto::{source}::{model}", local)
    assert spec["family"] == family
    config = dict(model=spec["clock_model"], auto_model=spec, fps=24, attempts=1, motion_profile=c.BASELINE)
    child = c.graph(config, Path("run"), 2)
    assert child["save"]["class_type"] == "AAOContinuationSave"
    assert child["gate"]["class_type"] == "AAOASMOMotionLoop"
    assert child["18"]["inputs"]["plan"] == ["plan", 0]
    assert all(value[0] in child for n in child.values()
               for value in n["inputs"].values() if isinstance(value, list))
    if family.startswith("ltxv096"):
        assert child["20"]["class_type"] == "CLIPLoader"
        assert "24" not in child and "21" not in child
    elif family == "ltx25_distilled":
        assert child["4"]["class_type"] == "UnetLoaderGGUF"
        assert child["20"]["class_type"] == "CLIPLoaderGGUF"
        assert child["3"]["inputs"]["vae"] == ["video_vae", 0]
        assert child["21"]["inputs"]["vae_name"] == c.LTX25_AUDIO_VAE
    else:
        assert child["20"]["inputs"]["ckpt_name"] == model
        assert child["21"]["inputs"]["ckpt_name"] == model
    assert local.files == before


def test_auto_skips_incomplete_models_and_rejects_ambiguity(tmp_path):
    local = paths(tmp_path)
    local.files["text_encoders"] = [c.LTX2_ENCODER]
    local.files["checkpoints"] = [c.FAST, c.LTX]
    spec = c.resolve_auto_model("auto", local)
    assert spec["model"] == c.LTX
    local.files["text_encoders"] = ["t5xxl_a.safetensors", "t5xxl_b.safetensors"]
    with pytest.raises(ValueError, match="found 2"):
        c.resolve_auto_model(f"auto::checkpoints::{c.FAST}", local)


def test_explicit_profile_for_renamed_model_and_vae(tmp_path):
    local = paths(tmp_path)
    local.files["checkpoints"].append("my_model.safetensors")
    local.files["vae"].append("my_vae.safetensors")
    (tmp_path / "gtrg_ltx_models.json").write_text(json.dumps({"profiles": [{
        "name": "My LTX", "family": "ltx23_distilled", "source": "checkpoints",
        "model": "my_model.safetensors", "text_encoder": c.LTX2_ENCODER,
        "video_vae": "my_vae.safetensors",
    }]}))
    spec = c.resolve_auto_model("auto::profile::My LTX", local)
    child = c.compile_auto_scene(dict(auto_model=spec, fps=24, attempts=1), Path("run"), 1)
    assert child["3"]["inputs"]["vae"] == ["video_vae", 0]
    assert child["23"]["inputs"]["vae"] == ["video_vae", 0]
    assert child["4"]["inputs"]["ckpt_name"] == "my_model.safetensors"


def test_invalid_profile_path_and_missing_nodes_fail_closed(tmp_path):
    local = paths(tmp_path)
    (tmp_path / "gtrg_ltx_models.json").write_text(json.dumps({"profiles": [{
        "name": "bad", "family": "ltx23_dev", "source": "checkpoints", "model": "../outside.safetensors",
    }]}))
    with pytest.raises(ValueError, match="Invalid relative model path"):
        c.resolve_auto_model("auto", local)


def test_legacy_models_still_available():
    choices = c.Continuous.INPUT_TYPES()["required"]["model"][0]
    assert set(c.ROUTED_MODELS) <= set(choices)
    assert "auto" in choices


def test_installer_emits_valid_automatic_adapter(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("model_installer_auto", root / "scripts/install_gtrg_model_selection.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    previous = '''from .timeline import ROUTED_MODELS, request_clock
def graph(config, root, index):
    return {}
class Continuous:
    def choices(self):
        return {"model": ([*ROUTED_MODELS],)}
    def execute(self, model, folder_paths, prompt, unique_id, motion_profile):
        if model not in ROUTED_MODELS:
            raise ValueError("Select a supported LTX model in AAOContinuous")
        preflight_model_files(model, folder_paths)
        config["motion_profile"] = motion_profile
        if prompt and "output_path" in prompt[unique_id]["inputs"]:
            pass
        if (model in (*FAST_MODELS,LTX_DISTILLED,LTX2) or (model == LTX25 and motion_profile == BASELINE)) and "canvas" not in config:
            pass
        if model in FAST_MODELS:
            config["render_size"] = []
        key = hashlib.sha256(b"").hexdigest()
def capture_canvas(prompt, controller, model):
    return {}
'''
    monkeypatch.setattr(installer, "compile_previous_update",
                        lambda original, repo: {"continuation.py": previous.encode(), "timeline.py": b""})
    output = installer.compile_update({}, root)
    code = output["continuation.py"].decode()
    assert "def compile_auto_scene" in code
    assert "resolve_auto_model(model, folder_paths)" in code
    assert "def continuous_model_choices" in output["timeline.py"].decode()
    compile(code, "continuation.py", "exec")
