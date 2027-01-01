import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_gtrg_full_canvas_capture import projection, workflow
from test_gtrg_model_selection import c

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gtrg_model_workflow", ROOT / "scripts/gtrg_model_workflow.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.mark.parametrize("model", [c.FAST, c.FAST_DEV, c.LTX2])
def test_routed_canvas_is_complete_and_preserves_gtrg_asmo(model):
    source = workflow()
    original = copy.deepcopy(source)
    graph = builder.model_workflow(source, model)
    assert source == original
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert nodes[31]["properties"]["gtrg_model_router"] == 1
    assert nodes[31]["widgets_values"][0] == model
    assert nodes[28]["type"] == "AAOASMOMotionLoop"
    assert nodes[5068]["type"] == "ASMOBodyMotionObserver"
    for ident, src, slot, dst, port, typ in graph["links"]:
        assert nodes[src]["outputs"][slot]["type"] == typ
        assert ident in nodes[src]["outputs"][slot]["links"]
        assert nodes[dst]["inputs"][port]["link"] == ident
    child = c.capture_selected_canvas(projection(graph), "31", model)
    kinds = {n["class_type"] for n in child.values()}
    assert not kinds & {"LTXICLoRALoaderModelOnly", "LTXAddVideoICLoRAGuide", "LoraLoaderModelOnly"}
    assert child["4"]["inputs"]["ckpt_name"] == model
    assert child["28"]["inputs"]["images"] == ["5065", 0]
    if model == c.LTX2:
        assert child["20"]["inputs"]["text_encoder"] == c.LTX2_ENCODER
        assert {"LTXAVTextEncoderLoader", "LTXVAudioVAELoader", "LTXVConcatAVLatent",
                "LTXVSeparateAVLatent"} <= kinds
        assert child["11"]["inputs"]["latent_image"] == ["25", 0]
    else:
        assert child["20"]["inputs"]["clip_name"] == c.FAST_ENCODER
        assert c.fast_render_size(child) == [288, 512]
        assert child["11"]["inputs"]["latent_image"] == ["23", 0]
        assert "LTXAVTextEncoderLoader" not in kinds
    assert sum(w["count"] for w in c.request_clock(model, 4, 2, 24, 48000)) == 96


def test_model_choices_and_missing_components():
    choices = c.Continuous.INPUT_TYPES()["required"]["model"][0]
    assert choices == [c.FAST, c.FAST_DEV, c.LTX2, c.LTX, c.LTX_DISTILLED, c.LTX25]
    paths = SimpleNamespace(get_full_path=lambda kind, name: "present" if kind == "checkpoints" else None)
    with pytest.raises(ValueError, match="LTX-2 component is missing"):
        c.preflight_model_files(c.LTX2, paths)
    paths.get_full_path = lambda kind, name: "present"
    c.preflight_model_files(c.LTX2, paths)
    with pytest.raises(ValueError, match="Unsupported"):
        builder.model_workflow(workflow(), c.LTX)


def test_previous_install_receipt_rejects_changed_files(tmp_path):
    spec = importlib.util.spec_from_file_location("installer", ROOT / "scripts/install_gtrg_model_selection.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    before = {"continuation.py": b"old", "timeline.py": b"old timeline"}
    after = {"continuation.py": b"def prepare_ic_lora_canvas(): pass", "timeline.py": b"new timeline"}
    for name, data in before.items():
        (tmp_path / name).write_bytes(data)
    receipt = {"status": "installed", "before": {k: installer.digest(v) for k, v in before.items()},
               "after": {k: installer.digest(v) for k, v in after.items()}}
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    assert installer.matches_previous_receipt(tmp_path, after)
    after["timeline.py"] += b" edited"
    assert not installer.matches_previous_receipt(tmp_path, after)


def test_install_routed_workflow_preserves_existing_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("diagnostics", ROOT / "scripts/install_gtrg_diagnostics.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes").mkdir(parents=True)
    (comfy / "main.py").touch()
    package, target = installer.install(tmp_path, routed=True)
    graph = json.loads(target.read_text(encoding="utf-8"))
    types = {n["type"] for n in graph["nodes"]}
    assert {"AAOContinuous", "AAOASMOMotionLoop", "GTRGRhythmicEditor", "GTRGRhythmicExport"} <= types
    assert (package / "web/model_router.js").is_file()
    assert installer.install(tmp_path, routed=True) == (package, target)
    target.write_text("user edits", encoding="utf-8")
    with pytest.raises(ValueError, match="preserve your edits"):
        installer.install(tmp_path, routed=True)
    assert target.read_text(encoding="utf-8") == "user edits"
