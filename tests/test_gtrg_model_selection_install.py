import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("model_installer",ROOT/"scripts/install_gtrg_model_selection.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

def test_unknown_pair_fails_closed():
    with pytest.raises(ValueError,match="differs"):
        installer.compile_update(dict.fromkeys(installer.FILES,b"unknown"))

@pytest.mark.skipif(not os.environ.get("GTRG_MODEL_SELECTION_ADAPTER"),
                    reason="Audited recovered adapter location not supplied")
def test_exact_recovered_adapter_install(tmp_path):
    source = Path(os.environ["GTRG_MODEL_SELECTION_ADAPTER"])
    originals = {name:(source/name).read_bytes() for name in installer.FILES}
    comfy = tmp_path/"ComfyUI"
    dest = comfy/"custom_nodes/ComfyUI_AudioAnalyze_RenderBridge/phase4"
    dest.mkdir(parents=True)
    (comfy/"main.py").touch()
    for name,data in originals.items():
        (dest/name).write_bytes(data)
    assert installer.install(tmp_path)["status"] == "ready"
    assert {name:(dest/name).read_bytes() for name in installer.FILES} == originals
    with patch.object(installer.socket,"socket") as server:
        server.return_value.__enter__.return_value.connect_ex.return_value = 0
        with pytest.raises(ValueError,match="Close idle"):
            installer.install(tmp_path,apply=True)
        assert {name:(dest/name).read_bytes() for name in installer.FILES} == originals
        server.return_value.__enter__.return_value.connect_ex.return_value = 1
        result=installer.install(tmp_path,apply=True)
    assert result["status"]=="installed"
    backup=Path(result["backup"])
    for name,data in originals.items():
        assert (backup/name).read_bytes()==data
    assert installer.install(tmp_path,apply=True)["status"]=="already_installed"
    # Inspect actual compiled source without loading model libraries.
    import ast
    continuation=(dest/"continuation.py").read_text(encoding="utf-8")
    timeline=(dest/"timeline.py").read_text(encoding="utf-8")
    scope={}
    exec(compile(timeline,"timeline.py","exec"),scope)
    assert set(scope["PROFILES"]) == {scope["LTX"],scope["LTX25"],scope["FAST"],scope["FAST_DEV"],scope["LTX_DISTILLED"]}
    assert scope["PROFILES"][scope["LTX25"]].audio_vae.startswith("separate")
    controller=next(n for n in ast.parse(continuation).body if isinstance(n,ast.ClassDef) and n.name=="Continuous")
    fn=next(n for n in controller.body if isinstance(n,ast.FunctionDef) and n.name=="INPUT_TYPES")
    fn.decorator_list=[]
    scope.update(BASELINE="prompt_only",GUIDED_PROFILES=("beat_guided",))
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"controller.py","exec"),scope)
    assert set(scope["INPUT_TYPES"](None)["required"]["model"][0])==set(scope["ROUTED_MODELS"])

    # Execute only the graph compiler functions from the exact patched source,
    # not Comfy modules or model loaders.
    import copy
    import json
    from test_gtrg_full_canvas_capture import projection, workflow
    scope.update(copy=copy,Path=Path,HERE=ROOT/"comfy/phase4",load=lambda path:json.loads(path.read_text()),
                 LTX2_ENCODER="gemma_3_12B_it_fp4_mixed.safetensors")
    names={"compile_alternate_av","verify_alternate_av_canvas","capture_selected_canvas","capture_canvas","graph"}
    tree=ast.parse(continuation)
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {
                "LTX25_UNET","LTX25_CLIP","LTX25_VIDEO_VAE","LTX25_AUDIO_VAE"} for t in node.targets):
            exec(compile(ast.Module(body=[node],type_ignores=[]),"constants.py","exec"),scope)
        elif isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),"route.py","exec"),scope)
    scope.update(GUIDED="beat_accent_ic_lora")
    for model in scope["PROFILES"]:
        prompt=projection(workflow())
        prompt["31"]["inputs"]["model"]=model
        saved=copy.deepcopy(prompt)
        child=scope["capture_selected_canvas"](prompt,"31",model)
        assert prompt==saved
        assert child["31"]["inputs"]["output_path"]==["30",0]
        assert child["30"]["inputs"]["checkpoint"]==["29",0]
        assert scope["graph"]({"model":model,"canvas":child},Path("run"),1)["31"]["inputs"]["scene_execution"]
