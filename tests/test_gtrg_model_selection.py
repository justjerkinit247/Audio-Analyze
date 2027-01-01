import copy
import sys
from pathlib import Path
import pytest
from test_gtrg_full_canvas_capture import projection, workflow
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"comfy"))
from phase4 import continuation as c
from phase4.timeline import FAST, FAST_DEV, FAST_ENCODER, LTX, request_clock

@pytest.mark.parametrize("model,steps,cfg", [(FAST,8,1.0),(FAST_DEV,20,3.0)])
def test_dropdown_compiles_video_only_graph(model,steps,cfg):
    prompt=projection(workflow())
    prompt["31"]["inputs"]["model"]=model
    original=copy.deepcopy(prompt)
    child=c.capture_selected_canvas(prompt,"31",model)
    assert prompt==original
    kinds={n["class_type"] for n in child.values()}
    assert not kinds & {"LTXAVTextEncoderLoader","LTXVAudioVAELoader","LTXVEmptyLatentAudio",
                        "LTXVConcatAVLatent","LTXVSeparateAVLatent","LTXICLoRALoaderModelOnly",
                        "LoraLoaderModelOnly","LTXAddVideoICLoRAGuide","LTXVCropGuides"}
    assert child["4"]["inputs"]["ckpt_name"]==model
    assert child["20"]["inputs"]=={"clip_name":FAST_ENCODER,"type":"ltxv"}
    assert child["10"]["inputs"]["steps"]==steps
    assert child["9"]["inputs"]["cfg"]==cfg
    assert c.fast_render_size(child)==[288,512]
    assert child["31"]["inputs"]["model"]==model
    assert c.capture_selected_canvas(child,"31",model)==child
    for n in child.values():
        for value in n["inputs"].values():
            if isinstance(value,list):
                assert value[0] in child
    assert sum(w["count"] for w in request_clock(model,4,2,24,48000))==96
    assert c.graph({"model":model,"canvas":child},Path("run"),1)["31"]["inputs"]["scene_execution"]

def test_native_22b_path_remains_unchanged():
    prompt=projection(workflow())
    unwrapped=copy.deepcopy(prompt)
    unwrapped["31"]["inputs"]["inputs"]=["15",0]
    assert c.capture_selected_canvas(prompt,"31",LTX)==c.capture_canvas(unwrapped,"31",LTX)

def test_wrong_checkpoint_and_readiness_gate_rejected():
    prompt=projection(workflow())
    prompt["31"]["inputs"]["model"]=FAST
    prompt["4"]["inputs"]["ckpt_name"]="wrong.safetensors"
    with pytest.raises(ValueError,match="Unrecognized source checkpoint"):
        c.capture_selected_canvas(prompt,"31",FAST)
    prompt["4"]["inputs"]["ckpt_name"]=LTX
    prompt["5066"]["inputs"]["inputs"]=["5066",0]
    with pytest.raises(ValueError,match="Readiness gate"):
        c.capture_selected_canvas(prompt,"31",FAST)

def test_missing_encoder_or_checkpoint_stops_before_generation():
    from types import SimpleNamespace
    paths=SimpleNamespace(get_full_path=lambda folder,name: None)
    with pytest.raises(ValueError,match="checkpoint is missing"):
        c.preflight_model_files(FAST,paths)
    paths.get_full_path=lambda folder,name: "present" if folder=="checkpoints" else None
    with pytest.raises(ValueError,match="requires text encoder"):
        c.preflight_model_files(FAST,paths)
    paths.get_full_path=lambda folder,name: "present"
    c.preflight_model_files(FAST,paths)

@pytest.mark.parametrize("model",[c.LTX_DISTILLED,c.LTX25])
def test_alternate_av_profiles_preserve_full_workflow(model):
    prompt=projection(workflow())
    prompt["31"]["inputs"]["model"]=model
    saved=copy.deepcopy(prompt)
    child=c.capture_selected_canvas(prompt,"31",model)
    assert prompt==saved
    assert child["31"]["inputs"]["model"]==model
    assert child["31"]["inputs"]["output_path"]==["30",0]
    assert child["30"]["inputs"]["checkpoint"]==["29",0]
    assert child["29"]["inputs"]["context"]==["28",1]
    assert {n["class_type"] for n in child.values()}.isdisjoint(
        {"LoraLoaderModelOnly","LTXICLoRALoaderModelOnly","LTXAddVideoICLoRAGuide"})
    assert child["25"]["inputs"]["video_latent"]==["23",0]
    if model==c.LTX25:
        assert child["4"]["class_type"]=="UnetLoaderGGUF"
        assert child["20"]["inputs"]["clip_name"]==c.LTX25_CLIP
        assert child["21"]["inputs"]["vae_name"]==c.LTX25_AUDIO_VAE
        assert child["22"]["inputs"]["vae_name"]==c.LTX25_VIDEO_VAE
    else:
        for ident in ("4","20","21"):
            assert child[ident]["inputs"]["ckpt_name"]==model
    assert c.graph({"model":model,"canvas":child},Path("run"),1)["31"]["inputs"]["scene_execution"]
    for node in child.values():
        for value in node["inputs"].values():
            if isinstance(value,list):
                assert value[0] in child
    assert sum(w["count"] for w in request_clock(model,4,2,24,48000))==96

def test_alternate_av_rejects_wrong_vae():
    prompt=projection(workflow())
    prompt["31"]["inputs"]["model"]=c.LTX25
    child=c.capture_selected_canvas(prompt,"31",c.LTX25)
    child["21"]["inputs"]["vae_name"]="wrong"
    with pytest.raises(ValueError,match="VAE pair"):
        c.capture_canvas(child,"31",c.LTX25)
