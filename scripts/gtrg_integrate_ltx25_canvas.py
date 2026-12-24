"""Convert the restored production canvas in memory, not a separate coordinator.
Review-only until the matching recovered-adapter patch is validated on Windows.
"""
import copy
import json
from pathlib import Path

MODEL = "ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf"
CLIP = "gemma4-12b-with-proj-ltx-2.5-Q2_K.gguf"
VIDEO = "ltx-2.5-video-vae-conv-bf16.safetensors"
AUDIO = "ltx-2.5-audio-vae-bf16.safetensors"
PROFILE = "beat_accent_ic_lora"


def convert(document):
    d = copy.deepcopy(document)
    n = {item["id"]: item for item in d["nodes"]}
    expected = {4:"CheckpointLoaderSimple", 20:"LTXAVTextEncoderLoader",
                21:"LTXVAudioVAELoader", 22:"LoraLoaderModelOnly",
                5062:"ASMOAutomaticTrajectoryV1", 31:"AAOContinuous",
                29:"AAOCheckpointAccepted", 5066:"GTRGDependencyGate",
                5067:"GTRGRunStatus", 5068:"ASMOBodyMotionObserver",
                5069:"ASMOCumulativeEvaluator"}
    if len(n) != 41 or len(d["links"]) != 67 or any(n.get(i,{}).get("type") != k for i,k in expected.items()):
        raise ValueError("Expected the restored 41-node GTRG production canvas")
    old_edges = {53:[53,4,2,3,1,"VAE"],74:[74,4,2,23,0,"VAE"],
                 105:[105,4,2,5012,2,"VAE"],100:[100,22,0,5011,0,"MODEL"],
                 97:[97,5064,0,5062,0,"IMAGE"],73:[73,4,0,22,0,"MODEL"]}
    current = {edge[0]:edge for edge in d["links"]}
    if any(current.get(i)!=edge for i,edge in old_edges.items()):
        raise ValueError("Renderer wiring differs from the restored canvas")
    def widgets(i, **values):
        n[i]["widgets_values_named"] = values
        n[i]["widgets_values"] = list(values.values())
    def out(name, typ):
        return dict(name=name,type=typ,links=[])
    def port(name, typ):
        return dict(name=name,type=typ,link=None)
    def replace(i, kind, inputs, outputs, **values):
        n[i].update(type=kind,inputs=inputs,outputs=outputs,
                    properties={"Node name for S&R":kind})
        widgets(i,**values)
    replace(4,"UnetLoaderGGUF",[],[out("MODEL","MODEL")],unet_name="distilled\\"+MODEL)
    replace(20,"CLIPLoaderGGUF",[],[out("CLIP","CLIP")],clip_name=CLIP,type="ltxv")
    replace(21,"VAELoader",[],[out("VAE","VAE")],vae_name=AUDIO)
    # Reuse the old distillation LoRA's position and ID for the separate video VAE.
    replace(22,"VAELoader",[],[out("VAE","VAE")],vae_name=VIDEO)
    replace(5062,"AAOBeatTracks",[port("render_context","AAO_RENDER_CONTEXT"),port("frames","INT")],
            [out("tracks","STRING"),out("planned_guide_receipt","STRING")],width=320,height=576)
    n[29]["inputs"].append(port("motion_receipt","STRING"))
    # Preserve the existing links' IDs; replace only the two obsolete edges and
    # former monolithic VAE output. No extra execution branch.
    rewires = {53:[53,22,0,3,1,"VAE"],74:[74,22,0,23,0,"VAE"],
               105:[105,22,0,5012,2,"VAE"],100:[100,4,0,5011,0,"MODEL"],
               97:[97,18,7,5062,0,"AAO_RENDER_CONTEXT"],
               73:[73,5062,1,29,4,"STRING"]}
    d["links"] = [rewires.get(edge[0],edge) for edge in d["links"]]
    widgets(7,width=320,height=576,length=49,batch_size=1)
    widgets(8,sampler_name="euler_ancestral")
    widgets(5034,tracks="",width=320,height=576)
    for i,w,h in ((5064,320,576),(5065,288,512)):
        widgets(i,upscale_method="bicubic",width=w,height=h,crop="disabled")
    guide = n[5012]["widgets_values_named"].copy()
    guide["strength"] = .85
    widgets(5012,**guide)
    settings = n[31]["widgets_values_named"].copy()
    settings.update(model=MODEL,duration=2,fps=24,scenes=1,attempts=1,
                    run_name="auto",resume_accepted_from="",motion_profile=PROFILE)
    widgets(31,**settings)
    for item in n.values():
        for p in item.get("inputs",[]): p["link"] = None
        for p in item.get("outputs",[]): p["links"] = []
    for ident,a,s,b,p,typ in d["links"]:
        source,target=n[a]["outputs"][s],n[b]["inputs"][p]
        if source["type"] != typ or typ not in target["type"].split(",") or target["link"] is not None:
            raise ValueError("Invalid converted graph edge")
        source["links"].append(ident)
        target["link"]=ident
    return d


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    result=convert(json.loads(args.source.read_text(encoding="utf-8-sig")))
    # Deliberately no in-place or overwrite operation.
    with args.destination.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
