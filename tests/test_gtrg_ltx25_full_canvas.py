"""CPU-only structural and recovered-adapter dispatch checks, no model loads."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
SOURCE_HASH="5ec76a933d9e53e6f95a7698c9eb4b4e2805bbca51561ac5f4055c44f08d8977"
PATCHED_HASH="98b087aac1390133848aacb696c459b96288a6d9c9c044852c04558de272e1df"

def module(path):
    spec=importlib.util.spec_from_file_location("fixture_"+path.stem,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

convert=module(ROOT/"scripts/gtrg_integrate_ltx25_canvas.py")
baseline=module(ROOT/"tests/test_gtrg_full_canvas_capture.py")


def apply_patch(source, patch):
    """Apply exact unified-diff context; reject changed installed adapter."""
    if hashlib.sha256(source).hexdigest()!=SOURCE_HASH:
        raise ValueError("Unknown recovered source")
    lines=source.decode().splitlines(keepends=True)
    out=[]; cursor=0
    for line in patch.splitlines(keepends=True)[2:]:
        if line.startswith("@@"):
            start=int(re.match(r"@@ -(\d+)",line)[1])-1
            out.extend(lines[cursor:start]); cursor=start
        elif line[0] in " -":
            if lines[cursor]!=line[1:]:
                raise ValueError("Patch context mismatch")
            if line[0]==" ": out.append(lines[cursor])
            cursor+=1
        elif line[0]=="+": out.append(line[1:])
        else: raise ValueError("Unexpected patch line")
    result="".join(out+lines[cursor:])
    if hashlib.sha256(result.encode()).hexdigest()!=PATCHED_HASH:
        raise ValueError("Patch result mismatch")
    return result


class CanvasTests(unittest.TestCase):
    def test_same_canvas_and_all_operator_nodes(self):
        old=baseline.workflow(); new=convert.convert(old)
        self.assertEqual(len(new["nodes"]),41)
        self.assertEqual(len(new["links"]),67)
        self.assertEqual({x["id"] for x in new["nodes"]},{x["id"] for x in old["nodes"]})
        a={n["id"]:n for n in old["nodes"]}; b={n["id"]:n for n in new["nodes"]}
        for i in (15,16,17,19,27,28,30,5066,5067,5068,5069,5070):
            self.assertEqual(a[i],b[i])
        scene=copy.deepcopy(b[18]); scene["outputs"][7]["links"].remove(97)
        self.assertEqual(a[18],scene)
        self.assertEqual(b[31]["widgets_values_named"]["run_name"],"auto")
        self.assertEqual(b[31]["widgets_values_named"]["attempts"],1)
        self.assertEqual(b[31]["widgets_values_named"]["duration"],2)
        self.assertNotIn("CheckpointLoaderSimple",{n["type"] for n in new["nodes"]})
        self.assertNotIn("LoraLoaderModelOnly",{n["type"] for n in new["nodes"]})
        self.assertEqual(b[29]["inputs"][-1]["name"],"motion_receipt")
        self.assertEqual(b[29]["inputs"][-1]["link"],73)
        self.assertEqual(old,baseline.workflow())

    def test_wrong_canvas_rejected(self):
        old=baseline.workflow(); old["nodes"].pop()
        with self.assertRaises(ValueError): convert.convert(old)


@unittest.skipUnless(os.environ.get("GTRG_RECOVERED_ADAPTER"),"Requires exact recovered adapter snapshot")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        path=Path(os.environ["GTRG_RECOVERED_ADAPTER"])/"phase4"
        source=apply_patch((path/"continuation.py").read_bytes(),
                            (ROOT/"comfy/phase4/ltx25-full-canvas-recovery.patch").read_text())
        motion=module(path/"motion.py")
        timeline=module(path/"timeline.py")
        scope=dict(copy=copy,Path=Path,HERE=path,load=lambda p:json.loads(p.read_text()),
                   **{k:getattr(timeline,k) for k in ("LTX","LTX25","FAST","FAST_ENCODER")},
                   **{k:getattr(motion,k) for k in ("BASELINE","GUIDED","GUIDED_PROFILES","SEMANTIC","add_motion_route")})
        for n in ast.parse(source).body:
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id.startswith("LTX25_"):
                exec(compile(ast.Module(body=[n],type_ignores=[]),"<constants>","exec"),scope)
            if isinstance(n,ast.FunctionDef) and n.name in ("graph","ltx25_guided_recipe","verify_ltx25_canvas","capture_canvas"):
                exec(compile(ast.Module(body=[n],type_ignores=[]),"<reviewed source>","exec"),scope)
        self.capture=scope["capture_canvas"]; self.graph=scope["graph"]
        self.prompt=baseline.projection(convert.convert(baseline.workflow()))
        self.motion=motion

    def test_connected_native_and_dedicated_routes(self):
        original=copy.deepcopy(self.prompt)
        captured=self.capture(self.prompt,"31",convert.MODEL)
        self.assertEqual(original,self.prompt)
        self.assertEqual(len(captured),36)
        self.assertNotIn("5066",captured)
        config=dict(model=convert.MODEL,motion_profile=convert.PROFILE,attempts=1,fps=24,canvas=captured)
        result=self.graph(config,Path("run"),2)
        self.assertEqual(result["27"]["inputs"]["scene_index"],2)
        self.assertTrue(result["31"]["inputs"]["scene_execution"])
        self.assertEqual(result["29"]["inputs"]["motion_receipt"],["5062",1])
        # Actual captured ASMO positive and motion proof sees the same renderer.
        subset={k:v for k,v in result.items() if v["class_type"] not in {"AAOInputs","AAOSceneWindow","AAOWindowPlan","AAOValidatePlan","AAOSceneRenderInputs","AAOASMOMotionLoop","AAOFinishScene","AAOCheckpointAccepted","AAOExportContinuous","AAOContinuous"}}
        self.assertTrue(self.motion.verify_guided_route(subset,"18")["guide_route"])
        del config["canvas"]
        self.assertEqual(self.graph(config,Path("run"),1)["4"]["class_type"],"UnetLoaderGGUF")

    def test_fail_closed_wrong_models_or_routes(self):
        for ident,port,value in (("4","unet_name","wrong.gguf"),("20","clip_name","bad.gguf"),
                                 ("21","vae_name",convert.VIDEO),("23","vae",["21",0]),
                                 ("29","motion_receipt",["18",1]),("31","attempts",2),
                                 ("5012","strength",0),("5062","frames",["18",4])):
            p=copy.deepcopy(self.prompt); p[ident]["inputs"][port]=value
            with self.subTest(ident=ident,port=port),self.assertRaises(ValueError):
                self.capture(p,"31",convert.MODEL)


if __name__=="__main__": unittest.main()
