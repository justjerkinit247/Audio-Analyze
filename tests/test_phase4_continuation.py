import json
import sys
import tempfile
import unittest
import wave
from unittest.mock import patch
from fractions import Fraction
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"comfy"))
from phase4.timeline import LTX, PROFILES, boundaries, request_clock, trim
from phase4.storage import accepted, assemble, save_scene, digest, verify_input_hashes, validate_audio_length
from phase4.continuation import graph
from phase4 import continuation


class ClockTests(unittest.TestCase):
    def test_terminal_status_distinguishes_machine_acceptance_from_draft(self):
        self.assertEqual(continuation.completion_state("machine_accepted"), "complete")
        self.assertEqual(continuation.completion_state("draft"), "complete_draft")
        with self.assertRaisesRegex(ValueError, "Unknown export quality status"):
            continuation.completion_state("unknown")

    def test_legacy_two_node_editor_matches_api_and_executed_scene_recipe(self):
        directory = Path(__file__).resolve().parents[1]/"comfy"/"workflows"
        prefix = "GTRG ASMO Final LTX 2.3 Native Local Version 1.4"
        # This API is the historical two-node coordinator, not a browser export
        # of the restored production canvas. Preserve its exact legacy contract.
        fixture = Path(__file__).resolve().parent/"fixtures"/"phase4_legacy_two_node_editor.json"
        editor = json.loads(fixture.read_text(encoding="utf-8"))
        api = json.loads((directory/(prefix+" API.json")).read_text(encoding="utf-8"))
        by_id = {n["id"]:n for n in editor["nodes"]}
        self.assertEqual({str(k) for k in by_id},set(api))
        for ident,node in by_id.items():
            actual = api[str(ident)]
            self.assertEqual(node["type"],actual["class_type"])
            widget_names = [n["name"] for n in node["inputs"] if "widget" in n]
            self.assertEqual(len(widget_names),len(node["widgets_values"]))
            for name,value in zip(widget_names,node["widgets_values"]):
                self.assertEqual(actual["inputs"][name],value)
        for link,origin,slot,target,port,_ in editor["links"]:
            inp = by_id[target]["inputs"][port]
            self.assertEqual(inp["link"],link)
            self.assertIn(link,by_id[origin]["outputs"][slot]["links"])
            self.assertEqual(api[str(target)]["inputs"][inp["name"]],[str(origin),slot])
        controller, = [n for n in api.values() if n["class_type"]=="AAOContinuous"]
        control = controller["inputs"]
        self.assertEqual(control["model"],LTX)
        self.assertEqual(control["attempts"],1)
        config = {k:control[k] for k in ("fps","attempts")}
        config["motion_profile"] = control.get("motion_profile",continuation.BASELINE)
        native = json.loads((directory.parent/"phase4"/"native_recipe.json").read_text(encoding="utf-8"))
        child = graph(config,Path("fixture"),2)
        self.assertEqual(child["plan"]["inputs"],{"directory":str(Path("fixture")),"index":2})
        self.assertEqual(child["save"]["inputs"]["index"],2)
        self.assertEqual(child["18"]["inputs"]["fps"],control["fps"])
        self.assertEqual(child["gate"]["inputs"]["max_attempts"],control["attempts"])
        for kind,port in (("RandomNoise","noise_seed"),("EmptyLTXVLatentVideo","length"),
                          ("LTXVEmptyLatentAudio","frames_number"),("LTXVEmptyLatentAudio","frame_rate")):
            ref, = [n for n in native.values() if n["class_type"]==kind]
            actual, = [n for n in child.values() if n["class_type"]==kind]
            self.assertEqual(actual["inputs"][port],ref["inputs"][port])
        for node in child.values():
            for value in node["inputs"].values():
                if isinstance(value,list):
                    self.assertIn(value[0],child)

    def test_restored_operator_canvas_is_distinct_from_legacy_api(self):
        import test_gtrg_full_canvas_capture as full
        editor = full.workflow()
        projected = full.projection(editor)
        self.assertEqual(len(editor["nodes"]), 41)
        self.assertEqual(len(editor["links"]), 67)
        self.assertEqual(len(projected), 40)
        self.assertNotIn("5070", projected)  # frontend-only telemetry
        controllers = [k for k, n in projected.items() if n["class_type"] == "AAOContinuous"]
        self.assertEqual(controllers, ["31"])
        self.assertEqual(projected["31"]["inputs"]["inputs"], ["5066", 0])
        self.assertEqual(projected["5066"]["inputs"]["inputs"], ["15", 0])
        self.assertEqual(projected["27"]["inputs"]["inputs"], ["15", 0])
        self.assertEqual(projected["31"]["inputs"]["attempts"], 1)
        for ident, origin, slot, target, port, _ in editor["links"]:
            node = next(n for n in editor["nodes"] if n["id"] == target)
            self.assertEqual(node["inputs"][port]["link"], ident)
            self.assertEqual(projected[str(target)]["inputs"][node["inputs"][port]["name"]],
                             [str(origin), slot])
        # A structural projection is not a certified live API export.

    def test_boundaries(self):
        fps = Fraction(24000,1001)
        durations = [Fraction(i,37) for i in range(10,40)]
        for overlap in (0,1,4):
            windows = boundaries(durations,fps,44100,PROFILES[LTX],overlap)
            self.assertEqual(windows[-1]["end"],round(sum(durations)*fps))
            for i,w in enumerate(windows):
                self.assertEqual(w["generated"]%8,1)
                self.assertEqual(w["generated"],w["leading"]+w["count"]+w["trailing"])
                self.assertEqual(w["leading"],overlap if i else 0)
                self.assertEqual(w["audio_start"],windows[i-1]["audio_end"] if i else 0)
                self.assertEqual(w["audio_end"],round(w["end"]*44100/fps))

    def test_graph(self):
        g = graph({"fps":24,"attempts":2},Path("run"),2)
        self.assertEqual(g["24"]["inputs"]["frames_number"],g["7"]["inputs"]["length"])
        self.assertEqual(g["24"]["inputs"]["frame_rate"],g["5"]["inputs"]["frame_rate"])
        self.assertEqual(g["gate"]["inputs"]["max_attempts"],2)
        self.assertEqual(g["save"]["inputs"]["images"],["19",0])
        self.assertEqual(g["19"]["inputs"]["images"],["gate",0])
        def visit(k,ancestors):
            self.assertNotIn(k,ancestors)
            for value in g[k]["inputs"].values():
                if isinstance(value,list):
                    visit(value[0],ancestors|{k})
        visit("save",set())

    def test_unknown(self):
        for model,fps in (("unknown",24),(LTX,25)):
            with self.assertRaises(ValueError):
                request_clock(model,4,2,fps,44100)

    def test_resume_at_second_scene_and_surface_failure(self):
        windows = request_clock(LTX,4,2,24,48000)
        c = dict(fps=24,attempts=2,windows=windows)
        posted = []
        def server(base,path,data=None):
            if path=="/queue":
                return dict(queue_pending=[],queue_running=[])
            if path=="/prompt":
                posted.append(data["prompt"]["save"]["inputs"]["index"])
                return dict(prompt_id="fixture")
            return {"fixture":{"status":{"status_str":"error","messages":[
                ["execution_error",{"node_id":"gate","node_type":"AAOASMOMotionLoop",
                                    "exception_type":"ValueError","exception_message":"fixture error",
                                    "current_inputs":{"private":"do not retain"}}]
            ]}}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(continuation,"accepted",return_value=[{"window":windows[0]}]), \
                 patch.object(continuation,"rpc",side_effect=server), \
                 patch.object(continuation,"verify_inputs"), patch.object(continuation.time,"sleep"):
                continuation.coordinate(root,c,"key","offline")
            self.assertEqual(posted,[2])
            status = json.loads((root/"status.json").read_text())
            self.assertEqual(status["state"],"failed")
            self.assertEqual(status["scene"],2)
            self.assertEqual(status["prompt_id"],"fixture")
            self.assertEqual(status["execution_failure"],{
                "event":"execution_error","node_id":"gate","node_type":"AAOASMOMotionLoop",
                "exception_type":"ValueError","exception_message":"fixture error"})

    def test_terminal_history_observed_after_queue_exit(self):
        windows = request_clock(LTX,4,2,24,48000)
        config = dict(fps=24,attempts=1,windows=windows)
        history_reads = []
        def server(base,path,data=None):
            if path=="/queue":
                return dict(queue_pending=[],queue_running=[])
            if path=="/prompt":
                return dict(prompt_id="race")
            history_reads.append(path)
            if len(history_reads)==2:
                return {"race":{"status":{"status_str":"error","messages":[
                    ["execution_error",{"node_id":"gate","exception_message":"terminal failure"}]
                ]}}}
            return {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(continuation,"accepted",return_value=[{"window":windows[0]}]), \
                 patch.object(continuation,"rpc",side_effect=server), \
                 patch.object(continuation,"verify_inputs"), patch.object(continuation.time,"sleep"):
                continuation.coordinate(root,config,"key","offline")
            status = json.loads((root/"status.json").read_text())
            self.assertEqual(len(history_reads),2)
            self.assertEqual(status["prompt_id"],"race")
            self.assertEqual(status["execution_failure"]["exception_message"],"terminal failure")

    def test_single_attempt_defaults(self):
        self.assertEqual(continuation.Continuous.INPUT_TYPES()["required"]["attempts"][1]["default"],1)
        root = Path(__file__).resolve().parents[1]/"comfy"/"workflows"
        prefix = "GTRG ASMO Final LTX 2.3 Native Local Version 1.4"
        api = json.loads((root/(prefix+" API.json")).read_text(encoding="utf-8"))
        editor = json.loads((root/(prefix+".json")).read_text(encoding="utf-8"))
        node = next(n for n in editor["nodes"] if n["type"]=="AAOContinuous")
        widget_names = [n["name"] for n in node["inputs"] if "widget" in n]
        self.assertEqual(api["2"]["inputs"]["attempts"],1)
        self.assertEqual(node["widgets_values"][widget_names.index("attempts")],1)
        self.assertEqual(graph({"fps":24,"attempts":1},Path("run"),2)["gate"]["inputs"]["max_attempts"],1)

    def test_failure_summary_fallback(self):
        self.assertEqual(continuation.execution_failure({"status":{"messages":[]}}),{"event":"unknown"})
        self.assertEqual(continuation.execution_failure({"status":{"messages":[
            ["execution_interrupted",{"node_id":7,"traceback":["private"]}]
        ]}}),{"event":"execution_interrupted","node_id":"7"})


class CoordinateInstallerTests(unittest.TestCase):
    def test_recognizes_phase4_scene_context_with_later_motion_override(self):
        from phase4.install import has_phase4_scene_context
        value = """
scene = core.select_scene(plan, clip_index)
if 'phase4' in plan:
    scene['phase4'] = plan['phase4']
override = (plan.get('phase4') or {}).get('motion_override')
if override:
    scene = dict(scene)
return scene
"""
        self.assertTrue(has_phase4_scene_context(value))
        self.assertFalse(has_phase4_scene_context("return core.select_scene(plan, clip_index)"))

    def test_recognizes_complete_v2_context_without_reinserting_old_history(self):
        from phase4.install import has_continuation_context_v2
        fragments = [
            "ASMO_CONTINUATION_CONTEXT_V2",
            "Prior accepted-scene review flags (uncertain observations, not action instructions): ",
            "images.append(encode_image_base64(phase['identity']))",
            "Master output frame interval:",
        ]
        self.assertTrue(has_continuation_context_v2("\n".join(fragments)))
        for i in range(len(fragments)):
            self.assertFalse(has_continuation_context_v2("\n".join(fragments[:i]+fragments[i+1:])))

    def test_patch_applies_once_and_rejects_unknown_worker(self):
        import shutil
        from phase4.install import coordinate_repair
        if not shutil.which("git"):
            self.skipTest("Git is required for coordinate repair")
        old = "def locate():\n    return 1\n"
        new = "def locate():\n    return 2\n"
        with tempfile.TemporaryDirectory() as tmp:
            patch_file = Path(tmp)/"repair.patch"
            patch_text = ("--- a/pipeline_worker.py\n+++ b/pipeline_worker.py\n"
                          "@@ -1,2 +1,2 @@\n def locate():\n-    return 1\n+    return 2\n")
            for patch_eol in ("\n","\r\n"):
                patch_file.write_bytes(patch_text.replace("\n",patch_eol).encode("utf-8"))
                for worker_eol in ("\n","\r\n"):
                    with self.subTest(patch_eol=repr(patch_eol),worker_eol=repr(worker_eol)):
                        before = old.replace("\n",worker_eol)
                        after = new.replace("\n",worker_eol)
                        self.assertEqual(coordinate_repair(before,patch_file),after)
                        self.assertEqual(coordinate_repair(after,patch_file),after)
                        with self.assertRaisesRegex(ValueError,"does not match installed worker"):
                            coordinate_repair(before.replace("return 1","return 3"),patch_file)


class RuntimeFixtureTests(unittest.TestCase):
    def test_portable_workflow_requires_local_paths_without_mutating_file(self):
        from phase4.check_runtime import operator_graph
        api = (Path(__file__).resolve().parents[1]/"comfy"/"workflows"/
               "GTRG ASMO Final LTX 2.3 Native Local Version 1.4 API.json")
        original = api.read_bytes()
        with self.assertRaisesRegex(ValueError,"local fixture paths"):
            operator_graph(api)
        overrides = dict(audio_path="fixture.wav",seed_paths="fixture.png",
                         repo_path="repo",python_path="python")
        graph = operator_graph(api,overrides)
        for key,value in overrides.items():
            self.assertEqual(graph["1"]["inputs"][key],value)
        self.assertEqual(graph["2"]["inputs"]["attempts"],1)
        self.assertEqual(api.read_bytes(),original)


class MotionRouteTests(unittest.TestCase):
    def test_output_cues_drive_actual_guide_positions_with_anchor_shift(self):
        from phase4.motion import make_tracks
        w = request_clock(LTX,4,2,24,44100)[1]
        subjects = [{"label":"A","box":[0.1,0.2,0.3,0.8],"confidence":0.9},
                    {"label":"B","box":[0.6,0.2,0.8,0.8],"confidence":0.9}]
        tracks,receipt = make_tracks(subjects,[0.0,0.5,1.25,2.0],w,24)
        self.assertEqual(receipt["guide_peak_frames"],[13,31])
        self.assertEqual(receipt["excluded_boundary_cues"],[0.0,2.0])
        self.assertEqual(len(tracks),2)
        for track in tracks:
            self.assertEqual(len(track),w["generated"])
            self.assertEqual(track[13]["x"],track[0]["x"])
            self.assertGreater(track[13]["y"],track[12]["y"])
            self.assertGreater(track[31]["y"],track[32]["y"])
            self.assertEqual(track[15],track[0])
            self.assertEqual(track[-1],track[0])
        self.assertNotEqual(tracks[0][0]["x"],tracks[1][0]["x"])
        self.assertFalse(receipt["motion_measured"])
        with self.assertRaisesRegex(ValueError,"No interior"):
            make_tracks(subjects,[0.0,2.0],w,24)
        with self.assertRaisesRegex(ValueError,"Uncertain"):
            make_tracks([dict(subjects[0],confidence=0.2)],[0.5],w,24)

    def test_actual_beat_node_uses_gemma_context_and_audio_cues(self):
        from phase4.motion import BeatTracks, WIDTH, HEIGHT, cue_times
        w = request_clock(LTX,4,2,24,44100)[1]
        scene = {"scene":{"duration":2.0},"tap_sync":{"primary_sync_targets_relative_seconds":[1.25,0.5,0.5]}}
        cues = cue_times(scene)
        context = {"plan":{"phase4":{"window":w,"fps":24,"motion_cues":cues}},
                   "asmo":{"subjects":[{"label":"A","box":[0.1,0.2,0.3,0.8],"confidence":0.9}]}}
        tracks,receipt = BeatTracks().execute(context,w["generated"],WIDTH,HEIGHT)
        self.assertEqual(json.loads(receipt)["guide_peak_frames"],[13,31])
        self.assertEqual(len(json.loads(tracks)[0]),w["generated"])
        with self.assertRaisesRegex(ValueError,"dimensions disagree"):
            BeatTracks().execute(context,w["generated"]+8,WIDTH,HEIGHT)

    def test_measured_evidence_never_claims_guide_causality(self):
        from phase4.motion import measured_guide_evidence
        w = request_clock(LTX,4,2,24,44100)[1]
        plan = {"output_cues":[0.5,1.25]}
        review = {"beat_review":{"status":"measured","screen_passed":True,
                                 "planned_cues":[0.5,1.25],"measurements":{"frames":48,"fps":24}},
                  "timing_edit":{"applied":True}}
        evidence = measured_guide_evidence(plan,review,w,24)
        self.assertTrue(evidence["optical_flow_screen_passed"])
        self.assertTrue(evidence["timing_edit_applied"])
        self.assertFalse(evidence["conditioning_causality_verified"])
        self.assertFalse(evidence["semantic_gesture_verified"])
        review["beat_review"]["measurements"]["frames"]=49
        self.assertFalse(measured_guide_evidence(plan,review,w,24)["optical_flow_screen_passed"])
        self.assertEqual(measured_guide_evidence(plan,{},w,24)["measurement_status"],"unverified")

    def test_motion_lora_preflight_reads_header_without_loading_weights(self):
        from phase4.motion import reference_downscale, LORA
        import struct
        from types import ModuleType
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/LORA
            def write(metadata):
                header=json.dumps({"__metadata__":metadata}).encode()
                p.write_bytes(struct.pack("<Q",len(header))+header)
            write({"reference_downscale_factor":"2"})
            self.assertEqual(reference_downscale(p),2)
            paths=ModuleType("folder_paths")
            paths.get_full_path=Mock(return_value=str(p))
            with patch.dict(sys.modules,{"folder_paths":paths}):
                self.assertEqual(continuation.guided_model_preflight(),2)
                paths.get_full_path.assert_called_once_with("loras",LORA)
                paths.get_full_path.return_value=None
                with self.assertRaisesRegex(ValueError,"model is missing"):
                    continuation.guided_model_preflight()
            for metadata in ({},{"reference_downscale_factor":"1"},
                             {"reference_downscale_factor":"NaN"}):
                write(metadata)
                with self.assertRaises(ValueError):
                    reference_downscale(p)
            p.write_bytes(struct.pack("<Q",1000)+b"{}")
            with self.assertRaisesRegex(ValueError,"header length"):
                reference_downscale(p)

    def test_captured_route_requires_live_motion_and_gemma_conditioning(self):
        from phase4.motion import GUIDED, GUIDED_CAPTURE_TYPES, verify_guided_route
        import copy
        recipe = graph({"fps":24,"attempts":1,"motion_profile":GUIDED},Path("run"),1)
        # Reproduce the installed gate's restricted traversal; model loaders outside
        # its clone set are intentionally not captured.
        original = {"VAEDecodeTiled","SamplerCustomAdvanced","CFGGuider",
                    "KSamplerSelect","ManualSigmas","RandomNoise","LTXVConditioning",
                    "LTXVPreprocess","CLIPTextEncode","EmptyLTXVLatentVideo",
                    "LTXVImgToVideoInplace","LTXVEmptyLatentAudio",
                    "LTXVConcatAVLatent","LTXVSeparateAVLatent"}
        capture = {}
        def visit(ident):
            node = recipe[ident]
            if ident in capture or node["class_type"] not in original|GUIDED_CAPTURE_TYPES:
                return
            capture[ident] = node
            for val in node["inputs"].values():
                if isinstance(val,list) and len(val)==2 and val[0] in recipe:
                    visit(val[0])
        visit(recipe["gate"]["inputs"]["images"][0])
        receipt = verify_guided_route(capture,"18")
        self.assertEqual(receipt["route"],["9","motion_guide","5","1"])
        self.assertEqual(receipt["guide_route"],["11","25","motion_guide","motion_draw","motion_tracks"])
        self.assertFalse(receipt["motion_measured"])
        for ident,port,replacement in (
            ("9","positive",["5",0]),("25","video_latent",["23",0]),
            ("1","text","wrong prompt"),("motion_tracks","frames",33),
            ("motion_guide","strength",0),("motion_draw","width",288),
        ):
            broken = copy.deepcopy(capture)
            broken[ident]["inputs"][port] = replacement
            with self.assertRaises(ValueError):
                verify_guided_route(broken,"18")

    def test_guided_preflight_invokes_installed_gate_and_rejects_old_audit(self):
        from phase4.motion import GUIDED
        from types import ModuleType, SimpleNamespace
        from unittest.mock import Mock
        config = {"fps":24,"attempts":1,"motion_profile":GUIDED,"inputs":{"repo":"fixture"}}
        recipe = graph(config,Path("run"),1)
        node_module = ModuleType("nodes")
        gate_module = ModuleType("fixture_gate")
        gate = type("Gate",(),{"__module__":"fixture_gate"})
        node_module.NODE_CLASS_MAPPINGS = {n["class_type"]:object for n in recipe.values()}
        node_module.NODE_CLASS_MAPPINGS["AAOASMOMotionLoop"] = gate
        gate_module.capture_recipe = Mock(return_value={"positive_route":{"guide_route":["guide"]}})
        execution = ModuleType("comfy_execution")
        graph_module = ModuleType("comfy_execution.graph")
        graph_module.DynamicPrompt = lambda value:value
        with patch.dict(sys.modules,{"nodes":node_module,"fixture_gate":gate_module,
                        "comfy_execution":execution,"comfy_execution.graph":graph_module}):
            self.assertEqual(continuation.guided_capture_preflight(config,Path("run")),{"guide_route":["guide"]})
            args = gate_module.capture_recipe.call_args.args
            self.assertEqual(args[2]["phase4"]["motion_profile"],GUIDED)
            gate_module.capture_recipe.return_value={"positive_route":{"status":"verified"}}
            with self.assertRaisesRegex(ValueError,"has not verified"):
                continuation.guided_capture_preflight(config,Path("run"))
            del node_module.NODE_CLASS_MAPPINGS["LTXVDrawTracks"]
            with self.assertRaisesRegex(ValueError,"missing registered nodes"):
                continuation.guided_capture_preflight(config,Path("run"))

    def test_motion_route_reaches_sampler_and_crop_precedes_decode(self):
        from phase4.motion import GUIDED, WIDTH, HEIGHT
        baseline = graph({"fps":24,"attempts":1},Path("run"),2)
        guided = graph({"fps":24,"attempts":1,"motion_profile":GUIDED},Path("run"),2)
        self.assertNotIn("motion_tracks",baseline)
        self.assertEqual(guided["motion_tracks"]["inputs"]["frames"],guided["7"]["inputs"]["length"])
        self.assertEqual(guided["motion_tracks"]["inputs"]["render_context"],["18",7])
        self.assertEqual(guided["motion_draw"]["inputs"]["tracks"],["motion_tracks",0])
        self.assertEqual(guided["motion_guide"]["inputs"]["image"],["motion_draw",0])
        self.assertEqual(guided["9"]["inputs"]["model"],["motion_lora",0])
        self.assertEqual(guided["9"]["inputs"]["positive"],["motion_guide",0])
        self.assertEqual(guided["9"]["inputs"]["negative"],["motion_guide",1])
        self.assertEqual(guided["25"]["inputs"]["video_latent"],["motion_guide",2])
        self.assertEqual(guided["11"]["inputs"]["latent_image"],["25",0])
        self.assertEqual(guided["motion_crop"]["inputs"]["latent"],["26",0])
        self.assertEqual(guided["3"]["inputs"]["samples"],["motion_crop",2])
        self.assertEqual(guided["gate"]["inputs"]["images"],["motion_output",0])
        self.assertEqual(guided["save"]["inputs"]["motion_receipt"],["motion_tracks",1])
        self.assertEqual((guided["7"]["inputs"]["width"],guided["7"]["inputs"]["height"]),(WIDTH,HEIGHT))
        self.assertEqual((WIDTH//32%2,HEIGHT//32%2),(0,0))
        with self.assertRaisesRegex(ValueError,"exactly one"):
            graph({"fps":24,"attempts":2,"motion_profile":GUIDED},Path("run"),2)


class SemanticMotionTests(unittest.TestCase):
    def fixture(self):
        from phase4.semantic_motion import specification
        w = request_clock(LTX,4,2,24,44100)[1]
        subjects = [{"label":"Lead","box":[0.1,0.2,0.3,0.8],"confidence":0.9},
                    {"label":"Support","box":[0.6,0.2,0.8,0.8],"confidence":0.9,
                     "beat_role":"supporting"}]
        cues = [2/24,0.5,1.25,2.0]
        rows,frames,peaks,_,schema = specification(subjects,cues,w,24)
        self.assertEqual(peaks,[12,30])
        self.assertEqual(frames,[10,12,14,28,30,32,47])
        data = {"tracks":{}}
        for key,row in rows.items():
            data["tracks"][key] = [
                {"frame":frame,"x":row["start_x"]+(0.002*frame if key=="subject_01" else 0),
                 "y":row["start_y"]+(0.03 if key=="subject_01" and frame in peaks else 0)}
                for frame in frames]
        return w,subjects,cues,data,schema

    def test_semantic_compiler_preserves_subject_roles_anchor_and_padding(self):
        from phase4.semantic_motion import compile_keyframes
        from phase4.motion import SEMANTIC
        w,subjects,cues,data,schema = self.fixture()
        tracks,receipt = compile_keyframes(data,subjects,cues,w,24)
        self.assertEqual(receipt["profile"],SEMANTIC)
        self.assertEqual(receipt["guide_target_frames"],[13,31])
        self.assertNotIn("guide_peak_frames",receipt)
        self.assertEqual(receipt["excluded_boundary_cues"],[2/24,2.0])
        self.assertEqual(len(tracks[0]),w["generated"])
        self.assertEqual(tracks[0][0],tracks[0][1])
        self.assertGreater(tracks[0][13]["y"],tracks[0][11]["y"])
        self.assertGreater(tracks[0][-1]["x"],tracks[0][0]["x"])
        self.assertEqual(tracks[0][-1],tracks[0][w["leading"]+w["count"]-1])
        self.assertTrue(all(p==tracks[1][0] for p in tracks[1]))
        self.assertFalse(receipt["motion_measured"])
        self.assertEqual(schema["properties"]["tracks"]["required"],["subject_01","subject_02"])

    def test_semantic_compiler_rejects_untrusted_plans(self):
        from phase4.semantic_motion import compile_keyframes
        import copy
        w,subjects,cues,data,_ = self.fixture()
        for change in ("missing","out_of_bounds","jump","wrong_frame","static"):
            broken=copy.deepcopy(data)
            points=broken["tracks"]["subject_01"]
            if change=="missing":
                del broken["tracks"]["subject_02"]
            elif change=="out_of_bounds":
                points[0]["x"]=1.01
            elif change=="jump":
                points[1]["x"]=0.99
            elif change=="wrong_frame":
                points[0]["frame"]=False
            else:
                for point in points:
                    point["x"],point["y"]=points[0]["x"],points[0]["y"]
            with self.assertRaises(ValueError,msg=change):
                compile_keyframes(broken,subjects,cues,w,24)

    def test_semantic_profile_connects_actual_seed_and_uses_local_planner(self):
        from phase4.motion import SEMANTIC, BeatTracks, WIDTH, HEIGHT, verify_guided_route
        from phase4.semantic_motion import compile_keyframes
        w,subjects,cues,data,_ = self.fixture()
        planned=compile_keyframes(data,subjects,cues,w,24)
        image=object()
        context={"plan":{"phase4":{"window":w,"fps":24,"motion_cues":cues,
                                   "motion_profile":SEMANTIC}},
                 "asmo":{"subjects":subjects,"positive":"Lead steps forward while partner stays steady."}}
        with patch("phase4.semantic_motion.request_plan",return_value=planned) as local:
            tracks,receipt=BeatTracks().execute(context,w["generated"],WIDTH,HEIGHT,image)
            local.assert_called_once_with(subjects,cues,w,24,context["asmo"]["positive"],image)
        self.assertEqual(json.loads(receipt)["profile"],SEMANTIC)
        self.assertEqual(len(json.loads(tracks)),2)
        g=graph({"fps":24,"attempts":1,"motion_profile":SEMANTIC},Path("run"),2)
        self.assertEqual(g["motion_tracks"]["inputs"]["image"],["18",0])
        self.assertEqual(verify_guided_route(g,"18",SEMANTIC)["guide_route"][-1],"motion_tracks")
        del g["motion_tracks"]["inputs"]["image"]
        with self.assertRaises(ValueError):
            verify_guided_route(g,"18",SEMANTIC)


class InputIntegrityTests(unittest.TestCase):
    def test_mutated_source_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)/"audio.wav"
            audio.write_bytes(b"original")
            hashes = {str(audio):digest(audio)}
            verify_input_hashes(hashes)
            audio.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Original input changed"):
                verify_input_hashes(hashes)

    def test_short_soundtrack_rejected_before_render(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        stream = SimpleNamespace(codec_context=SimpleNamespace(sample_rate=44100))
        container = MagicMock()
        container.streams.audio = [stream]
        container.decode.return_value = [SimpleNamespace(samples=100),SimpleNamespace(samples=50)]
        av = MagicMock()
        av.open.return_value.__enter__.return_value = container
        with patch.dict(sys.modules, {"av":av}):
            validate_audio_length("fixture.wav",44100,150)
            with self.assertRaisesRegex(ValueError,"150 samples available, 151 required"):
                validate_audio_length("fixture.wav",44100,151)
            with self.assertRaisesRegex(ValueError,"sample rate changed"):
                validate_audio_length("fixture.wav",48000,150)
            container.streams.audio = []
            with self.assertRaisesRegex(ValueError,"no audio stream"):
                validate_audio_length("fixture.wav",44100,150)


class MediaTests(unittest.TestCase):
    def test_semantic_local_request_contains_seed_schema_and_unload_policy(self):
        try:
            import torch
            import numpy
            from PIL import Image
        except ImportError as exc:
            self.skipTest(str(exc))
        import base64
        import io
        from unittest.mock import Mock
        from phase4 import semantic_motion as sem
        w,subjects,cues,data,schema = SemanticMotionTests().fixture()
        body=json.dumps({"message":{"content":json.dumps(data)},"done_reason":"stop"}).encode()
        opener=Mock()
        opener.open.return_value=io.BytesIO(body)
        with patch.object(sem.urllib.request,"build_opener",return_value=opener) as build:
            tracks,receipt=sem.request_plan(subjects,cues,w,24,"Lead advances on beat.",torch.zeros(1,16,16,3))
        request=opener.open.call_args.args[0]
        payload=json.loads(request.data)
        self.assertEqual(request.full_url,sem.URL)
        self.assertEqual(payload["model"],"gemma3:4b")
        self.assertEqual(payload["format"],schema)
        self.assertEqual(payload["keep_alive"],0)
        self.assertFalse(payload["stream"])
        self.assertIn("Lead advances on beat.",payload["messages"][0]["content"])
        with Image.open(io.BytesIO(base64.b64decode(payload["messages"][0]["images"][0]))) as im:
            self.assertEqual(im.size,(16,16))
        self.assertIsInstance(build.call_args.args[1],sem.NoRedirect)
        self.assertEqual(build.call_args.args[0].proxies,{})
        self.assertEqual(receipt["planner_model"],"gemma3:4b")
        self.assertEqual(len(tracks),2)
        with self.assertRaisesRegex(ValueError,"must not redirect"):
            sem.NoRedirect().redirect_request()

    def test_resume_and_export(self):
        try:
            import av
            import imageio_ffmpeg
            import numpy as np
            import torch
            from PIL import Image
        except ImportError as exc:
            self.skipTest(str(exc))
        fps,rate = 24,44100
        windows = request_clock(LTX,4,2,fps,rate)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root/"source.wav"
            with wave.open(str(audio),"wb") as out:
                out.setparams((1,2,rate,0,"NONE",""))
                out.writeframes(np.arange(rate*4,dtype="<i2").tobytes())
            config = dict(fps=fps,rate=rate,windows=windows,inputs={"audio":str(audio)},
                          input_hashes={str(audio):digest(audio)})
            for i,w in enumerate(windows):
                directory = root/f"scene_{i+1:03}"
                batch = torch.arange(w["generated"],dtype=torch.float32)[:,None,None,None].expand(-1,32,32,3)/255
                with self.assertRaises(ValueError):
                    trim(batch[:-2],w)
                frames = trim(batch,w)
                with self.assertRaises(ValueError):
                    save_scene(directory,frames,fps,"key",w,{"decision":"retry"},{})
                save_scene(directory,frames,fps,"key",w,{"decision":"accept"},{})
                rows = accepted(root,"key",windows)
                self.assertEqual(len(rows),i+1)
                self.assertEqual(np.asarray(Image.open(directory/"anchor.png"))[0,0,0],w["leading"]+w["count"]-1)
                with av.open(str(directory/"scene.mkv")) as f:
                    pixels = [int(x.to_ndarray(format="rgb24")[0,0,0]) for x in f.decode(video=0)]
                self.assertEqual(pixels,list(range(w["leading"],w["leading"]+w["count"])))
            result = assemble(root,rows,config)
            self.assertEqual((result["frames"],result["samples"]),(96,176400))
            original_export = digest(root/"continuous.mp4")
            with audio.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError,"Original input changed"):
                assemble(root,rows,config)
            self.assertEqual(digest(root/"continuous.mp4"),original_export)
            with self.assertRaises(ValueError):
                accepted(root,"different",windows)
            (root/"scene_001"/"anchor.png").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                accepted(root,"key",windows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
