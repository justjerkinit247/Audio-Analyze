"""Structural checks for restored editor and read-only recovered-source patch review.

Set GTRG_RECOVERED_ADAPTER to the already audited RenderBridge directory to
exercise the real captured function. No Comfy execution or adapter writes.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT/"comfy/workflows/GTRG ASMO Final LTX 2.3 Native Local Version 1.4.json"
PATCH = ROOT/"comfy/phase4/full-canvas-readiness-recovery.patch"
ORIGINAL = "5ec76a933d9e53e6f95a7698c9eb4b4e2805bbca51561ac5f4055c44f08d8977"
PROPOSED = "2bfdd78da0fb4a1f575701134c117f16db38e4451a0215eca81ee186ed2e3fce"
RECIPE = "c0ca16fdacb4ba4816d0d8b480ea2d3e22042625120bfdd3a8aea1b4294f128a"
MODEL = "ltx-2.3-22b-dev-fp8.safetensors"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def graph_hash(value):
    return digest(json.dumps(sorted(value), separators=(",",":")).encode())


def workflow():
    return json.loads(WORKFLOW.read_text(encoding="utf-8"))


def projection(document):
    """Structure only: not a substitute for the live frontend API export."""
    links = {l[0]: l for l in document["links"]}
    prompt = {}
    ui_only = {"details", "run_status", "ASMO measured motion, learning and retry decision",
               "Exact positive and negative sent to LTX", "control_after_generate"}
    for n in document["nodes"]:
        if n["type"] == "GTRG/ASMO Live Production Telemetry":
            continue
        inputs = {k:v for k,v in n.get("widgets_values_named",{}).items() if k not in ui_only}
        for port in n.get("inputs",[]):
            if port.get("link") is not None:
                link = links[port["link"]]
                inputs[port["name"]] = [str(link[1]),link[2]]
        prompt[str(n["id"])] = {"class_type":n["type"],"inputs":inputs}
    return prompt


def apply_proposal(source):
    """Apply exactly the reviewed one-hunk patch to an in-memory string."""
    if digest(source) != ORIGINAL:
        raise ValueError("Unexpected recovered continuation source")
    lines = PATCH.read_text(encoding="utf-8").splitlines(keepends=True)[3:]
    before = "".join(line[1:] for line in lines if line[0] in " -")
    after = "".join(line[1:] for line in lines if line[0] in " +")
    original = source.decode("utf-8")
    if original.count(before) != 1:
        raise ValueError("Ambiguous recovery patch")
    candidate = original.replace(before,after,1)
    if digest(candidate.encode("utf-8")) != PROPOSED:
        raise ValueError("Proposed source hash mismatch")
    return candidate


def capture_only(source, recipe):
    """Execute only the exact audited capture function, not module initialization."""
    node = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="capture_canvas")
    scope = dict(copy=copy, HERE=recipe.parent, load=lambda path:json.loads(path.read_text(encoding="utf-8")),
                 FAST="unused-in-native-23-test", FAST_ENCODER="unused-in-native-23-test")
    exec(compile(ast.Module(body=[node],type_ignores=[]),"<audited capture function>","exec"),scope)
    return scope["capture_canvas"]


class RestoredGraphTests(unittest.TestCase):
    def test_preserved_original_node_and_link_fingerprints(self):
        d=workflow()
        original_nodes=[(n["id"],n["type"]) for n in d["nodes"] if n["id"]<=5065]
        self.assertEqual(len(original_nodes),36)
        self.assertEqual(graph_hash(original_nodes),"f356d8bf41d98830cb4a6351bcf20cd19d6c4078141448071ca9078ad8bb1aec")
        original_links=[list(l) for l in d["links"] if l[0]<=116]
        for link in original_links:
            if link[0]==93:
                self.assertEqual(link,[93,15,0,5066,0,"AAO_CONFIG"])
                link[3]=31
        self.assertEqual(len(original_links),62)
        self.assertEqual(graph_hash(original_links),"c7dd0427675f851ce3beff4d8a799a843091a25edc5d027e55bd8df38ecbe887")
        self.assertEqual(len(d["nodes"]),41)
        self.assertEqual(len(d["links"]),67)

    def test_link_consistency_and_unique_operator(self):
        d=workflow()
        nodes={n["id"]:n for n in d["nodes"]}
        self.assertEqual(len(nodes),len(d["nodes"]))
        self.assertEqual(len({l[0] for l in d["links"]}),len(d["links"]))
        for ident,a,s,b,p,typ in d["links"]:
            out=nodes[a]["outputs"][s]
            port=nodes[b]["inputs"][p]
            self.assertIn(ident,out["links"])
            self.assertEqual(port["link"],ident)
            self.assertEqual(out["type"],typ)
            self.assertIn(typ,port["type"].split(","))
        controller=[n for n in d["nodes"] if n["type"]=="AAOContinuous"]
        self.assertEqual(len(controller),1)
        self.assertEqual(controller[0]["widgets_values_named"]["run_name"],"auto")
        self.assertEqual(controller[0]["widgets_values_named"]["attempts"],1)
        self.assertEqual(controller[0]["widgets_values_named"]["resume_accepted_from"],"")
        self.assertEqual(nodes[5068]["widgets_values"][0],False)
        self.assertEqual(nodes[5069]["widgets_values"][0],False)


@unittest.skipUnless(os.environ.get("GTRG_RECOVERED_ADAPTER"),"Exact recovered workstation source not provided")
class CaptureProposalTests(unittest.TestCase):
    def setUp(self):
        path=Path(os.environ["GTRG_RECOVERED_ADAPTER"])/"phase4"
        self.recipe=path/"native_recipe.json"
        self.assertEqual(digest(self.recipe.read_bytes()),RECIPE)
        self.original=(path/"continuation.py").read_bytes()
        self.assertEqual(digest(self.original),ORIGINAL)
        self.capture=capture_only(self.original.decode("utf-8"),self.recipe)
        self.proposed=capture_only(apply_proposal(self.original),self.recipe)
        self.prompt=projection(workflow())

    def test_exact_original_child_graph_preserved(self):
        prompt=self.prompt
        saved=copy.deepcopy(prompt)
        with self.assertRaisesRegex(ValueError,"Unsupported node.*GTRGDependencyGate"):
            self.capture(prompt,"31",MODEL)
        unwrapped=copy.deepcopy(prompt)
        unwrapped["31"]["inputs"]["inputs"]=["15",0]
        expected=self.capture(unwrapped,"31",MODEL)
        self.assertEqual(len(expected),36)
        self.assertEqual(self.proposed(prompt,"31",MODEL),expected)
        self.assertEqual(prompt,saved)
        self.assertEqual(prompt["31"]["inputs"]["inputs"],["5066",0])
        self.assertNotIn("5066",expected)
        self.assertEqual(self.capture(unwrapped,"31",MODEL),self.proposed(unwrapped,"31",MODEL))

    def test_invalid_gate_and_mismatched_source_are_rejected(self):
        for change in ("gate_output","gate_input","window","extra"):
            p=copy.deepcopy(self.prompt)
            if change=="gate_output": p["31"]["inputs"]["inputs"]=["5066",1]
            if change=="gate_input": p["5066"]["inputs"]["inputs"]=["5066",0]
            if change=="window": p["27"]["inputs"]["inputs"]=["5066",0]
            if change=="extra": p["5066"]["inputs"]["extra"]=True
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,"Readiness gate"):
                self.proposed(p,"31",MODEL)

    def test_unknown_source_is_not_patched(self):
        with self.assertRaisesRegex(ValueError,"Unexpected"):
            apply_proposal(self.original+b"\n")
