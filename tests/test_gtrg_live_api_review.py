"""Synthetic CPU tests; never represent these fixtures as a live browser export."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gtrg_review_live_api import review, TEMPLATE
from gtrg_integrate_ltx25_canvas import convert


def fixture():
    editor = convert(json.loads(TEMPLATE.read_text(encoding="utf-8")))
    nodes = {n["id"]: n for n in editor["nodes"] if n["id"] != 5070}
    prompt, schema = {}, {}
    for ident, node in nodes.items():
        kind = node["type"]
        prompt[str(ident)] = {
            "class_type": kind,
            "inputs": dict(node.get("widgets_values_named", {})),
        }
        schema.setdefault(kind, {
            "input": {"required": {}, "optional": {}},
            "output": [p["type"] for p in node.get("outputs", [])],
        })
    for _, a, slot, b, port, typ in editor["links"]:
        name = nodes[b]["inputs"][port]["name"]
        prompt[str(b)]["inputs"][name] = [str(a), slot]
        schema[nodes[b]["type"]]["input"]["required"][name] = [typ]
    for ident in ("5068", "5069"):
        prompt[ident]["inputs"]["enabled"] = False
    return prompt, schema


class ReviewTests(unittest.TestCase):
    def test_expected_projection_and_optional_disconnected_node(self):
        prompt, schema = fixture()
        self.assertEqual(review(prompt, schema), [])
        del prompt["5064"]
        self.assertEqual(review({"prompt": prompt}, schema), [])

    def test_rejects_wrong_topology_or_pilot_settings(self):
        original, schema = fixture()
        for ident, port, value in (
            ("31", "inputs", ["15", 0]), ("31", "attempts", 2),
            ("31", "scene_execution", True), ("29", "motion_receipt", ["18", 1]),
            ("21", "vae_name", "wrong"), ("5068", "enabled", True),
            ("5012", "strength", 0), ("18", "unexpected", ["15", 0]),
        ):
            prompt = copy.deepcopy(original)
            prompt[ident]["inputs"][port] = value
            with self.subTest(ident=ident, port=port):
                self.assertTrue(review(prompt, schema))

    def test_rejects_missing_or_extra_nodes_and_registration_mismatch(self):
        prompt, schema = fixture()
        wrong = copy.deepcopy(prompt)
        del wrong["5066"]
        self.assertTrue(review(wrong, schema))
        wrong = copy.deepcopy(prompt)
        wrong["9000"] = {"class_type": "AAOContinuous", "inputs": {}}
        self.assertTrue(review(wrong, schema))
        del schema["AAOBeatTracks"]["input"]["required"]["frames"]
        self.assertTrue(review(prompt, schema))


if __name__ == "__main__":
    unittest.main()
