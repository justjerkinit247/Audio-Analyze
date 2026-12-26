"""Read-only review of a real ComfyUI API export for the LTX 2.5 pilot.

No server requests, model loads, writes, or prompt submission. A pass checks
the stated structural and runtime-registration contracts, not GPU readiness.
"""
import argparse
import json
from pathlib import Path

from gtrg_integrate_ltx25_canvas import convert, MODEL, CLIP, VIDEO, AUDIO, PROFILE

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "comfy/workflows/GTRG ASMO Final LTX 2.3 Native Local Version 1.4.json"
TELEMETRY = 5070
# The old image scale node loses its consumer in the converted canvas.
# A frontend may omit this disconnected node, but not any linked node.
OPTIONAL_DISCONNECTED = {5064}


def review(prompt, registered):
    expected = convert(json.loads(TEMPLATE.read_text(encoding="utf-8")))
    nodes = {str(n["id"]): n for n in expected["nodes"] if n["id"] != TELEMETRY}
    if isinstance(prompt, dict) and isinstance(prompt.get("prompt"), dict):
        prompt = prompt["prompt"]
    if not isinstance(prompt, dict) or not isinstance(registered, dict):
        raise ValueError("Expected API prompt and object_info JSON objects")
    errors = []
    optional = {str(i) for i in OPTIONAL_DISCONNECTED}
    required = set(nodes) - optional
    if required - set(prompt):
        errors.append("Missing nodes: " + ", ".join(sorted(required - set(prompt))))
    if set(prompt) - set(nodes):
        errors.append("Unexpected nodes: " + ", ".join(sorted(set(prompt) - set(nodes))))
    expected_links = {}
    for _, origin, slot, target, port, typ in expected["links"]:
        target_id, origin_id = str(target), str(origin)
        name = nodes[target_id]["inputs"][port]["name"]
        expected_links.setdefault(target_id, {})[name] = [origin_id, slot]
        if target_id not in prompt and target_id in optional:
            continue
        for ident, kind in ((origin_id, "output"), (target_id, "input")):
            schema = registered.get(nodes[ident]["type"], {})
            if not isinstance(schema, dict):
                errors.append("Invalid registration: " + ident)
                continue
            if kind == "output":
                out = schema.get("output", [])
                if slot >= len(out) or out[slot] != typ:
                    errors.append(f"{ident}: registered output {slot} is not {typ}")
            else:
                inputs = schema.get("input", {})
                ports = {**inputs.get("required", {}), **inputs.get("optional", {})}
                spec = ports.get(name)
                if not isinstance(spec, (list, tuple)) or not spec or (
                    isinstance(spec[0], str) and spec[0] not in ("*", typ)
                    and typ not in spec[0].split(",")
                ):
                    errors.append(f"{ident}: registered input {name} does not accept {typ}")
    for ident in sorted(set(nodes) & set(prompt)):
        actual = prompt[ident]
        if not isinstance(actual, dict) or not isinstance(actual.get("inputs"), dict):
            errors.append(f"{ident}: invalid API node")
            continue
        kind = nodes[ident]["type"]
        if actual.get("class_type") != kind:
            errors.append(f"{ident}: expected {kind}")
        if kind not in registered:
            errors.append(f"{ident}: {kind} not registered")
        inputs = actual["inputs"]
        links = expected_links.get(ident, {})
        for port, value in links.items():
            if inputs.get(port) != value:
                errors.append(f"{ident}: incorrect link for {port}")
        for port, value in inputs.items():
            if (isinstance(value, list) and len(value) == 2
                    and isinstance(value[0], str) and type(value[1]) is int
                    and port not in links):
                errors.append(f"{ident}: unexpected link for {port}")
    critical = {
        "4": {"unet_name": "distilled/" + MODEL},
        "20": {"clip_name": CLIP, "type": "ltxv"},
        "21": {"vae_name": AUDIO}, "22": {"vae_name": VIDEO},
        "7": {"width": 320, "height": 576, "batch_size": 1},
        "8": {"sampler_name": "euler_ancestral"},
        "31": {"model": MODEL, "duration": 2, "fps": 24, "scenes": 1,
               "attempts": 1, "run_name": "auto", "resume_accepted_from": "",
               "motion_profile": PROFILE},
        "5012": {"strength": .85},
        "5062": {"width": 320, "height": 576},
        "5068": {"enabled": False}, "5069": {"enabled": False},
    }
    for ident, settings in critical.items():
        node = prompt.get(ident, {})
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        if not isinstance(inputs, dict):
            continue
        for key, value in settings.items():
            actual = inputs.get(key)
            if ident == "4" and key == "unet_name" and isinstance(actual, str):
                actual = actual.replace("\\", "/")
            if actual != value or (isinstance(value, bool) and type(actual) is not bool):
                errors.append(f"{ident}: unexpected pilot setting {key}")
    controller = prompt.get("31", {})
    if isinstance(controller, dict) and isinstance(controller.get("inputs"), dict):
        if controller["inputs"].get("scene_execution") not in (None, False):
            errors.append("31: outer coordinator must not be in scene_execution mode")
    return sorted(set(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api_export", type=Path)
    parser.add_argument("object_info", type=Path)
    args = parser.parse_args()
    try:
        prompt, registered = (json.loads(p.read_text(encoding="utf-8-sig"))
                              for p in (args.api_export, args.object_info))
        errors = review(prompt, registered)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.exit(1, f"Review could not complete: {exc}\n")
    if errors:
        parser.exit(1, "REVIEW FAILED\n" + "\n".join(errors) + "\n")
    print("PASS: pilot graph, critical settings and linked registered ports. "
          "No GPU, render, or installation approval implied.")


if __name__ == "__main__":
    main()
