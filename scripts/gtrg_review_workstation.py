"""Report local PR 121 reconciliation blockers, without applying or rendering.

Reads only local files, probes the known loopback TCP port, and prints JSON.
Does not import ComfyUI or PyTorch, start services, or load model weights.
"""
import argparse
import json
from pathlib import Path

import install_gtrg_ltx25_canvas as installer


def review(portable, workflow_name=installer.TARGET, root=installer.ROOT):
    portable = Path(portable).resolve()
    if Path(workflow_name).name != workflow_name or not workflow_name.endswith(".json"):
        raise ValueError("Select a saved workflow filename, not a path")
    comfy = portable / "ComfyUI"
    bridge = comfy / "custom_nodes/ComfyUI_AudioAnalyze_RenderBridge"
    workflow = comfy / "user/default/workflows" / workflow_name
    blockers = []
    report = {"scope": "read-only source reconciliation; not install or GPU approval",
              "checks": {}, "blockers": blockers}
    checks = report["checks"]

    checks["comfy_main"] = (comfy / "main.py").is_file()
    checks["embedded_python"] = (portable / "python_embeded/python.exe").is_file()
    for key in ("comfy_main", "embedded_python"):
        if not checks[key]:
            blockers.append(key + " missing")
    try:
        installer.server_closed()
        checks["port_8188"] = "not_listening"
    except ValueError:
        checks["port_8188"] = "listening"
        blockers.append("Local port 8188 is active; finish the queue and close ComfyUI before installer review")
    except OSError:
        checks["port_8188"] = "unknown"
        blockers.append("Could not check local port 8188")

    fingerprints = installer.adapter_inventory(bridge)
    checks["adapter"] = fingerprints
    for name, info in fingerprints.items():
        if info["status"] != "match":
            blockers.append("Adapter " + name + ": " + info["status"])

    try:
        original = (bridge / "phase4/continuation.py").read_bytes()
        patch = (root / "comfy/phase4/ltx25-full-canvas-recovery.patch").read_text(encoding="utf-8")
        result = installer.apply_patch(original, patch)
        checks["in_memory_patch"] = {"status": "match", "sha256": installer.sha(result)}
    except (OSError, ValueError, IndexError, SyntaxError, UnicodeError):
        checks["in_memory_patch"] = {"status": "not_verified"}
        blockers.append("Combined continuation patch cannot be verified against the installed source")

    try:
        old = workflow.read_bytes()
        template = json.loads((root / "comfy/workflows" / installer.TEMPLATE).read_text(encoding="utf-8"))
        converted = json.loads(installer.prepare_workflow(old, template))
        checks["workflow"] = {"status": "convertible", "sha256": installer.sha(old),
                              "nodes": len(converted["nodes"]), "links": len(converted["links"])}
        source = next(n for n in converted["nodes"] if n["id"] == 15)["widgets_values_named"]
        # Report presence, not the private media or workstation paths.
        checks["source_settings_present"] = {
            key: isinstance(source.get(key), str) and bool(source[key].strip())
            for key in ("audio_path", "seed_paths", "lyrics_path", "repo_path", "python_path")
        }
        for key in ("audio_path", "seed_paths", "repo_path", "python_path"):
            if not checks["source_settings_present"][key]:
                blockers.append("Source setting requires local confirmation: " + key)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration):
        checks["workflow"] = {"status": "not_verified"}
        blockers.append("Saved workflow is missing, unknown, or cannot be converted without reconciliation")

    source_package = root / "comfy/custom_nodes" / installer.PACKAGE
    dest_package = comfy / "custom_nodes" / installer.PACKAGE
    try:
        if not (source_package / "__init__.py").is_file():
            status = "missing_review_package"
        elif not dest_package.exists():
            status = "not_installed"
        elif installer.inventory(dest_package) == installer.inventory(source_package):
            status = "matches_review_package"
        elif installer._previous(dest_package):
            status = "recognized_prior_package"
        else:
            status = "unknown"
    except OSError:
        status = "unreadable"
    checks["diagnostics"] = status
    if status in ("missing_review_package", "unknown", "unreadable"):
        blockers.append("Diagnostics package: " + status)

    report["status"] = "blocked" if blockers else "ready_for_installer_dry_run_only"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", required=True, type=Path)
    parser.add_argument("--workflow", default=installer.TARGET)
    args = parser.parse_args()
    try:
        report = review(args.portable, args.workflow)
    except (OSError, ValueError) as exc:
        parser.exit(1, "Review failed: " + str(exc) + "\n")
    print(json.dumps(report, indent=2))
    return 1 if report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
