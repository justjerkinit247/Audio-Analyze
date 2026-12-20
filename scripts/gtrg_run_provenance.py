"""Write-once preparation provenance, independent from render/checkpoint schemas."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git(root, *args):
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True,
            timeout=5, check=True,
        )
        return result.stdout.rstrip("\r\n")
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def checkout_identity(root):
    """Never confuse the registry's historical baseline with the actual checkout."""
    root = Path(root).resolve()
    top = _git(root, "rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() != root:
        return {"commit": None, "working_tree_dirty": None}
    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=normal")
    return {
        "commit": commit if commit and re.fullmatch(r"[0-9a-f]{40,64}", commit) else None,
        "working_tree_dirty": bool(status) if status is not None else None,
    }


def read_component_versions(root):
    raw = (Path(root) / "versions.json").read_bytes()
    registry = json.loads(raw)
    if registry.get("schema_version") != 1 or set(registry["components"]) != {"gtrg", "asmo"}:
        raise ValueError("Unsupported component version registry")
    versions = {name: registry["components"][name]["version"] for name in ("gtrg", "asmo")}
    for value in versions.values():
        if not isinstance(value, str) or not re.fullmatch(
            r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-[A-Za-z0-9.-]+)?(?:\+[A-Za-z0-9.-]+)?",
            value,
        ):
            raise ValueError("Invalid declared component version")
    return versions, hashlib.sha256(raw).hexdigest()


def declared_comfy_version(comfy):
    """Read a static version declaration only; do not import ComfyUI or launch GPU work."""
    try:
        tree = ast.parse((Path(comfy) / "comfyui_version.py").read_text(encoding="utf-8"))
    except (OSError, ValueError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        ):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return node.value.value
    return None


def adapter_fingerprints(repo, bridge, profile):
    # Correspond to the source files actually checked by identify_adapter.
    if profile == "recovered_workstation_20261220":
        names = json.loads((Path(repo) / "comfy/phase4/recovered_adapter_manifest.json").read_text(
            encoding="utf-8"))["files"]
    elif profile == "repository_adapter":
        names = ["phase4/" + name for name in (
            "continuation.py", "storage.py", "timeline.py", "motion.py",
            "semantic_motion.py", "native_recipe.json",
        )]
    else:
        raise ValueError("Unknown adapter profile")
    return {name: file_sha256(Path(bridge) / name) for name in sorted(names)}


def capture_preparation(root, run, *, phase, model, parameters, adapter=None,
                        comfy_version=None, artifacts=None):
    """Record preparation, not render execution or proof of efficacy."""
    if phase not in {"cloud_canary_prepared", "local_cpu_preflight_passed"}:
        raise ValueError("Unknown preparation phase")
    versions, registry_hash = read_component_versions(root)
    record = {
        "schema_version": 1,
        "phase": phase,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "declared_component_versions": versions,
        "version_registry_sha256": registry_hash,
        "source_checkout": checkout_identity(root),
        "project_python": platform.python_version(),
        "ltx_model_requested": model,
        "comfyui_declared_version": comfy_version,
        "gemma_model_executed": None,
        "render_submitted_at_capture": False,
        "parameters": parameters,
        "adapter": adapter,
        "artifact_sha256": artifacts or {},
    }
    # Exclusive creation: never rewrite an old run or silently label it as new.
    destination = Path(run) / "preparation_provenance.json"
    serialized = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with destination.open("x", encoding="utf-8") as output:
        output.write(serialized)
    return destination
