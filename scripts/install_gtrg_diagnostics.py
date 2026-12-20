"""Install the additive diagnostics package and an editor workflow without overwriting."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ComfyUI_GTRG_Diagnostics"
WORKFLOW = "GTRG ASMO Final LTX 2.3 Native Local Version 1.4.json"
NEW_NAME = "GTRG ASMO - GTRG 0.14.0-alpha.6 - ASMO 0.6.0-alpha.3.json"


def inventory(path):
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


def install(portable, repo=ROOT):
    comfy = Path(portable).resolve() / "ComfyUI"
    if not (comfy / "main.py").is_file() or not (comfy / "custom_nodes").is_dir():
        raise ValueError("Supply the existing ComfyUI_windows_portable directory")
    source = repo / "comfy/custom_nodes" / PACKAGE
    dest = comfy / "custom_nodes" / PACKAGE
    workflow = repo / "comfy/workflows" / WORKFLOW
    target = comfy / "user/default/workflows" / NEW_NAME
    if dest.exists() and inventory(dest) != inventory(source):
        raise ValueError(f"Existing diagnostics differ; preserve and reconcile before replacing: {dest}")
    if target.exists() and target.read_bytes() != workflow.read_bytes():
        raise ValueError(f"Existing workflow differs; preserve your edits: {target}")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=comfy) as tmp:
            stage = Path(tmp) / PACKAGE
            shutil.copytree(source, stage, ignore=shutil.ignore_patterns("__pycache__"))
            stage.rename(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open("xb") as out:
            out.write(workflow.read_bytes())
    return dest, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", required=True, type=Path)
    args = parser.parse_args()
    try:
        package, workflow = install(args.portable)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Installed: {package}\nEditor workflow: {workflow}\nNo server started or models changed.")
