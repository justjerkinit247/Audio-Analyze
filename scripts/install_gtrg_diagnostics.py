"""Install the additive diagnostics package and an editor workflow without overwriting."""
import argparse
import hashlib
from pathlib import Path
import shutil
import socket
import uuid
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ComfyUI_GTRG_Diagnostics"
WORKFLOW = "GTRG ASMO Final LTX 2.3 Native Local Version 1.4.json"
NEW_NAME = "GTRG ASMO - GTRG 0.14.0-alpha.7 - ASMO 0.6.0-alpha.4.json"
PREVIOUS = {
    "__init__.py": "1785baa3989a885ec803c56ca2172853b76dfc8ea61734efa5be2fc184583db8",
    "web/status.js": "16bc2c6e2f8c5474c2936a752b077d8d88b22dd30ada6cfa1fb055649acb4d9f",
}


def inventory(path):
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


# Exact prior source blobs on main and the rhythmic feature branch.
PREVIOUS_EDITOR_SHA = {
    "771bc90b3d49560b36f98b6237e72f353d16ef93270889b0c4a29c994abbaedf",
    "3e93dbc7be4f0bedcc35535ea3737e38bc0e2b97a635ec1db82e7e22dc4deb05",
    "5b8444690bb1ee7d367f141e98cbbf147182f43d06560d1bf0d73ca163cd6fa9",
}
PREVIOUS_STATUS_SHA = "5b84fa6455076ec8db1f54d4a6f3579099beec3cb27e376d1e2d722cc70418e0"


PREVIOUS_RHYTHMIC_EXPORT = {'__init__.py': 'cefe277db2af971ef22643ac9f8d1804034b3b842c6c769566e0845df0acdcd6', 'web/status.js': '5b84fa6455076ec8db1f54d4a6f3579099beec3cb27e376d1e2d722cc70418e0', 'web/rhythmic.js': 'a6dee1cd9b3f9a1a5c8f79f009a06fa3cd8b9fce9c720f7cea17f70f73fd6873'}


PREVIOUS_RHYTHMIC_AUTO = {'__init__.py': '0ba08d738eeb530378b487827c5071175cc2d5c5cbbb540217b28d1eae240958', 'web/status.js': '5b84fa6455076ec8db1f54d4a6f3579099beec3cb27e376d1e2d722cc70418e0', 'web/rhythmic.js': '55eb47a021e859ff67d165eb05b5719b411c9ed2549993503d30d0d06ec39fd9'}


def _previous(path):
    actual = inventory(path)
    normalized = {name: hashlib.sha256((path/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                  for name in actual}
    return normalized == PREVIOUS_RHYTHMIC_AUTO or normalized == PREVIOUS_RHYTHMIC_EXPORT or normalized == PREVIOUS or (
        normalized.keys() == PREVIOUS.keys() and
        normalized["__init__.py"] in PREVIOUS_EDITOR_SHA
        and normalized["web/status.js"] == PREVIOUS_STATUS_SHA)


def _install_package(comfy, source, dest, upgrade):
    if dest.exists() and inventory(dest) == inventory(source):
        return
    if dest.exists() and (not upgrade or not _previous(dest)):
        raise ValueError(f"Existing diagnostics differ; preserve and reconcile before replacing: {dest}")
    if dest.exists():
        # Prevent the supported local server from continuing with stale imported classes.
        with socket.socket() as sock:
            sock.settimeout(.5)
            if sock.connect_ex(("127.0.0.1",8188)) == 0:
                raise ValueError("Close the idle ComfyUI server before upgrading diagnostics")
    with tempfile.TemporaryDirectory(dir=comfy) as tmp:
        stage = Path(tmp) / PACKAGE
        shutil.copytree(source, stage, ignore=shutil.ignore_patterns("__pycache__"))
        backup = None
        if dest.exists():
            backup = comfy / "user" / "gtrg_node_backups" / (PACKAGE + "-" + uuid.uuid4().hex)
            backup.parent.mkdir(parents=True, exist_ok=True)
            dest.rename(backup)
        try:
            # Copy into final parent rather than moving a restricted temporary
            # directory. On Windows, new files inherit custom_nodes permissions.
            shutil.copytree(stage, dest)
        except OSError:
            if dest.exists():
                shutil.rmtree(dest)
            if backup is not None:
                backup.rename(dest)
            raise
        if backup is not None:
            print(f"Preserved prior diagnostics: {backup}")


def install(portable, repo=ROOT, *, upgrade=False, nodes_only=False):
    comfy = Path(portable).resolve() / "ComfyUI"
    if not (comfy / "main.py").is_file() or not (comfy / "custom_nodes").is_dir():
        raise ValueError("Supply the existing ComfyUI_windows_portable directory")
    source = repo / "comfy/custom_nodes" / PACKAGE
    dest = comfy / "custom_nodes" / PACKAGE
    workflow = repo / "comfy/workflows" / WORKFLOW
    target = comfy / "user/default/workflows" / NEW_NAME
    if not nodes_only and target.exists() and target.read_bytes() != workflow.read_bytes():
        raise ValueError(f"Existing workflow differs; preserve your edits: {target}")
    _install_package(comfy, source, dest, upgrade)
    if nodes_only:
        return dest, None
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open("xb") as out:
            out.write(workflow.read_bytes())
    return dest, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", required=True, type=Path)
    parser.add_argument("--upgrade", action="store_true", help="Only upgrade the exact prior diagnostics package")
    parser.add_argument("--nodes-only", action="store_true", help="Do not install or modify any workflow")
    args = parser.parse_args()
    try:
        package, workflow = install(args.portable, upgrade=args.upgrade, nodes_only=args.nodes_only)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Installed: {package}")
    print(f"Editor workflow: {workflow}" if workflow else "Existing workflow files unchanged.")
    print("No server started or models changed.")
