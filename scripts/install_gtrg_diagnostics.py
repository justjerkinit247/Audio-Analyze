"""Install the additive diagnostics package and an editor workflow without overwriting."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket
import uuid
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ComfyUI_GTRG_Diagnostics"
WORKFLOW = "GTRG ASMO Final LTX 2.3 Native Local Version 1.4.json"
PREVIOUS = {
    "__init__.py": "1785baa3989a885ec803c56ca2172853b76dfc8ea61734efa5be2fc184583db8",
    "web/status.js": "16bc2c6e2f8c5474c2936a752b077d8d88b22dd30ada6cfa1fb055649acb4d9f",
}


def workflow_name(repo, *, rhythmic=False, routed=False):
    """Label new installations from the canonical component registry."""
    components = json.loads((Path(repo) / "versions.json").read_text(encoding="utf-8"))["components"]
    gtrg, asmo = (components[name]["version"] for name in ("gtrg", "asmo"))
    suffix = " - LTX Video and LTX-2" if routed else " - Rhythmic Editorial" if rhythmic else ""
    return f"GTRG ASMO - GTRG {gtrg} - ASMO {asmo}{suffix}.json"


NEW_NAME = workflow_name(ROOT)
RHYTHMIC_NAME = workflow_name(ROOT, rhythmic=True)


def rhythmic_workflow(source):
    """Extend only the outer editor graph; never modify the native child recipe."""
    import copy
    import json
    graph = copy.deepcopy(source)
    nodes = graph["nodes"]
    links = graph["links"]

    def one(kind):
        found = [n for n in nodes if n["type"] == kind]
        if len(found) != 1:
            raise ValueError(f"Expected one {kind} in the canonical editor")
        return found[0]

    inputs = one("AAOInputs")
    status = one("GTRGRunStatus")
    if any(n["type"] in {"GTRGRhythmicEditor", "GTRGRhythmicExport"} for n in nodes):
        raise ValueError("Canonical editor already has rhythmic nodes")
    if not any(port["name"] == "status_path" and port["link"] is not None for port in status["inputs"]):
        raise ValueError("Run status is not linked to generation")
    next_id = max(graph["last_node_id"], *(n["id"] for n in nodes))
    next_link = max(graph["last_link_id"], *(l[0] for l in links))
    order = max(n.get("order", 0) for n in nodes)
    x = max(n["pos"][0] + n["size"][0] for n in nodes) + 180
    y = status["pos"][1]

    def node(kind, title, position, size, ports, widgets, output):
        nonlocal next_id, order
        next_id += 1
        order += 1
        values = {name: value for name, _, value in widgets}
        ins = [{"name": name, "type": typ, "link": None} for name, typ in ports]
        ins += [{"name": name, "type": typ, "link": None, "widget": {"name": name}}
                for name, typ, _ in widgets]
        n = {"id": next_id, "type": kind, "title": title, "pos": position,
             "size": size, "flags": {}, "order": order, "mode": 0,
             "inputs": ins, "outputs": [{"name": output, "type": "STRING", "links": []}],
             "properties": {"Node name for S&R": kind},
             "widgets_values": list(values.values()), "widgets_values_named": values}
        nodes.append(n)
        return n

    editor = node("GTRGRhythmicEditor", "GTRG | Rhythmic Editor", [x,y], [440,680],
                  [("inputs","AAO_CONFIG")],
                  [("enabled","BOOLEAN",False), ("base_clip_json","STRING",""),
                   ("overlays_json","STRING","[]"), ("markers_path","STRING",""),
                   ("duration","FLOAT",10.0), ("fps","INT",24), ("audio_start","FLOAT",0.0),
                   ("overlay_seconds","FLOAT",1.0), ("fade_seconds","FLOAT",0.25),
                   ("accent_frames","INT",1), ("sensitivity","FLOAT",0.35),
                   ("black_flashes","BOOLEAN",False), ("performance_accents","BOOLEAN",True),
                   ("accent_seconds","FLOAT",0.5), ("include_beat_grid","BOOLEAN",True)],
                  "editorial_plan")
    # Widget and link slots follow INPUT_TYPES order, including the optional run port.
    editor["inputs"].insert(13, {"name":"run","type":"GTRG_RUN","link":None})
    export = node("GTRGRhythmicExport", "GTRG | Rhythmic Export (CPU)", [x+490,y],
                  [440,450], [("inputs","AAO_CONFIG"),("editorial_plan","STRING")],
                  [("enabled","BOOLEAN",False)], "video_path")

    def wire(src, output, dst, port):
        nonlocal next_link
        slot = next(i for i,p in enumerate(dst["inputs"]) if p["name"] == port)
        source_port = src["outputs"][output]
        target_port = dst["inputs"][slot]
        if target_port["link"] is not None or source_port["type"] != target_port["type"]:
            raise ValueError("Invalid rhythmic editor wiring")
        next_link += 1
        links.append([next_link,src["id"],output,dst["id"],slot,source_port["type"]])
        source_port["links"] = list(source_port.get("links") or []) + [next_link]
        target_port["link"] = next_link

    wire(inputs,0,editor,"inputs")
    wire(status,0,editor,"run")
    wire(inputs,0,export,"inputs")
    wire(editor,0,export,"editorial_plan")
    graph["last_node_id"] = next_id
    graph["last_link_id"] = next_link
    graph["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, str(source["id"]) + "/rhythmic-editorial"))
    graph["revision"] = 0
    group_ids = [g.get("id",0) for g in graph.get("groups",[])]
    graph.setdefault("groups",[]).append({"id":max(group_ids,default=0)+1,
        "title":"Rhythmic editorial - enable both nodes for automatic export",
        "bounding":[x-30,y-65,990,780],"color":"#69599b","font_size":24,"flags":{}})
    return graph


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
PREVIOUS_MODEL_ROUTER = {
    "__init__.py": "67991944ced19db7bb011ea0514863d1d856240f89b77e461f43b79738059d1b",
    "web/rhythmic.js": "55eb47a021e859ff67d165eb05b5719b411c9ed2549993503d30d0d06ec39fd9",
    "web/status.js": "5b84fa6455076ec8db1f54d4a6f3579099beec3cb27e376d1e2d722cc70418e0",
}



# Exact preceding package, allowing an in-place, backed-up frontend upgrade.
PREVIOUS_CONTINUOUS_ROUTER = {
    "__init__.py": "67991944ced19db7bb011ea0514863d1d856240f89b77e461f43b79738059d1b",
    "web/status.js": "5b84fa6455076ec8db1f54d4a6f3579099beec3cb27e376d1e2d722cc70418e0",
    "web/rhythmic.js": "55eb47a021e859ff67d165eb05b5719b411c9ed2549993503d30d0d06ec39fd9",
    "web/model_routes.js": "0140df6ed38618d3d2b8663c785aa1e269a80938d7f010274040d9cbb39dedb5",
    "web/model_router.js": "dd1296e1140cf29b0f7a02ab8ed0790c47d1c0a47a91d06ad749ce9f3b5b707b",
}


def _previous(path):
    actual = inventory(path)
    normalized = {name: hashlib.sha256((path/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                  for name in actual}
    return normalized == PREVIOUS_CONTINUOUS_ROUTER or normalized == PREVIOUS_MODEL_ROUTER or normalized == PREVIOUS_RHYTHMIC_AUTO or normalized == PREVIOUS_RHYTHMIC_EXPORT or normalized == PREVIOUS or (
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


def install(portable, repo=ROOT, *, upgrade=False, nodes_only=False, rhythmic=False, routed=False):
    if sum((nodes_only, rhythmic, routed)) > 1:
        raise ValueError("Choose one workflow installation mode")
    comfy = Path(portable).resolve() / "ComfyUI"
    if not (comfy / "main.py").is_file() or not (comfy / "custom_nodes").is_dir():
        raise ValueError("Supply the existing ComfyUI_windows_portable directory")
    source = repo / "comfy/custom_nodes" / PACKAGE
    dest = comfy / "custom_nodes" / PACKAGE
    workflow = repo / "comfy/workflows" / WORKFLOW
    target = comfy / "user/default/workflows" / workflow_name(repo, rhythmic=rhythmic, routed=routed)
    if routed:
        from gtrg_model_workflow import model_workflow
        graph = rhythmic_workflow(model_workflow(json.loads(workflow.read_text(encoding="utf-8-sig"))))
    elif rhythmic:
        graph = rhythmic_workflow(json.loads(workflow.read_text(encoding="utf-8-sig")))
    payload = ((json.dumps(graph, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
               if routed or rhythmic else workflow.read_bytes() if not nodes_only else b"")
    if not nodes_only and target.exists() and target.read_bytes() != payload:
        raise ValueError(f"Existing workflow differs; preserve your edits: {target}")
    _install_package(comfy, source, dest, upgrade)
    if nodes_only:
        return dest, None
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open("xb") as out:
            out.write(payload)
    return dest, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", required=True, type=Path)
    parser.add_argument("--upgrade", action="store_true", help="Only upgrade the exact prior diagnostics package")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--nodes-only", action="store_true", help="Do not install or modify any workflow")
    options.add_argument("--rhythmic-workflow", action="store_true", help="Install the additive rhythmic editorial canvas")
    options.add_argument("--model-router-workflow", action="store_true",
                         help="Install the GTRG/ASMO LTX Video and LTX-2 selector with rhythmic editing")
    args = parser.parse_args()
    try:
        package, workflow = install(args.portable, upgrade=args.upgrade, nodes_only=args.nodes_only,
                                    rhythmic=args.rhythmic_workflow, routed=args.model_router_workflow)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Installed: {package}")
    print(f"Editor workflow: {workflow}" if workflow else "Existing workflow files unchanged.")
    print("No server started or models changed.")
