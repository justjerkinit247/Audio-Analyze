"""Guarded local installation of the integrated LTX 2.5 pilot. No render."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import tempfile
import uuid

from gtrg_integrate_ltx25_canvas import convert
from install_gtrg_diagnostics import PACKAGE, _previous, inventory

ROOT=Path(__file__).resolve().parents[1]
TEMPLATE="GTRG ASMO Final LTX 2.3 Native Local Version 1.4.json"
TARGET="GTRG Unified Production - Integration 20261220-061835.json"
ORIGINAL="38643bac76127895a7207fa490c047da16930947cbcd682fb4f65441c87b32de"
PATCHED="98b087aac1390133848aacb696c459b96288a6d9c9c044852c04558de272e1df"
HASHES={
    "phase4/continuation.py":"5ec76a933d9e53e6f95a7698c9eb4b4e2805bbca51561ac5f4055c44f08d8977",
    "phase4/timeline.py":"66825ac35a21ebc2134cce7bbef4ee6d26d30cd77435aa26d95b33cea46b93d7",
    "phase4/motion.py":"cfc0738a323ad1cee1aaef4cf1c52e4f3e9c7b15bf3437119f15751da9bda0ec",
    "phase4/operator_review.py":"2c577eadf7ade3b2a386294eb796180071c67a826ffe437ee6869c42f1cd11ad",
    "phase4/production_modes.py":"2d268fe5e1254c91639860cf04df180882e03938a1f1abd9b764a45151cd28ab",
    "phase4/review_routes.py":"313704276f8398403dd662463acb4ee01233b275cbfbf7e37bf1a76e4b9122a9",
    "phase4/semantic_motion.py":"3f62ebcab9d1df79aaf33e999a75cabce681fb568fe148fb5bb583a15210d1cd",
    "phase4/storage.py":"aad6ae6ed56d59620972e0b97b907a579c57853d50b1c2e77a81a9c859a4587c",
    "phase4/native_recipe.json":"c0ca16fdacb4ba4816d0d8b480ea2d3e22042625120bfdd3a8aea1b4294f128a",
    "asmo_loop.py":"75bcc291a48258d666f63428b71bf769a357c066720fb3843a4772582760155d",
    "nodes.py":"4b702a8fd9e2366201309a512b1c7e4bfdf21b25aa78501a0ae1974658d813a4",
    "pipeline_worker.py":"a0c312122f7c1871b967c40e632bdd9d8e1892a43361c0d7e0bab7b8616bdea7",
}

def sha(data): return hashlib.sha256(data).hexdigest()


def adapter_inventory(bridge):
    """Read-only exact recovered-source inventory; report every discrepancy."""
    results = {}
    for name, expected in HASHES.items():
        path = bridge / name
        try:
            actual = sha(path.read_bytes())
        except FileNotFoundError:
            results[name] = {"status": "missing", "expected": expected}
            continue
        except OSError:
            results[name] = {"status": "unreadable", "expected": expected}
            continue
        status = "match" if actual == expected else "mismatch"
        if name == "phase4/continuation.py" and actual == PATCHED:
            status = "already_patched"
        results[name] = {"status": status, "expected": expected, "actual": actual}
    expected_phase = {name for name in HASHES if name.startswith("phase4/")}
    for path in (bridge / "phase4").glob("*"):
        if path.is_file() and path.suffix in (".py", ".json"):
            name = path.relative_to(bridge).as_posix()
            if name not in expected_phase:
                results[name] = {"status": "unexpected"}
    return results

def apply_patch(source, patch):
    if sha(source)!=HASHES["phase4/continuation.py"]:
        raise ValueError("Unknown continuation source")
    lines=source.decode().splitlines(keepends=True)
    out=[]; cursor=0
    for line in patch.splitlines(keepends=True)[2:]:
        if line.startswith("@@"):
            start=int(re.match(r"@@ -(\d+)",line)[1])-1
            if not cursor<=start<=len(lines): raise ValueError("Patch range mismatch")
            out.extend(lines[cursor:start]); cursor=start
        elif line[0] in " -":
            if lines[cursor]!=line[1:]: raise ValueError("Patch context mismatch")
            if line[0]==" ": out.append(lines[cursor])
            cursor+=1
        elif line[0]=="+": out.append(line[1:])
        else: raise ValueError("Unexpected patch line")
    result="".join(out+lines[cursor:]).encode()
    if sha(result)!=PATCHED: raise ValueError("Patch result mismatch")
    compile(result,"continuation.py","exec")
    return result

def prepare_workflow(old, template):
    old_doc=json.loads(old.decode("utf-8-sig"))
    # Exact recovered workflow or same restored structural graph. Unknown edits
    # are not overwritten; the user can choose an audited recovery copy.
    if sha(old)==ORIGINAL:
        restored=copy.deepcopy(template)
        old_nodes={n["id"]:n for n in old_doc["nodes"]}
        target={n["id"]:n for n in restored["nodes"]}
        for ident in (15,12):
            target[ident]["widgets_values"]=copy.deepcopy(old_nodes[ident]["widgets_values"])
            target[ident]["widgets_values_named"]=copy.deepcopy(old_nodes[ident]["widgets_values_named"])
        # Keep identity of the existing saved workflow.
        restored["id"]=old_doc["id"]
    else:
        def signature(doc):
            return sorted((n["id"],n["type"]) for n in doc["nodes"]),sorted(doc["links"])
        if signature(old_doc)!=signature(template):
            raise ValueError("Workflow differs from the audited current canvas; no overwrite")
        # Preserve current paths and controls, but require the exact audited
        # topology. The converter enforces selected pilot settings.
        restored=old_doc
    result=convert(restored)
    result["revision"]=max(old_doc.get("revision",0),result.get("revision",0))+1
    return (json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode()

def server_closed():
    with socket.socket() as sock:
        sock.settimeout(.5)
        if sock.connect_ex(("127.0.0.1",8188))==0:
            raise ValueError("Close idle ComfyUI completely before installing")

def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(data)
    try: os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def install(portable, workflow_name=TARGET, *, apply=False, root=ROOT):
    comfy=Path(portable).resolve()/"ComfyUI"
    if not (comfy/"main.py").is_file(): raise ValueError("ComfyUI not found")
    if Path(workflow_name).name!=workflow_name or not workflow_name.endswith(".json"):
        raise ValueError("Select an existing workflow filename only")
    bridge=comfy/"custom_nodes/ComfyUI_AudioAnalyze_RenderBridge"
    workflow=comfy/"user/default/workflows"/workflow_name
    adapter=bridge/"phase4/continuation.py"
    server_closed()
    differences = [name + " (" + item["status"] + ")"
                   for name, item in adapter_inventory(bridge).items()
                   if item["status"] != "match"]
    if differences:
        raise ValueError("Unrecognized installed adapter file(s): " + ", ".join(differences))
    original=adapter.read_bytes()
    old=workflow.read_bytes()
    updated=apply_patch(original,(root/"comfy/phase4/ltx25-full-canvas-recovery.patch").read_text())
    converted=prepare_workflow(old,json.loads((root/"comfy/workflows"/TEMPLATE).read_text()))
    source=root/"comfy/custom_nodes"/PACKAGE
    dest=comfy/"custom_nodes"/PACKAGE
    same=dest.exists() and inventory(dest)==inventory(source)
    if dest.exists() and not same and not _previous(dest):
        raise ValueError("Installed diagnostics package differs; reconcile before replacing")
    if not (source/"__init__.py").is_file(): raise ValueError("Missing diagnostics package")
    print("Verified recovered adapter and existing workflow:",workflow)
    print("Prepared 41 nodes, 67 connections, 2-second single-attempt LTX 2.5 pilot.")
    if not apply:
        print("Dry run only; no files modified.")
        return
    backup=comfy/"user/gtrg_node_backups"/("ltx25-integration-"+uuid.uuid4().hex)
    backup.mkdir(parents=True)
    (backup/"continuation.py").write_bytes(original)
    (backup/workflow.name).write_bytes(old)
    if dest.exists() and not same:
        shutil.copytree(dest,backup/PACKAGE)
    print("Backup:",backup)
    # Stage diagnostics outside custom_nodes to avoid accidental double registration.
    server_closed()
    with tempfile.TemporaryDirectory(dir=comfy) as tmp:
        stage=Path(tmp)/PACKAGE
        previous=Path(tmp)/"previous"
        if not same: shutil.copytree(source,stage,ignore=shutil.ignore_patterns("__pycache__"))
        moved=False; replaced=False; adapter_written=False; workflow_written=False
        if adapter.read_bytes()!=original or workflow.read_bytes()!=old:
            raise ValueError("Files changed during preparation")
        try:
            if not same:
                if dest.exists(): dest.rename(previous); moved=True
                # A same-volume rename can retain the staging directory ACL.
                # Create the package under custom_nodes so it inherits that ACL.
                replaced=True
                shutil.copytree(stage,dest)
            atomic_write(adapter,updated); adapter_written=True
            atomic_write(workflow,converted); workflow_written=True
        except BaseException:
            if adapter_written: atomic_write(adapter,original)
            if workflow_written: atomic_write(workflow,old)
            if replaced and dest.exists(): shutil.rmtree(dest)
            if moved: previous.rename(dest)
            raise
    print("Installed and backed up the existing workflow in place.")
    print("No render submitted. Restart ComfyUI and validate the live graph before Run.")
    return backup

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable",required=True,type=Path)
    parser.add_argument("--workflow",default=TARGET)
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    try: install(args.portable,args.workflow,apply=args.apply)
    except (OSError,ValueError) as exc: parser.error(str(exc))
