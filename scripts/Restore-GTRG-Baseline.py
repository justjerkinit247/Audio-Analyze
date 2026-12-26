"""Capture a previous FAST graph without rendering or changing the source run.

Production baselines require a completed, machine-accepted source. Failed or draft
runs can be preserved only as visual-draft baselines with their failure recorded.
"""

from __future__ import annotations

import argparse
import ast
import copy
import datetime
import json
import sys
from pathlib import Path


HOME = Path.home()
COMFY = HOME / "Downloads/ComfyUI-Setup/ComfyUI_windows_portable/ComfyUI"
FAST = "ltxv-2b-0.9.6-distilled-04-25.safetensors"
FAST_ENCODER = "t5xxl_fp8_e4m3fn_scaled.safetensors"
PILOT = "Motion-Pilot-fce4462ac165"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def receipt_quality(path: Path) -> str:
    data = read(path)
    quality = data.get("quality_status")
    if quality in ("draft", "machine_accepted"):
        return quality
    return "draft"


def candidates(root: Path, pilot: str, kind: str):
    reference = root / pilot / "manifest.json"
    cutoff = reference.stat().st_mtime if reference.is_file() else float("inf")
    pilot_audio = (
        read(reference).get("config", {}).get("inputs", {}).get("audio")
        if reference.is_file()
        else None
    )
    rows = []
    for run in root.iterdir():
        manifest_path = run / "manifest.json"
        editor_path = run / "editor-workflow.json"
        status_path = run / "status.json"
        if (
            not run.is_dir()
            or run.name == pilot
            or not manifest_path.is_file()
            or manifest_path.stat().st_mtime >= cutoff
        ):
            continue
        try:
            config = read(manifest_path)["config"]
            status = read(status_path) if status_path.is_file() else {"state": "missing"}
            if config.get("model") != FAST or not config.get("canvas"):
                continue
            completed = sorted(run.glob("scene_*/accepted.json"))
            if not completed:
                continue
            qualities = [receipt_quality(path) for path in completed]
            machine_verified = bool(qualities) and all(
                quality == "machine_accepted" for quality in qualities
            )
            production_eligible = (
                status.get("state") == "complete"
                and status.get("quality_status") == "machine_accepted"
                and machine_verified
            )
            if kind == "production" and not production_eligible:
                continue
            audio = config.get("inputs", {}).get("audio", "")
            guided = any(
                node["class_type"] == "ASMODynamicRGBGuide"
                for node in config["canvas"].values()
            )
            video = status.get("export", {}).get("path") or str(
                next(iter(run.glob("continuous*.mp4")), run / "scene_001/scene.mkv")
            )
            rows.append(
                {
                    "run": run,
                    "config": config,
                    "status": status,
                    "video": video,
                    "stamp": max(path.stat().st_mtime for path in completed),
                    "editor": editor_path if editor_path.is_file() else None,
                    "guide": guided,
                    "same_audio": bool(
                        audio
                        and pilot_audio
                        and audio.casefold() == pilot_audio.casefold()
                    ),
                    "qualities": qualities,
                    "machine_verified": machine_verified,
                    "production_eligible": production_eligible,
                }
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"[SKIP] {run.name}: {error}")
    rows.sort(key=lambda row: row["stamp"], reverse=True)
    return rows


def validators(comfy: Path):
    folder = comfy / "custom_nodes/ComfyUI_AudioAnalyze_RenderBridge/phase4"
    path = folder / "continuation.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    names = {"capture_canvas", "fast_render_size"}
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in functions} != names:
        raise ValueError("Installed Phase 4 validator missing")
    namespace = {
        "load": read,
        "HERE": folder,
        "copy": copy,
        "FAST": FAST,
        "FAST_ENCODER": FAST_ENCODER,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["capture_canvas"], namespace["fast_render_size"]


def prepare_api(row, capture, render_size, kind: str):
    graph = copy.deepcopy(row["config"]["canvas"])
    controller_ids = [
        key for key, node in graph.items() if node["class_type"] == "AAOContinuous"
    ]
    if len(controller_ids) != 1:
        raise ValueError("Expected one production controller")
    controller = controller_ids[0]
    settings = graph[controller]["inputs"]
    if settings.get("scene_execution"):
        raise ValueError("Manifest contains an internal child job")
    if settings.get("motion_profile", "prompt_only") != "prompt_only":
        raise ValueError("FAST does not support automatic IC-LoRA profiles")
    previous = copy.deepcopy(settings)
    settings.update(
        run_name=("auto:Production-Baseline" if kind == "production" else "auto:Visual-Draft"),
        resume_accepted_from="",
        motion_profile="prompt_only",
    )
    canvas = capture(graph, controller, FAST)
    if canvas != graph:
        raise ValueError("Manifest contains nodes outside recorded production route")
    return graph, controller, previous, render_size(canvas)


def link_ends(row):
    if isinstance(row, list) and len(row) == 6:
        return row
    if isinstance(row, dict):
        return [row[key] for key in ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")]
    raise ValueError("Unknown editor link format")


def editor_copy(editor, graph, controller, previous):
    editor = copy.deepcopy(editor)
    nodes = {str(node["id"]): node for node in editor["nodes"]}
    if set(graph) != set(nodes):
        raise ValueError("Saved editor nodes differ from the recorded connected manifest")
    links = {row[0]: row for row in map(link_ends, editor["links"])}
    for key, actual in graph.items():
        node = nodes[key]
        if node["type"] != actual["class_type"] or node.get("mode", 0) != 0:
            raise ValueError("Saved editor node differs: " + key)
        ports = {port["name"]: (index, port) for index, port in enumerate(node.get("inputs", []))}
        linked = {
            name
            for name, value in actual["inputs"].items()
            if isinstance(value, list)
            and len(value) == 2
            and isinstance(value[0], str)
            and isinstance(value[1], int)
        }
        for name in linked:
            source, slot = actual["inputs"][name]
            index, port = ports[name]
            row = links.get(port.get("link"))
            if not row or (str(row[1]), row[2], str(row[3]), row[4]) != (
                source,
                slot,
                key,
                index,
            ):
                raise ValueError("Saved editor link differs: " + node["type"] + "." + name)
        values = node.get("widgets_values_named", {})
        widgets = node.get("widgets_values") or []
        for name, value in actual["inputs"].items():
            if name in linked:
                continue
            if name not in values:
                if key == controller and name == "resume_accepted_from" and value == "":
                    continue
                raise ValueError("Cannot prove editor widget equals captured value: " + node["type"] + "." + name)
            index = list(values).index(name)
            if index >= len(widgets) or widgets[index] != values[name]:
                raise ValueError("Editor widget serialization differs: " + node["type"] + "." + name)
            if key == controller and name in ("run_name", "resume_accepted_from", "motion_profile"):
                values[name] = value
                widgets[index] = value
            elif values[name] != value:
                raise ValueError("Editor widget differs from actual execution: " + node["type"] + "." + name)
    return editor


def describe(row, number: int):
    config = row["config"]
    stamp = datetime.datetime.fromtimestamp(row["stamp"]).strftime("%Y-%m-%d %H:%M:%S")
    audio = Path(config.get("inputs", {}).get("audio", "")).name
    state = row["status"].get("state", "missing")
    quality = ",".join(row["qualities"])
    eligibility = "production" if row["production_eligible"] else "visual-draft only"
    print(
        f"[{number}] {row['run'].name} | {stamp} | state={state} | "
        f"scene_quality={quality} | {eligibility} | CPU guide={'YES' if row['guide'] else 'NO'} | "
        f"{'same audio' if row['same_audio'] else 'other audio'}\n    {audio}\n    {row['video']}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=COMFY / "output/ASMO_1_4")
    parser.add_argument("--pilot", default=PILOT)
    parser.add_argument("--kind", choices=("production", "visual"), default="production")
    parser.add_argument("--run", help="Exact previous run directory name")
    parser.add_argument("--list", action="store_true", help="List eligible runs without writing")
    parser.add_argument("--destination", type=Path, default=HOME / "Documents/GTRG-Baselines")
    arguments = parser.parse_args()

    rows = candidates(arguments.root, arguments.pilot, arguments.kind)
    if not rows:
        raise ValueError(
            "No eligible source found. Production requires a complete machine-accepted run. "
            "Use --kind visual only to preserve a clearly labeled draft clip."
        )
    for number, row in enumerate(rows, 1):
        describe(row, number)
    if arguments.list:
        return
    if arguments.run:
        selected = next((row for row in rows if row["run"].name == arguments.run), None)
        if selected is None:
            raise ValueError("Requested prior run is not eligible for this baseline kind")
    else:
        choice = input("Enter the source number, or Q to cancel: ").strip()
        if choice.lower() == "q":
            print("[CANCELLED] No files changed.")
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(rows):
            raise ValueError("Invalid selection")
        selected = rows[int(choice) - 1]

    capture, render_size = validators(COMFY)
    graph, controller, previous, resolution = prepare_api(
        selected, capture, render_size, arguments.kind
    )
    canvas = None
    if selected["editor"]:
        try:
            canvas = editor_copy(read(selected["editor"]), graph, controller, previous)
        except (KeyError, ValueError, TypeError, IndexError) as error:
            print("[NOTE] Exact saved editor cannot be proven:", error)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = arguments.destination / stamp
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "GTRG-Baseline-API.json", graph)
    if canvas is not None:
        write(folder / "GTRG-Baseline.json", canvas)

    source_status = selected["status"]
    write(
        folder / "RESTORE-RECEIPT.json",
        {
            "baseline_kind": "production" if arguments.kind == "production" else "visual_draft",
            "source": str(selected["run"]),
            "source_state": source_status.get("state", "missing"),
            "source_error": source_status.get("error"),
            "source_scene_quality_statuses": selected["qualities"],
            "machine_verified": selected["machine_verified"],
            "video": selected["video"],
            "cpu_guide": selected["guide"],
            "resolution": resolution,
            "controller": graph[controller]["inputs"],
            "editor_graph_verified": canvas is not None,
            "editor_graph_verified_meaning": (
                "The saved editor graph matches the captured API graph. This does not independently certify visual quality."
            ),
        },
    )
    print("[DONE] Baseline captured without rendering:", folder)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("[STOP]", error, file=sys.stderr)
        sys.exit(1)
