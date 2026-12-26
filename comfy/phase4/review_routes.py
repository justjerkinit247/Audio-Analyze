"""Local run status, playable previews and explicit, candidate-bound review."""
import asyncio
from pathlib import Path
import re
import threading
from .continuation import ACTIVE, LOCK, coordinate, run_root
from .operator_review import approve_candidate
from .storage import atomic_json, load


def register():
    from server import PromptServer
    from aiohttp import web
    import folder_paths
    server = getattr(PromptServer,"instance",None)
    if server is None or getattr(server,"asmo_review_routes",False):
        return
    server.asmo_review_routes = True

    def root_for(request):
        name = request.match_info["name"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",name):
            raise web.HTTPBadRequest()
        return run_root(Path(folder_paths.get_output_directory())/"ASMO_1_4"/name)

    @server.routes.get("/asmo-phase4/{name}/status")
    async def status(request):
        root = root_for(request)
        path = root/"status.json"
        state = load(path) if path.is_file() else {"state":"ready"}
        previews = [load(p) for p in sorted(root.glob("candidates/scene_*/*/candidate.json"))]
        return web.json_response({**state,"candidates":previews},headers={"Cache-Control":"no-store"})

    @server.routes.post("/asmo-phase4/{name}/review")
    async def review(request):
        root = root_for(request)
        choice = await request.json()
        with LOCK:
            if root in ACTIVE:
                raise web.HTTPConflict(text="Run still executing")
            if not (root/"review_pending.json").exists():
                raise web.HTTPConflict(text="No candidate awaiting review")
            pending = load(root/"review_pending.json")
            if choice.get("sha256")!=pending["sha256"] or choice.get("decision") not in ("approve","reject"):
                raise web.HTTPBadRequest(text="Candidate or decision changed")
            ACTIVE.add(root)
        started = False
        try:
            if choice["decision"]=="reject":
                atomic_json(root/"status.json",{**pending,"state":"operator_rejected"})
                (root/"review_pending.json").unlink()
            else:
                await asyncio.to_thread(approve_candidate,root,Path(pending["summary"]),pending["sha256"])
                (root/"review_pending.json").unlink()
                manifest = load(root/"manifest.json")
                threading.Thread(target=coordinate,args=(root,manifest["config"],manifest["key"],
                                 f"http://127.0.0.1:{server.port}"),daemon=True).start()
                started = True
            return web.json_response({"decision":choice["decision"]})
        finally:
            if not started:
                with LOCK:
                    ACTIVE.discard(root)
