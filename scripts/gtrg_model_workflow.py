"""Build the GTRG/ASMO model-router editor from the production canvas."""
import copy
import uuid

FAST = "ltxv-2b-0.9.6-distilled-04-25.safetensors"
FAST_DEV = "ltxv-2b-0.9.6-dev-04-25.safetensors"
LTX2 = "ltx-2-19b-distilled.safetensors"
T5 = "t5xxl_fp8_e4m3fn_scaled.safetensors"
GEMMA = "gemma_3_12B_it_fp4_mixed.safetensors"
SIGMAS = "1., 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"


def model_workflow(source, model=FAST):
    """Keep the production coordinator, ASMO and export; replace the render route."""
    if model not in (FAST, FAST_DEV, LTX2):
        raise ValueError("Unsupported GTRG model")
    graph = copy.deepcopy(source)
    removed = {22, 5011, 5012, 5013, 5034, 5062}
    graph["nodes"] = [n for n in graph["nodes"] if n["id"] not in removed]
    nodes = {n["id"]: n for n in graph["nodes"]}

    def configure(ident, kind, inputs, outputs, values, named):
        n = nodes[ident]
        n.update(type=kind, inputs=[{"name": k, "type": t, "link": None} for k, t in inputs],
                 outputs=[{"name": k, "type": t, "links": []} for k, t in outputs],
                 widgets_values=values, widgets_values_named=named,
                 properties={"Node name for S&R": kind})

    joint = model == LTX2
    if joint:
        configure(20, "LTXAVTextEncoderLoader", [], [("CLIP", "CLIP")],
                  [GEMMA, LTX2, "default"],
                  {"text_encoder": GEMMA, "ckpt_name": LTX2, "device": "default"})
        configure(10, "ManualSigmas", [], [("SIGMAS", "SIGMAS")],
                  [SIGMAS], {"sigmas": SIGMAS})
    else:
        configure(20, "CLIPLoader", [], [("CLIP", "CLIP")],
                  [T5, "ltxv", "default"], {"clip_name": T5, "type": "ltxv", "device": "default"})
        steps = 8 if model == FAST else 20
        configure(10, "LTXVScheduler", [("latent", "LATENT")], [("SIGMAS", "SIGMAS")],
                  [steps, 2.05, 0.95, True, 0.1],
                  {"steps": steps, "max_shift": 2.05, "base_shift": 0.95, "stretch": True, "terminal": 0.1})
    nodes[4]["widgets_values"][0] = model
    nodes[4]["widgets_values_named"]["ckpt_name"] = model
    nodes[21]["widgets_values"][0] = LTX2
    nodes[21]["widgets_values_named"]["ckpt_name"] = LTX2
    nodes[9]["widgets_values"][0] = 3.0 if model == FAST_DEV else 1.0
    nodes[9]["widgets_values_named"]["cfg"] = nodes[9]["widgets_values"][0]
    nodes[31]["widgets_values"][0] = model
    nodes[31]["widgets_values_named"]["model"] = model
    nodes[31]["properties"]["gtrg_model_router"] = 1
    for ident in (21, 24, 25, 26):
        nodes[ident]["mode"] = 0 if joint else 2
    for ident, width, height in ((7, 288, 512), (5064, 288, 512), (5065, 288, 512)):
        n = nodes[ident]
        if ident == 7:
            n["widgets_values"][:2] = [width, height]
            n["widgets_values_named"].update(width=width, height=height)
        else:
            n["widgets_values"][1:3] = [width, height]
            n["widgets_values_named"] = dict(zip(
                ("upscale_method", "width", "height", "crop"), n["widgets_values"]))

    # Preserve existing connections by destination port, then replace renderer links.
    original = {n["id"]: n for n in source["nodes"]}
    wires = {}
    for _, src, slot, dst, port, _ in source["links"]:
        if src in nodes and dst in nodes:
            wires[(dst, original[dst]["inputs"][port]["name"])] = (src, slot)
    wires.update({
        (1, "clip"): (20, 0), (2, "clip"): (20, 0),
        (9, "model"): (4, 0), (9, "positive"): (5, 0), (9, "negative"): (5, 1),
        (23, "vae"): (4, 2), (3, "vae"): (4, 2),
        (24, "audio_vae"): (21, 0), (25, "video_latent"): (23, 0),
        (25, "audio_latent"): (24, 0), (26, "av_latent"): (11, 0),
        (11, "latent_image"): (25, 0) if joint else (23, 0),
        (3, "samples"): (26, 0) if joint else (11, 0),
    })
    if not joint:
        wires[(10, "latent")] = (23, 0)
    # Rebuild both link tables together. Reject missing ports instead of guessing.
    for n in nodes.values():
        for p in n.get("inputs", []):
            p["link"] = None
        for p in n.get("outputs", []):
            p["links"] = []
    links = []
    next_link = max(source["last_link_id"], *(l[0] for l in source["links"]))
    for (dst, name), (src, slot) in wires.items():
        ports = nodes[dst].get("inputs", [])
        matches = [i for i, p in enumerate(ports) if p["name"] == name]
        if not matches:
            continue  # A replaced node no longer has this input.
        port = matches[0]
        out, inp = nodes[src]["outputs"][slot], ports[port]
        if out["type"] not in inp["type"].split(","):
            raise ValueError(f"Incompatible GTRG connection {src} to {dst}.{name}")
        next_link += 1
        links.append([next_link, src, slot, dst, port, out["type"]])
        out["links"].append(next_link)
        inp["link"] = next_link
    graph["links"] = links
    graph["last_link_id"] = next_link
    graph["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, str(source["id"]) + "/model-router"))
    graph["revision"] = 0
    return graph
