export const models = {
    fast: "ltxv-2b-0.9.6-distilled-04-25.safetensors",
    dev: "ltxv-2b-0.9.6-dev-04-25.safetensors",
    joint: "ltx-2-19b-distilled.safetensors",
};
const t5 = "t5xxl_fp8_e4m3fn_scaled.safetensors";
const gemma = "gemma_3_12B_it_fp4_mixed.safetensors";
const sigmas = "1., 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0";

function widget(node, name, value) {
    const item = node.widgets?.find(w => w.name === name);
    if (!item) throw new Error(`Missing ${node.type} widget ${name}`);
    if (arguments.length === 3) item.value = value;
    return item.value;
}

function port(node, name) {
    const index = node.inputs?.findIndex(p => p.name === name) ?? -1;
    if (index < 0) throw new Error(`Missing ${node.type} input ${name}`);
    return index;
}

// Only the generated GTRG canvas owns these node IDs. Refuse to replace a
// renderer node with additional user connections.
function checkReplacement(graph, node, allowedTargets, allowedSources) {
    for (const input of node.inputs || []) {
        if (input.link == null) continue;
        const link = graph.links?.[input.link] ?? graph.links?.get?.(input.link);
        if (!link || !allowedSources.includes(link.origin_id))
            throw new Error(`${node.type} has an additional connection. Preserve it before switching.`);
    }
    for (const output of node.outputs || []) {
        for (const id of output.links || []) {
            const link = graph.links?.[id] ?? graph.links?.get?.(id);
            if (!link || !allowedTargets.includes(link.target_id))
                throw new Error(`${node.type} has an additional connection. Preserve it before switching.`);
        }
    }
}

export function routeModel(controller, model, createNode) {
    if (controller.properties?.gtrg_model_router !== 1) return;
    if (!Object.values(models).includes(model)) throw new Error("Unsupported GTRG model");
    const graph = controller.graph;
    if (!graph) throw new Error("GTRG canvas is not loaded");
    const expected = {
        1: ["CLIPTextEncode"], 2: ["CLIPTextEncode"], 3: ["VAEDecodeTiled"],
        4: ["CheckpointLoaderSimple"], 5: ["LTXVConditioning"],
        9: ["CFGGuider"], 10: ["LTXVScheduler", "ManualSigmas"],
        11: ["SamplerCustomAdvanced"], 20: ["CLIPLoader", "LTXAVTextEncoderLoader"],
        21: ["LTXVAudioVAELoader"], 23: ["LTXVImgToVideoInplace"],
        24: ["LTXVEmptyLatentAudio"], 25: ["LTXVConcatAVLatent"], 26: ["LTXVSeparateAVLatent"],
    };
    const nodes = {};
    for (const [id, types] of Object.entries(expected)) {
        const n = graph.getNodeById(Number(id));
        if (!n || !types.includes(n.type)) throw new Error("GTRG model canvas has changed");
        nodes[id] = n;
    }
    const joint = model === models.joint;
    const encoderType = joint ? "LTXAVTextEncoderLoader" : "CLIPLoader";
    const schedulerType = joint ? "ManualSigmas" : "LTXVScheduler";
    const replacements = {};
    for (const [id, type, targets, sources] of [[20, encoderType, [1, 2], []], [10, schedulerType, [11], [23]]]) {
        if (nodes[id].type === type) continue;
        checkReplacement(graph, nodes[id], targets, sources);
        const replacement = createNode(type);
        if (!replacement) throw new Error(`ComfyUI node unavailable: ${type}`);
        replacements[id] = replacement;
    }
    // Verify destination ports before editing the graph.
    for (const [id, names] of Object.entries({
        1: ["clip"], 2: ["clip"], 3: ["samples", "vae"], 9: ["model", "positive", "negative"],
        11: ["latent_image", "sigmas"], 23: ["vae"], 24: ["audio_vae"],
        25: ["video_latent", "audio_latent"], 26: ["av_latent"],
    })) for (const name of names) port(nodes[id], name);
    const encoder = replacements[20] || nodes[20];
    const scheduler = replacements[10] || nodes[10];
    widget(nodes[4], "ckpt_name");
    widget(nodes[21], "ckpt_name");
    widget(nodes[9], "cfg");
    for (const name of joint ? ["text_encoder", "ckpt_name", "device"] : ["clip_name", "type"])
        widget(encoder, name);
    for (const name of joint ? ["sigmas"] : ["steps", "max_shift", "base_shift", "stretch", "terminal"])
        widget(scheduler, name);
    if (!joint) port(scheduler, "latent");
    for (const [id, replacement] of Object.entries(replacements)) {
        const old = nodes[id];
        replacement.id = old.id;
        replacement.pos = Array.from(old.pos);
        replacement.size = Array.from(old.size);
        graph.remove(old);
        graph.add(replacement);
        nodes[id] = replacement;
    }
    widget(nodes[4], "ckpt_name", model);
    widget(nodes[21], "ckpt_name", models.joint);
    widget(nodes[9], "cfg", model === models.dev ? 3 : 1);
    if (joint) {
        widget(nodes[20], "text_encoder", gemma);
        widget(nodes[20], "ckpt_name", model);
        widget(nodes[20], "device", "default");
        widget(nodes[10], "sigmas", sigmas);
    } else {
        widget(nodes[20], "clip_name", t5);
        widget(nodes[20], "type", "ltxv");
        const scheduler = nodes[10];
        widget(scheduler, "steps", model === models.fast ? 8 : 20);
        widget(scheduler, "max_shift", 2.05);
        widget(scheduler, "base_shift", 0.95);
        widget(scheduler, "stretch", true);
        widget(scheduler, "terminal", 0.1);
        port(scheduler, "latent");
    }
    const connect = (from, slot, to, name) => {
        const index = port(nodes[to], name);
        const link = nodes[from].connect(slot, nodes[to], index);
        if (!link) throw new Error(`Could not connect ${from} to ${to}.${name}`);
    };
    for (const [from, slot, to, name] of [
        [20, 0, 1, "clip"], [20, 0, 2, "clip"],
        [4, 0, 9, "model"], [5, 0, 9, "positive"], [5, 1, 9, "negative"],
        [4, 2, 23, "vae"], [4, 2, 3, "vae"], [10, 0, 11, "sigmas"],
        [21, 0, 24, "audio_vae"], [23, 0, 25, "video_latent"],
        [24, 0, 25, "audio_latent"], [11, 0, 26, "av_latent"],
        [joint ? 25 : 23, 0, 11, "latent_image"], [joint ? 26 : 11, 0, 3, "samples"],
    ]) connect(from, slot, to, name);
    if (!joint) connect(23, 0, 10, "latent");
    for (const id of [21, 24, 25, 26]) nodes[id].mode = joint ? 0 : 2;
    graph.setDirtyCanvas?.(true, true);
}
