import test from "node:test";
import assert from "node:assert/strict";
import { models, routeModel } from "../comfy/custom_nodes/ComfyUI_GTRG_Diagnostics/web/model_routes.js";

const schemas = {
    CLIPTextEncode: [["clip", "text"], [], 1],
    VAEDecodeTiled: [["samples", "vae"], [], 1],
    CheckpointLoaderSimple: [[], ["ckpt_name"], 3],
    LTXVConditioning: [["positive", "negative", "frame_rate"], [], 2],
    CFGGuider: [["model", "positive", "negative"], ["cfg"], 1],
    LTXVScheduler: [["latent"], ["steps", "max_shift", "base_shift", "stretch", "terminal"], 1],
    ManualSigmas: [[], ["sigmas"], 1],
    SamplerCustomAdvanced: [["noise", "guider", "sampler", "sigmas", "latent_image"], [], 2],
    CLIPLoader: [[], ["clip_name", "type", "device"], 1],
    LTXAVTextEncoderLoader: [[], ["text_encoder", "ckpt_name", "device"], 1],
    LTXVAudioVAELoader: [[], ["ckpt_name"], 1],
    LTXVImgToVideoInplace: [["vae", "image", "latent"], ["strength"], 1],
    LTXVEmptyLatentAudio: [["audio_vae", "frames_number", "frame_rate"], [], 1],
    LTXVConcatAVLatent: [["video_latent", "audio_latent"], [], 1],
    LTXVSeparateAVLatent: [["av_latent"], [], 2],
};
class Node {
    constructor(type) {
        const [inputs, widgets, outputs] = schemas[type];
        this.type = type;
        this.inputs = inputs.map(name => ({name, link: null}));
        this.widgets = widgets.map(name => ({name}));
        this.outputs = Array.from({length: outputs}, () => ({links: []}));
        this.pos = [0, 0]; this.size = [100, 100];
    }
    connect(slot, target, input) {
        const graph = this.graph;
        const old = target.inputs[input].link;
        if (old != null) graph.removeLink(old);
        const id = ++graph.next;
        const link = {id, origin_id: this.id, origin_slot: slot, target_id: target.id, target_slot: input};
        graph.links[id] = link;
        this.outputs[slot].links.push(id);
        target.inputs[input].link = id;
        return link;
    }
}
class Graph {
    constructor() { this.nodes = {}; this.links = {}; this.next = 0; }
    add(n) { this.nodes[n.id] = n; n.graph = this; }
    getNodeById(id) { return this.nodes[id]; }
    removeLink(id) {
        const l = this.links[id];
        this.nodes[l.origin_id].outputs[l.origin_slot].links =
            this.nodes[l.origin_id].outputs[l.origin_slot].links.filter(x => x !== id);
        this.nodes[l.target_id].inputs[l.target_slot].link = null;
        delete this.links[id];
    }
    remove(n) {
        for (const p of n.inputs) if (p.link != null) this.removeLink(p.link);
        for (const p of n.outputs) for (const id of [...p.links]) this.removeLink(id);
        delete this.nodes[n.id];
    }
}
function setup() {
    const graph = new Graph();
    const types = {1:"CLIPTextEncode", 2:"CLIPTextEncode", 3:"VAEDecodeTiled",
        4:"CheckpointLoaderSimple", 5:"LTXVConditioning", 9:"CFGGuider",
        10:"LTXVScheduler", 11:"SamplerCustomAdvanced", 20:"CLIPLoader",
        21:"LTXVAudioVAELoader", 23:"LTXVImgToVideoInplace", 24:"LTXVEmptyLatentAudio",
        25:"LTXVConcatAVLatent", 26:"LTXVSeparateAVLatent"};
    for (const [id, type] of Object.entries(types)) {
        const n = new Node(type); n.id = Number(id); graph.add(n);
    }
    return {graph, controller: {graph, properties: {gtrg_model_router: 1}}};
}
function inputSource(graph, id, name) {
    const port = graph.nodes[id].inputs.find(p => p.name === name);
    return graph.links[port.link]?.origin_id;
}

test("switches both model families and restores the video-only route", () => {
    const {graph, controller} = setup();
    const create = type => new Node(type);
    routeModel(controller, models.fast, create);
    assert.equal(graph.nodes[20].type, "CLIPLoader");
    assert.equal(inputSource(graph, 11, "latent_image"), 23);
    assert.equal(graph.nodes[24].mode, 2);
    routeModel(controller, models.joint, create);
    assert.equal(graph.nodes[20].type, "LTXAVTextEncoderLoader");
    assert.equal(graph.nodes[10].type, "ManualSigmas");
    assert.equal(inputSource(graph, 11, "latent_image"), 25);
    assert.equal(inputSource(graph, 3, "samples"), 26);
    assert.equal(graph.nodes[24].mode, 0);
    routeModel(controller, models.dev, create);
    assert.equal(graph.nodes[20].type, "CLIPLoader");
    assert.equal(graph.nodes[10].type, "LTXVScheduler");
    assert.equal(inputSource(graph, 11, "latent_image"), 23);
    assert.equal(inputSource(graph, 3, "samples"), 11);
    assert.equal(graph.nodes[9].widgets.find(w => w.name === "cfg").value, 3);
    assert.equal(graph.nodes[10].widgets.find(w => w.name === "steps").value, 20);
});

test("refuses to remove a node connected outside the managed renderer", () => {
    const {graph, controller} = setup();
    graph.nodes[20].connect(0, graph.nodes[3], 1);
    assert.throws(() => routeModel(controller, models.joint, type => new Node(type)), /additional connection/);
    assert.equal(graph.nodes[20].type, "CLIPLoader");
});
