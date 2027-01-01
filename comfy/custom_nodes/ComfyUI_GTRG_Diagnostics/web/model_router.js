import { app } from "../../scripts/app.js";
import { routeModel, models } from "./model_routes.js";

const automatic = value => value === "auto" || (typeof value === "string" && value.startsWith("auto::"));

export function automaticChoice(value, choices) {
    if (typeof value !== "string" || !/\.(safetensors|gguf)$/i.test(value) || !Array.isArray(choices)) return value;
    const basename = path => path.replaceAll("\\", "/").split("/").at(-1).toLowerCase();
    const matches = choices.filter(item => typeof item === "string"
        && /^auto::(checkpoints|diffusion_models)::/.test(item)
        && basename(item.split("::").slice(2).join("::")) === basename(value));
    return matches.length === 1 ? matches[0] : value;
}

// The existing canvas remains in place. The automatic renderer owns the
// child graph, so temporarily disconnect the legacy render path.
export function setAutomaticPath(node, enabled) {
    const index = node.inputs?.findIndex(p => p.name === "output_path") ?? -1;
    if (index < 0 || !node.graph) return;
    const port = node.inputs[index];
    const graph = node.graph;
    if (enabled && port.link != null) {
        const link = graph.links?.[port.link] ?? graph.links?.get?.(port.link);
        if (!link) throw new Error("Cannot identify the existing output path");
        node.properties ||= {};
        node.properties.gtrg_auto_output_source = [link.origin_id, link.origin_slot];
        node.disconnectInput(index);
    } else if (!enabled && port.link == null && node.properties?.gtrg_auto_output_source) {
        const [id, slot] = node.properties.gtrg_auto_output_source;
        const source = graph.getNodeById(id);
        if (!source || !source.connect(slot, node, index))
            throw new Error("Cannot restore the original output path");
        delete node.properties.gtrg_auto_output_source;
    }
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "GTRG.ASMO.ModelRouter",
    nodeCreated(node) {
        if (node.comfyClass !== "AAOContinuous") return;
        const model = node.widgets?.find(w => w.name === "model");
        if (!model) return;
        const previous = model.callback;
        model.callback = function(value, ...args) {
            previous?.call(this, value, ...args);
            queueMicrotask(() => {
                if (!node.graph || model.value !== value) return;
                try {
                    const motion = node.widgets?.find(w => w.name === "motion_profile");
                    const selected = !motion || motion.value === "prompt_only"
                        ? automaticChoice(value, model.options?.values) : value;
                    if (selected !== value) model.value = selected;
                    setAutomaticPath(node, automatic(selected));
                    if (automatic(selected) || node.properties?.gtrg_model_router !== 1) return;
                    routeModel(node, selected, type => globalThis.LiteGraph?.createNode(type));
                } catch (error) {
                    const checkpoint = node.graph?.getNodeById(4)?.widgets?.find(w => w.name === "ckpt_name");
                    if (checkpoint && Object.values(models).includes(checkpoint.value)) model.value = checkpoint.value;
                    node.setDirtyCanvas?.(true, true);
                    window.alert("GTRG model routing could not switch. " + error.message);
                }
            });
        };
        const configured = node.onConfigure;
        node.onConfigure = function(...args) {
            const result = configured?.apply(this, args);
            queueMicrotask(() => {
                if (node.graph && automatic(model.value)) setAutomaticPath(node, true);
            });
            return result;
        };
    },
});
