import { app } from "../../scripts/app.js";
import { routeModel, models } from "./model_routes.js";

app.registerExtension({
    name: "GTRG.ASMO.ModelRouter",
    nodeCreated(node) {
        if (node.comfyClass !== "AAOContinuous") return;
        const model = node.widgets?.find(w => w.name === "model");
        if (!model) return;
        const previous = model.callback;
        model.callback = function(value, ...args) {
            previous?.call(this, value, ...args);
            if (node.properties?.gtrg_model_router !== 1) return;
            // Wait until ComfyUI has committed the widget value.
            queueMicrotask(() => {
                if (!node.graph || model.value !== value) return;
                try {
                    routeModel(node, value, type => globalThis.LiteGraph?.createNode(type));
                } catch (error) {
                    const checkpoint = node.graph?.getNodeById(4)?.widgets?.find(w => w.name === "ckpt_name");
                    if (checkpoint && Object.values(models).includes(checkpoint.value)) model.value = checkpoint.value;
                    node.setDirtyCanvas?.(true, true);
                    window.alert("GTRG model routing could not switch. " + error.message);
                }
            });
        };
    },
});
