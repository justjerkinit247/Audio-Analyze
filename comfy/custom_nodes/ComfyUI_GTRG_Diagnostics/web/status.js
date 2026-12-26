import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const types = new Set(["GTRGDependencyGate", "GTRGRunStatus", "ASMOBodyMotionObserver", "ASMOCumulativeEvaluator"]);
const terminal = new Set(["complete", "complete_draft", "failed", "review_required"]);
app.registerExtension({
    name: "GTRG.Diagnostics.Status",
    nodeCreated(node) {
        if (!types.has(node.comfyClass)) return;
        const display = document.createElement("textarea");
        display.readOnly = true;
        display.style.cssText = "width:100%;height:100%;resize:none;box-sizing:border-box;";
        display.value = "Waiting for execution.";
        node.addDOMWidget("diagnostic", "gtrg_diagnostic", display, {serialize: false});
        const previous = node.onExecuted;
        let timer, generation = 0;
        node.onExecuted = function(output) {
            previous?.call(this, output);
            clearTimeout(timer);
            const current = ++generation;
            display.value = (output.text || []).join("\n");
            const run = output.gtrg_run?.[0];
            if (!run) return;
            const deadline = Date.now() + 4 * 60 * 60 * 1000;
            const poll = async () => {
                if (generation !== current || !node.graph || Date.now() > deadline) return;
                try {
                    const response = await api.fetchApi("/gtrg/diagnostics/status?run=" + encodeURIComponent(run));
                    if (!response.ok) throw new Error("Status unavailable");
                    const status = await response.json();
                    if (generation !== current || !node.graph) return;
                    display.value = status.text;
                    if (terminal.has(status.state) && (!status.observation_state || ["complete", "failed", "stopped", "timed_out"].includes(status.observation_state))) return;
                } catch {
                    display.value = "Run status temporarily unavailable.";
                }
                if (generation === current && node.graph) timer = setTimeout(poll, 3000);
            };
            timer = setTimeout(poll, 1000);
        };
        const removed = node.onRemoved;
        node.onRemoved = function() {
            generation++;
            clearTimeout(timer);
            removed?.call(this);
        };
    },
});
