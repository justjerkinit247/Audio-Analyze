import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const source = (await readFile(new URL("../comfy/custom_nodes/ComfyUI_GTRG_Diagnostics/web/model_router.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', 'const app = { registerExtension() {} };')
    .replace('import { routeModel, models } from "./model_routes.js";', 'const routeModel = () => {}; const models = {};');
const { setAutomaticPath } = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));

test("automatic routing disconnects and restores the same output path", () => {
    const source = { connect(slot, node, index) {
        assert.equal(slot, 0);
        assert.equal(index, 1);
        node.inputs[index].link = 94;
        return {};
    }};
    const node = {
        inputs: [{ name: "inputs", link: 117 }, { name: "output_path", link: 94 }],
        properties: {},
        graph: { links: { 94: { origin_id: 30, origin_slot: 0 } }, getNodeById: id => id === 30 ? source : null },
        disconnectInput(index) { this.inputs[index].link = null; }
    };
    setAutomaticPath(node, true);
    assert.equal(node.inputs[1].link, null);
    assert.equal(node.inputs[0].link, 117);
    setAutomaticPath(node, false);
    assert.equal(node.inputs[1].link, 94);
    assert.equal(node.properties.gtrg_auto_output_source, undefined);
});

test("selects the unique local automatic route for a legacy filename", async () => {
    const { automaticChoice } = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));
    assert.equal(automaticChoice("ltx.safetensors", ["auto::checkpoints::folder/ltx.safetensors"]),
        "auto::checkpoints::folder/ltx.safetensors");
    assert.equal(automaticChoice("ltx.safetensors", ["auto::checkpoints::a/ltx.safetensors",
        "auto::checkpoints::b/ltx.safetensors"]), "ltx.safetensors");
});
