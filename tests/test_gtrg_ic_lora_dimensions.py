"""CPU-only regression for the captured production IC-LoRA child."""
import copy
import json
import struct
from types import SimpleNamespace

import pytest

from test_gtrg_model_selection import c, projection, workflow


def captured():
    prompt = projection(workflow())
    # The editor projection omits unnamed widget values; use actual saved
    # positional ImageScale and track-draw widgets for this regression.
    for node in workflow()["nodes"]:
        if node["type"] == "ImageScale":
            method, width, height, crop = node["widgets_values"]
            prompt[str(node["id"])]["inputs"].update(
                upscale_method=method, width=width, height=height, crop=crop)
        elif node["type"] == "LTXVDrawTracks":
            _, width, height = node["widgets_values"]
            prompt[str(node["id"])]["inputs"].update(width=width, height=height)
    return c.capture_selected_canvas(prompt, "31", c.LTX)


def header(tmp_path, factor=2):
    path = tmp_path / "guide.safetensors"
    data = json.dumps({"__metadata__": {"reference_downscale_factor": str(factor)}}).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data)
    return SimpleNamespace(get_full_path=lambda folder, name: str(path))


def test_reported_latent_failure_is_repaired_before_submission(tmp_path):
    child = captured()
    assert child["7"]["inputs"]["width"] == 288
    export = copy.deepcopy(child["5065"])
    c.prepare_ic_lora_canvas(child, header(tmp_path))
    for ident in ("7", "5064", "5034"):
        args = child[ident]["inputs"]
        assert (args["width"], args["height"]) == (320, 576)
    assert child["5065"] == export
    assert child["28"]["inputs"]["images"] == ["5065", 0]
    before = copy.deepcopy(child)
    c.prepare_ic_lora_canvas(child, header(tmp_path))
    assert child == before


def test_invalid_metadata_or_output_rejected(tmp_path):
    child = captured()
    before = copy.deepcopy(child)
    with pytest.raises(ValueError, match="reference_downscale_factor"):
        c.prepare_ic_lora_canvas(child, header(tmp_path, 3))
    assert child == before
    child["5065"]["inputs"]["width"] = [ "unresolved", 0 ]
    with pytest.raises(ValueError, match="fixed positive dimensions"):
        c.prepare_ic_lora_canvas(child, header(tmp_path))


def test_prompt_only_graph_untouched():
    child = {"7": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": 288, "height": 512}}}
    before = copy.deepcopy(child)
    c.prepare_ic_lora_canvas(child, None)
    assert child == before
