def test_rhythmic_workflow_preserves_production_graph():
    import copy
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("installer", root/"scripts/install_gtrg_diagnostics.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    original = json.loads((root/"comfy/workflows"/installer.WORKFLOW).read_text(encoding="utf-8"))
    pristine = copy.deepcopy(original)
    result = installer.rhythmic_workflow(original)
    assert original == pristine
    assert result["links"][:len(original["links"])] == original["links"]
    assert len(result["nodes"]) == len(original["nodes"])+2
    assert len(result["links"]) == len(original["links"])+4
    by_id = {n["id"]: n for n in result["nodes"]}
    old_ids = {n["id"] for n in original["nodes"]}
    assert all(link[3] not in old_ids for link in result["links"][len(original["links"]):])
    for link_id,src,out,dst,slot,kind in result["links"]:
        assert link_id in by_id[src]["outputs"][out]["links"]
        assert by_id[dst]["inputs"][slot]["link"] == link_id
        assert by_id[src]["outputs"][out]["type"] == kind
        assert kind in by_id[dst]["inputs"][slot]["type"].split(",")
    editor = next(n for n in result["nodes"] if n["type"] == "GTRGRhythmicEditor")
    exporter = next(n for n in result["nodes"] if n["type"] == "GTRGRhythmicExport")
    assert not editor["widgets_values_named"]["enabled"]
    assert not exporter["widgets_values_named"]["enabled"]
    assert editor["widgets_values_named"]["performance_accents"]
    assert editor["inputs"][13]["name"] == "run"
    assert result == installer.rhythmic_workflow(original)


def test_install_rhythmic_without_overwriting(tmp_path):
    import importlib.util
    from pathlib import Path
    import pytest

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("installer", root/"scripts/install_gtrg_diagnostics.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    comfy = tmp_path/"ComfyUI"
    (comfy/"custom_nodes").mkdir(parents=True)
    (comfy/"main.py").touch()
    import json
    versions = json.loads((root/"versions.json").read_text(encoding="utf-8"))["components"]
    prefix = f"GTRG ASMO - GTRG {versions['gtrg']['version']} - ASMO {versions['asmo']['version']}"
    legacy = comfy/"user/default/workflows/GTRG ASMO - Rhythmic Editorial.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("existing user workflow")
    _, normal = installer.install(tmp_path)
    assert normal.name == prefix + ".json"
    before = normal.read_bytes()
    _, rhythmic = installer.install(tmp_path, rhythmic=True)
    assert rhythmic.name == installer.RHYTHMIC_NAME == prefix + " - Rhythmic Editorial.json"
    assert legacy.read_text() == "existing user workflow"
    assert normal.read_bytes() == before
    assert installer.install(tmp_path, rhythmic=True)[1] == rhythmic
    rhythmic.write_text("user edit")
    with pytest.raises(ValueError, match="Existing workflow differs"):
        installer.install(tmp_path, rhythmic=True)
    assert rhythmic.read_text() == "user edit"

