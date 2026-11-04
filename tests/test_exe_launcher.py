"""Packaged exe: which workspace it opens (run_exe.py). The exe itself is built and checked separately."""
from run_exe import BUNDLED_WORKSPACE, find_workspace


def _workspace(ws):
    (ws / "catalog" / "products").mkdir(parents=True)
    (ws / "catalog" / "products" / "p.json").write_text("{}")
    return ws


def _exe_dir(path):
    path.mkdir(parents=True)
    return path


def test_a_build_inside_the_project_uses_the_live_workspace_not_its_copy(tmp_path):
    live = _workspace(tmp_path / "workspace")
    for sub in ("dist/App", "dist/rebuilt/App", "a/b/c/d/App"):
        exe_dir = _exe_dir(tmp_path / sub)
        _workspace(exe_dir / BUNDLED_WORKSPACE)
        assert find_workspace(exe_dir) == live


def test_a_copied_build_uses_the_workspace_it_carries(tmp_path):
    exe_dir = _exe_dir(tmp_path / "elsewhere" / "App")
    assert find_workspace(_workspace(exe_dir / BUNDLED_WORKSPACE).parent) == exe_dir / BUNDLED_WORKSPACE


def test_an_empty_workspace_of_an_earlier_start_never_hides_the_data(tmp_path):
    exe_dir = _exe_dir(tmp_path / "App")
    (exe_dir / "workspace" / "catalog" / "products").mkdir(parents=True)
    bundled = _workspace(exe_dir / BUNDLED_WORKSPACE)
    assert find_workspace(exe_dir) == bundled


def test_the_nearest_workspace_wins(tmp_path):
    _workspace(tmp_path / "workspace")
    near = _workspace(tmp_path / "site" / "workspace")
    assert find_workspace(_exe_dir(tmp_path / "site" / "App")) == near


def test_without_any_data_it_starts_empty_beside_the_exe_and_says_so(tmp_path, capsys):
    exe_dir = _exe_dir(tmp_path / "App")
    assert find_workspace(exe_dir) == exe_dir / "workspace"
    assert "EMPTY" in capsys.readouterr().out


def test_production_workspace_carries_only_deployed_products(tmp_path):
    import json
    import sys
    from pathlib import Path

    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from production_workspace import MANIFEST, build
    src = tmp_path / "ws"

    def write(rel, data):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(json.dumps(data), encoding="utf-8")
    write("catalog/products/live.json", {"id": "live", "variants": [
        {"id": "a", "inspection_assignment": {"model_id": "m1"}}, {"id": "b"}], "deleted_variants": []})
    write("catalog/products/idle.json", {"id": "idle", "variants": [{"id": "a"}]})
    write("catalog/recipes/live/a/rev_0001.json", {"packets": [{"class_name": "A_live"}]})
    write("catalog/recipes/idle/a/rev_0001.json", {"packets": [{"class_name": "A_idle"}]})
    write("catalog/classes.json", {"classes": [{"name": "A_live"}, {"name": "A_idle"}]})
    write("catalog/packet_types.json", {"packet_types": [{"class_name": "A_live"}, {"class_name": "A_idle"}]})
    write("catalog/requirement_sets.json", {"sets": [{"product_id": "live"}, {"product_id": "idle"}]})
    write("models/m1/model.json", {"classes": ["A_live"]})
    write("models/m1/weights.pt", {"w": 1})
    write("models/m2/model.json", {"classes": ["A_idle"]})
    write("models/registry.json", {"deployed_model_id": "m2", "product_deployments": [
        {"product_id": "live", "model_id": "m1"}, {"product_id": "idle", "model_id": "m2"}]})
    write("datasets/live/a/image.json", {})
    write("inspection_engine/specialists/x/c.pt", {"c": 1})
    write("inspection_engine/specialists/x/report.json", {})
    write("inspection_engine/recordings/r.json", {})
    config = tmp_path / "c.yaml"
    config.write_text("inspection_engine:\n  variant_settings:\n    live/a:\n      recognition:\n        lookalike_classifier:\n"
                      "          mode: correct\n          checkpoint: inspection_engine/specialists/x/c.pt\n", encoding="utf-8")
    out = tmp_path / "out"
    m = build(src, out, config)
    assert m["products"] == {"live": {"a": "m1"}} and m["models"] == ["m1"]
    assert (out / MANIFEST).is_file() and (out / "inspection_engine/specialists/x/c.pt").is_file()
    assert (out / "models/m1/weights.pt").is_file() and not (out / "models/m2").exists()
    for gone in ("datasets", "catalog/recipes/idle", "catalog/products/idle.json", "inspection_engine/recordings"):
        assert not (out / gone).exists()
    prod = json.loads((out / "catalog/products/live.json").read_text(encoding="utf-8"))
    assert [v["id"] for v in prod["variants"]] == ["a"]
    assert [c["name"] for c in json.loads((out / "catalog/classes.json").read_text(encoding="utf-8"))["classes"]] == ["A_live"]
    reg = json.loads((out / "models/registry.json").read_text(encoding="utf-8"))
    assert reg["deployed_model_id"] is None and [d["model_id"] for d in reg["product_deployments"]] == ["m1"]
    with pytest.raises(SystemExit):
        build(src, out, config)                            # never over an existing folder
