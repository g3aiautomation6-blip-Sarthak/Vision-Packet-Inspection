"""The workspace a production exe carries: only the products that have a deployed model, with what inspecting them needs
(catalog entries, recipes, deployed model, look-alike classifier). No datasets, other models, recordings or history.

    python tools/production_workspace.py <source workspace> <new folder>

Used by VisionInspectionPlatform.spec. A product without a deployed model is left out.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

MANIFEST = "PRODUCTION_MANIFEST.json"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def deployed_products(source):
    """{product id: {variant id: model id}} of the variants with a deployed model."""
    out = {}
    for f in sorted((source / "catalog" / "products").glob("*.json")):
        p = _read(f)
        models = {v["id"]: (v.get("inspection_assignment") or {}).get("model_id") for v in p.get("variants", [])}
        models = {v: m for v, m in models.items() if m}
        if models:
            out[p["id"]] = models
    return out


def _class_names(source, products):
    names = set()
    for pid, variants in products.items():
        for vid, mid in variants.items():
            names.update(_read(source / "models" / mid / "model.json").get("classes") or [])
            for rev in (source / "catalog" / "recipes" / pid / vid).glob("rev_*.json"):
                names.update(x["class_name"] for x in _read(rev).get("packets", []))
    return names


def _catalog(source, dest, products):
    cat, out = source / "catalog", dest / "catalog"
    names = _class_names(source, products)
    for pid, variants in products.items():
        p = _read(cat / "products" / f"{pid}.json")
        p["variants"] = [v for v in p["variants"] if v["id"] in variants]
        p.pop("deleted_variants", None)
        _write(out / "products" / f"{pid}.json", p)
        for vid in variants:
            shutil.copytree(cat / "recipes" / pid / vid, out / "recipes" / pid / vid)
    classes = _read(cat / "classes.json")
    classes["classes"] = [c for c in classes["classes"] if c["name"] in names]
    _write(out / "classes.json", classes)
    types = _read(cat / "packet_types.json")
    types["packet_types"] = [t for t in types["packet_types"] if t.get("class_name") in names]
    _write(out / "packet_types.json", types)
    sets = _read(cat / "requirement_sets.json")
    sets["sets"] = [s for s in sets["sets"] if s.get("product_id") in products]
    _write(out / "requirement_sets.json", sets)


def _profiles(config, products):
    """inspection_engine.profiles of the bundled variants: every model / classifier the inspection-page dropdown offers."""
    engine = (yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}).get("inspection_engine") or {}
    return [x for pid, variants in products.items() for vid in variants
            for x in ((engine.get("profiles") or {}).get(f"{pid}/{vid}") or [])]


def _models(source, dest, products, config=None):
    src, out = source / "models", dest / "models"
    models = sorted({m for variants in products.values() for m in variants.values()}
                    | {x["model_id"] for x in (_profiles(config, products) if config else [])})
    for m in models:
        shutil.copytree(src / m, out / m)
    if (src / "architectures.json").exists():
        shutil.copy2(src / "architectures.json", out / "architectures.json")
    reg = _read(src / "registry.json")
    _write(out / "registry.json", {
        "deployed_model_id": None, "history": [], "deployed_by_task": {}, "specialist_id": None, "specialist_history": [],
        "product_deployments": [d for d in reg.get("product_deployments", [])
                                if d.get("product_id") in products and d.get("model_id") in models]})
    return models


def _checkpoints(source, dest, products, config):
    """The look-alike classifier of each variant (platform_config.yaml variant_settings), with its report."""
    engine = (yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}).get("inspection_engine") or {}
    settings = engine.get("variant_settings") or {}
    out = []
    for pid, variants in products.items():
        for vid in variants:
            c = ((settings.get(f"{pid}/{vid}") or {}).get("recognition") or {}).get("lookalike_classifier") or {}
            if c.get("mode", "disabled") == "disabled" or not c.get("checkpoint"):
                continue
            rel = Path(c["checkpoint"])
            if not (source / rel).is_file():
                raise SystemExit(f"{pid}/{vid}: its classifier {source / rel} does not exist")
            for f in (rel, rel.with_name("report.json")):
                if (source / f).is_file():
                    (dest / f).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / f, dest / f)
            out.append(rel.as_posix())
    for x in _profiles(config, products):                 # the dropdown's other classifiers (file or ONNX folder)
        rel = Path(x.get("classifier") or "")
        if not x.get("classifier") or rel.as_posix() in out:
            continue
        if (source / rel).is_dir():
            if not (dest / rel).exists():
                shutil.copytree(source / rel, dest / rel)
            out.append((rel / "model.onnx").as_posix())
        elif (source / rel).is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, dest / rel)
            out.append(rel.as_posix())
        else:
            raise SystemExit(f"profile {x['id']}: its classifier {source / rel} does not exist")
    return list(dict.fromkeys(out))


def build(source, dest, config):
    source, dest = Path(source), Path(dest)
    if dest.exists():
        raise SystemExit(f"{dest} already exists")
    products = deployed_products(source)
    if not products:
        raise SystemExit(f"no product in {source} has a deployed model")
    dest.mkdir(parents=True)
    _catalog(source, dest, products)
    models = _models(source, dest, products, config)
    classifiers = _checkpoints(source, dest, products, config)
    ap = source / "inspection_engine" / "active_profiles.json"   # the dropdown choice made on this PC
    if ap.exists():
        shutil.copy2(ap, dest / "inspection_engine" / "active_profiles.json")
    if (source / "settings.json").exists():
        shutil.copy2(source / "settings.json", dest / "settings.json")
    files = [f"models/{m}/weights.pt" for m in models] + classifiers
    for rel in files:
        if _sha256(source / rel) != _sha256(dest / rel):
            raise SystemExit(f"{rel} was not copied correctly")
    manifest = {"products": products, "models": models, "classifiers": classifiers,
                "sha256": {rel: _sha256(dest / rel) for rel in files}}
    _write(dest / MANIFEST, manifest)
    return manifest


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from vision_platform.exit_codes import finish
    if len(sys.argv) != 3:
        sys.exit("usage: production_workspace.py <source workspace> <destination>")
    print(json.dumps(build(sys.argv[1], sys.argv[2], Path(__file__).resolve().parent.parent / "platform_config.yaml"),
                     indent=1))
    sys.exit(finish(Path(sys.argv[2]) / MANIFEST, Path(sys.argv[2]) / "catalog" / "products"))
