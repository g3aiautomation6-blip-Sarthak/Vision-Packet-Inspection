"""One audit of a product's class mapping across every component that turns an index into a packet name:

    training data.yaml  ->  weights' own names  ->  model registry  ->  dataset version  ->  recipe (classes + slot
    labels shown in the UI / CSV)  ->  identity classifier (config.json, registry, class map)

The detector and classifier adapters already refuse weights whose stored names differ from the registry; this report
makes the whole chain visible and fails on any order / name difference. Read-only.

    from vision_platform.services.class_mapping import check
    check(platform, model_id, product_id, variant_id, classifier_id=None) -> {"ok", "problems", "orders"}
"""
import json
from pathlib import Path


def _yaml_names(path):
    import yaml
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    n = d.get("names") or {}
    return [n[i] for i in sorted(n)] if isinstance(n, dict) else list(n)


def check(p, model_id, pid, vid, classifier_id=None, load_weights=True):
    problems, orders = [], {}
    m = p.models.get_model(model_id)
    reg = list(m["classes"])
    orders["model registry"] = reg
    wc = m.get("weights_classes")
    if wc:
        orders["weights (registered names)"] = list(wc)
    lin = m.get("lineage") or m.get("source") or {}
    job = lin.get("training_job_id")
    y = p.training.job_dir(job) / "data" / "data.yaml" if job else None
    if y is not None and y.exists():
        orders["training data.yaml"] = _yaml_names(y)
        if orders["training data.yaml"] != list(wc or reg):
            problems.append(f"training data.yaml order {orders['training data.yaml']} differs from the model's "
                            f"{list(wc or reg)}")
    if load_weights:
        try:
            names = list(getattr(p.model_cache.get(model_id), "names", []) or [])
            orders["detector adapter output"] = names
            if names != reg:
                problems.append(f"detector adapter decodes {names}, registry says {reg}")
        except Exception as e:                       # the adapter refuses mismatching weights itself
            problems.append(f"detector weights do not load with their registered classes: {e}")
    dv = lin.get("dataset_version")
    if dv:
        try:
            vc = list(p.datasets.get_version(int(dv))["classes"])
            orders[f"dataset v{dv}"] = vc
            if vc != list(wc or reg):
                problems.append(f"dataset v{dv} classes {vc} differ from the model's {list(wc or reg)}")
        except Exception as e:
            problems.append(f"dataset v{dv} not readable: {e}")
    rev = p.catalog.active_revision(pid, vid) or p.catalog.latest_revision(pid, vid)
    rc = [x["class_name"] for x in rev["packets"]] if rev else []
    slots = [x.get("slot") for x in rev["packets"]] if rev else []
    orders["recipe classes"], orders["recipe slot labels (UI / CSV)"] = rc, slots
    miss = [c for c in rc if c not in reg]
    if miss:
        problems.append(f"recipe classes not output by the model: {miss}")
    if len(set(slots)) != len(slots):
        problems.append(f"recipe slot labels are not unique: {slots}")
    if classifier_id:
        rec = p.specialists.get(classifier_id)
        rej = rec.get("reject_label")
        cc = [c for c in rec.get("classes") or [] if c != rej]
        orders["classifier registry"] = list(rec.get("classes") or [])
        cfgp = p.specialists.weights_path(classifier_id).with_name("config.json")
        if cfgp.exists():
            orders["classifier config.json"] = list(json.loads(cfgp.read_text(encoding="utf-8"))["classes"])
            if orders["classifier config.json"] != orders["classifier registry"]:
                problems.append("classifier config.json order differs from its registry record")
        cm = [x["class_name"] for x in rec.get("class_map") or [] if not x.get("reject")]
        orders["classifier class map"] = cm
        if cm and cm != cc:
            problems.append(f"classifier class map {cm} differs from its outputs {cc}")
        if set(cc) != set(rc):
            problems.append(f"classifier classes {cc} differ from the recipe classes {rc}")
    return {"ok": not problems, "problems": problems, "orders": orders, "model_id": model_id,
            "classifier_id": classifier_id}
