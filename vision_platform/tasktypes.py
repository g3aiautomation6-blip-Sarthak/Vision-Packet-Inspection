"""Inspection task types: what a recipe asks the vision system to decide, and what that means for annotation,
dataset readiness, evaluation metrics and the inspection verdict.

A task type is declared once here; every service asks the registry instead of assuming bounding-box detection.

  detection       boxes per object; a recipe lists classes with EXPECTED QUANTITIES; verdict = count rules
                  (missing / duplicate / unexpected). Scenarios: pass, missing, duplicate.
  classification  one label per image; a recipe lists classes with an OUTCOME (pass / fail); verdict = the top
                  label's outcome (UNCERTAIN below the recipe's minimum confidence). Scenarios: pass, fail.
  segmentation    declared so recipes / models can name it, but NOT supported: no annotation tool, dataset format
                  or inference adapter is installed for it. Selecting it is refused with that reason.

A new task type is added by registering a TaskType here (annotation layer, dataset export format, verdict
function, scenario names) - and at least one model adapter (vision_platform.adapters) that serves it.
"""
from dataclasses import dataclass, field


class TaskTypeError(ValueError):
    pass


@dataclass(frozen=True)
class TaskType:
    id: str
    label: str
    supported: bool
    annotation: str                     # annotation layer: "boxes" | "image_label" | "masks"
    dataset_format: str                 # export format consumed by trainers: "yolo-detect" | "imagefolder" | ...
    scenarios: tuple                    # verdict scenarios that held-out evidence can cover
    modes: tuple                        # inspection modes: "image", "live", "video_cycle"
    recipe_field: str                   # what each recipe row declares: "expected_qty" | "outcome"
    unsupported_reason: str = ""
    notes: str = ""
    metrics: tuple = field(default=("precision", "recall"))


TASK_TYPES = {}


def register_task_type(t):
    if t.id in TASK_TYPES:
        raise TaskTypeError(f"task type {t.id} is already registered")
    TASK_TYPES[t.id] = t
    return t


register_task_type(TaskType(
    id="detection", label="Object detection (count objects per class)", supported=True, annotation="boxes",
    dataset_format="yolo-detect", scenarios=("pass", "missing", "duplicate"), modes=("image", "live", "video_cycle"),
    recipe_field="expected_qty",
    notes="bounding boxes; recipe = expected quantity per class; live mode uses the POC2 tracking / cycle engine"))
register_task_type(TaskType(
    id="classification", label="Image classification (one label per image)", supported=True,
    annotation="image_label", dataset_format="imagefolder", scenarios=("pass", "fail"), modes=("image",),
    recipe_field="outcome",
    notes="one label per image; recipe = PASS / FAIL outcome per class; no live tracking (image mode only)"))
register_task_type(TaskType(
    id="segmentation", label="Instance segmentation", supported=False, annotation="masks", dataset_format="",
    scenarios=(), modes=(), recipe_field="",
    unsupported_reason="no segmentation annotation tool, dataset format or inference adapter is installed"))

DEFAULT_TASK = "detection"


def get(task_id):
    t = TASK_TYPES.get(task_id or DEFAULT_TASK)
    if t is None:
        raise TaskTypeError(f"unknown task type {task_id!r} (known: {', '.join(sorted(TASK_TYPES))})")
    return t


def require_supported(task_id):
    t = get(task_id)
    if not t.supported:
        raise TaskTypeError(f"task type '{t.id}' is not supported: {t.unsupported_reason}")
    return t


def task_of(obj):
    """Task type id of a recipe revision / dataset version / model record (records created before task types
    existed are detection)."""
    return (obj or {}).get("task_type") or DEFAULT_TASK


def describe():
    return [{"id": t.id, "label": t.label, "supported": t.supported, "annotation": t.annotation,
             "dataset_format": t.dataset_format, "scenarios": list(t.scenarios), "modes": list(t.modes),
             "recipe_field": t.recipe_field, "unsupported_reason": t.unsupported_reason, "notes": t.notes}
            for t in TASK_TYPES.values()]
