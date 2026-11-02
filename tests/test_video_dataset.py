"""Production-video dataset support: augmentation group weights keep earlier augmentation sets reproducible (identity
unchanged when unused) and give a weighted set its own identity."""
from types import SimpleNamespace

from vision_platform.services.augment import AugmentService


def test_group_weights_only_change_the_set_identity_when_used():
    svc = SimpleNamespace()
    base = {"multiplier": 12, "target_variants": 3500, "preset": "station", "hflip": False, "seed": 0,
            "class_weights": {"P3_kw": 1.75}}
    v = {"version": 34}
    a = AugmentService.set_id(svc, v, base)
    assert AugmentService.set_id(svc, v, {**base, "group_weights": {}}) == a          # unused: identical identity
    b = AugmentService.set_id(svc, v, {**base, "group_weights": {"video:": 4.0}})
    c = AugmentService.set_id(svc, v, {**base, "group_weights": {"video:": 2.0}})
    assert len({a, b, c}) == 3 and all(x.startswith("aug_v0034_") for x in (a, b, c))
