"""Train one identity-classifier CANDIDATE on a crop dataset and wait for it (foreground; for background jobs use the
UI / API). Experimental when the crop dataset shares capture sessions between splits.

    python tools/train_classifier_candidate.py <crop_dataset_id> '<params json>' [name]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv):
    import os
    os.chdir(ROOT)
    from vision_platform.core import Platform
    p = Platform()
    p.verification.training = p.training
    cid, params = argv[0], json.loads(argv[1])
    j = p.verification.start_training(cid, params, argv[2] if len(argv) > 2 else None, experimental=True)
    print("job", j["id"], flush=True)
    while True:
        j = p.training.refresh(j["id"])
        if j["status"] not in ("queued", "running"):
            break
        time.sleep(10)
    print(json.dumps({k: j.get(k) for k in ("id", "status", "result_model_id", "error")}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
