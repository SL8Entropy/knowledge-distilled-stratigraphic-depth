"""Train and score the paper model.

    python run.py teacher --data data/train --seed 1 --out results/teacher_s1
    python run.py student --data data/train --seed 1 --teacher results/teacher_s1/model.pt --out results/student_s1

Each run writes model.pt, metrics.json (selected / last / late-average RMSE and the full
validation curve), holdout_predictions.parquet, split.csv and train.log to --out.
"""
import argparse
import os
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("role", choices=["teacher", "student"])
    p.add_argument("--data", default="data/train", help="folder with the ROGII *__horizontal_well.csv / *__typewell.csv files")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--teacher", help="teacher model.pt (student only; use the teacher of the same seed)")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="use only the first N training wells (smoke test)")
    p.add_argument("--offline", action="store_true", help="load pretrained encoder weights from the local Hugging Face cache")
    a = p.parse_args()
    if a.role == "student" and not a.teacher:
        p.error("the student needs --teacher")
    if a.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from stratakd.train import run

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    log_file = (out / "train.log").open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    run(a.role, a.data, out, seed=a.seed, teacher=a.teacher, epochs=a.epochs,
        workers=a.workers, device=a.device, limit=a.limit, log=log)


if __name__ == "__main__":
    sys.exit(main())
