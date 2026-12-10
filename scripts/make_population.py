"""Step 6a: build the split population in chunks (docs/design/phase6_models.md section 2.3, decision G3).

One 170,000-member run did not fit in memory (the export step was killed at about 14 GB on 22 Oct 2026), so the
population is generated as independent chunks, each with its own seed (configs/splits.yaml `population`). Every
step after the generator works one member at a time, so each chunk runs the usual pipeline on its own: generator,
adapter (checked against the chunk's answer key), cohorts and features. The chunks' cohort, feature and members
files are then joined. Member IDs are hashes of (seed, member number), so chunks cannot share one; this script
checks it.

Usage:  python scripts/make_population.py --work data/population [--jobs 2]
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.splits import split_settings   # noqa: E402

PY = sys.executable
TASKS = ("diabetes", "hypertension")


def run(args: list, log: Path) -> None:
    with log.open("a", encoding="utf-8") as f:
        f.write(f"$ {' '.join(map(str, args))}\n")
        f.flush()
        done = subprocess.run([PY, *map(str, args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if done.returncode:
        raise SystemExit(f"failed ({done.returncode}): {' '.join(map(str, args))}; see {log}")


def step(d: Path, name: str, args: list, log: Path) -> None:
    """Runs one step unless its marker exists; the marker is written only after success, so a failed or killed
    step (whose outputs may be partly written) runs again."""
    done = d / f"{name}.done"
    if not done.exists():
        run(args, log)
        done.write_text(" ".join(map(str, args)) + "\n", encoding="utf-8")


def chunk(work: Path, seed: int, n: int) -> Path:
    """Generator, adapter, cohorts and features for one chunk; skips steps that finished."""
    d = work / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    log = d / "log.txt"
    step(d, "generator", ["scripts/make_synthetic.py", "--n", n, "--seed", seed, "--out", d / "raw"], log)
    step(d, "adapter", ["scripts/run_adapter.py", "--raw", d / "raw", "--out", d / "canonical", "--check-key"], log)
    step(d, "cohorts", ["scripts/make_cohorts.py", "--canonical", d / "canonical", "--out", d / "cohorts", "--seed", seed,
                        "--report", d / "cohorts.md"], log)
    step(d, "features", ["scripts/make_features.py", "--canonical", d / "canonical", "--cohorts", d / "cohorts", "--out",
                         d / "features", "--seed", seed, "--report", d / "features.md"], log)
    return d


def join(work: Path, dirs: list[Path]) -> None:
    """The chunks' members, cohort and feature files, one after another, in work/joined/."""
    out = work / "joined"
    for sub in ("canonical", "cohorts", "features"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    members = pd.concat([pd.read_parquet(d / "canonical" / "members.parquet") for d in dirs], ignore_index=True)
    if members["member_id"].duplicated().any():
        raise SystemExit("two chunks share a member ID")
    members.to_parquet(out / "canonical" / "members.parquet", index=False)
    for task in TASKS:
        for sub, name in (("cohorts", f"{task}_cohort.parquet"), ("features", f"{task}_features.parquet")):
            frames = [pd.read_parquet(d / sub / name) for d in dirs]
            pd.concat(frames, ignore_index=True).to_parquet(out / sub / name, index=False)
    print(f"joined {len(dirs)} chunks: {len(members):,} members in {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data" / "population")
    ap.add_argument("--jobs", type=int, default=2, help="chunks run at once (each needs a few GB of memory)")
    args = ap.parse_args(argv)
    p = split_settings()["population"]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        dirs = list(pool.map(lambda seed: chunk(args.work, seed, p["members_per_chunk"]), p["seeds"]))
    join(args.work, dirs)


if __name__ == "__main__":
    main()
