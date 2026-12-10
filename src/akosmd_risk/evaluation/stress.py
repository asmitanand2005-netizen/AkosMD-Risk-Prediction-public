"""Step 7d: the test-side check (design section 9, J9 and J10; the signed plan `docs/validation_plan_7.md`).

Everything here works on the frozen models and the test rows opened in step 7c, and changes nothing:
- `input_problems`: the test set was opened once, every criterion was scored, and the frozen record, the plan and
  the saved test predictions are those of the unlock record;
- the stress tests of the plan (guide 16.5): the latest lab results removed and the features recomputed by the
  as-of engine (`without_latest_labs`, `recompute`), noise on the BP value features (`with_bp_noise`), the event
  rate resampled (`incidence_sample`) and every feature at its plausibility limits (`feature_limits`,
  `extreme_frames`);
- the too-good investigation and the review samples (guide 15.7 and 18.3): `group_table` describes groups of
  test rows, `error_samples` draws false negatives and false positives at the operating threshold.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from akosmd_risk.evaluation.freeze import file_sha256
from akosmd_risk.evaluation.metrics import threshold_row
from akosmd_risk.features.asof import visible_rows
from akosmd_risk.features.catalogue import build_features
from akosmd_risk.schema import LAB_TESTS, VITAL_MEASURES

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "stress_7d.yaml"
IDS = ["member_id", "index_time"]


def stress_settings(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def input_problems(root: Path, record_file: Path, models: Path) -> list[str]:
    """Every reason step 7d may not run: the test set must have been opened once, with every criterion scored and
    no failure; the plan, the frozen record, the split settings and the saved test predictions must be those the
    unlock recorded; and the settings files (whose `stress` tolerances are judged here) must be those frozen."""
    if not record_file.exists():
        return ["the test set has not been opened (step 7c)"]
    record = yaml.safe_load(record_file.read_text(encoding="utf-8"))
    problems = []
    if "failed" in record or "passed" not in record:
        problems.append("the step 7c run did not finish")
        return problems
    if file_sha256(root / "docs" / "validation_plan_7.md") != record["plan_sha256"]:
        problems.append("the validation plan is not the one the test set was opened under")
    frozen_file = root / "configs" / "frozen_7b.yaml"
    if file_sha256(frozen_file) != record["frozen_record_sha256"]:
        problems.append("the frozen record is not the one the test set was opened under")
    else:
        frozen = yaml.safe_load(frozen_file.read_text(encoding="utf-8"))
        for key, path in (("models_yaml", "configs/models.yaml"), ("evaluation_yaml", "configs/evaluation.yaml"),
                          ("requirements_lock", "requirements-lock.txt")):
            if file_sha256(root / path) != frozen["sha256"][key]:
                problems.append(f"{path} changed after the freeze")   # the tolerances judged here are in it
    if file_sha256(root / "configs" / "splits.yaml") != record["splits_yaml_sha256"]:
        problems.append("configs/splits.yaml is not the one the test set was opened under")
    for task, sha in record["test_predictions_sha256"].items():
        path = Path(models) / f"{task}_test_predictions.parquet"
        if not path.exists() or file_sha256(path) != sha:
            problems.append(f"the {task} test predictions are not those step 7c wrote")
    return problems


# ------------------------------------------------------------------ recomputing features

def rounds(pairs: pd.DataFrame) -> list[np.ndarray]:
    """Positions of the pairs split so that each member appears at most once per round: round k holds every
    member's k-th index date (by time). Removing a member's latest lab before one index date must not touch the
    features of their other index dates, so each round is computed separately."""
    k = pairs.groupby("member_id")["index_time"].rank(method="first").astype(int).to_numpy()
    return [np.flatnonzero(k == r) for r in range(1, k.max() + 1)] if len(pairs) else []


def without_latest_labs(lab_results: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The lab table with, for each pair, the most recent sample of every test visible at its index time removed
    (every version of it): the guide's "remove the most recent lab value for each member" (16.5), applied to each
    lab test, so the model sees the results from before the latest report. One pair per member."""
    if pairs["member_id"].duplicated().any():
        raise ValueError("one pair per member: remove the latest labs round by round")
    seen = visible_rows(pairs[IDS].rename(columns={"index_time": "as_of"}), lab_results)
    latest = seen.groupby(["member_id", "loinc"], as_index=False)["event_time"].max()
    hit = lab_results.merge(latest.assign(_drop=True), on=["member_id", "loinc", "event_time"], how="left")
    return lab_results[hit["_drop"].isna().to_numpy()]


def lab_catalogue(catalogue: dict) -> dict:
    """The catalogue's features read from the lab table, the only ones the lab stress tests change; every other
    feature reads other tables, so it keeps its value from the feature file (and recomputing the home BP
    sessions would take hours)."""
    return {**catalogue, "features": [e for e in catalogue["features"] if e["source"] == "lab_results"]}


def recompute(tables: dict, pairs: pd.DataFrame, task: str, change=None, catalogue: dict | None = None) -> pd.DataFrame:
    """The task's features for `pairs` (those of `catalogue`, by default all), recomputed by the as-of engine,
    round by round (`rounds`), in the pairs' order. `change(tables, round_pairs)`, when given, returns the tables
    to use for that round."""
    parts = []
    for pos in rounds(pairs):
        sub = pairs.iloc[pos][IDS].reset_index(drop=True)
        t = change(tables, sub) if change else tables
        parts.append(build_features(t, sub, task, catalogue=catalogue))
    if not parts:
        return pd.DataFrame(columns=IDS)
    out = pd.concat(parts, ignore_index=True)
    order = pairs[IDS].reset_index(drop=True).merge(out.reset_index(), on=IDS, how="left", validate="one_to_one")
    return out.loc[order["index"].to_numpy()].reset_index(drop=True)


def no_labs(tables: dict, pairs: pd.DataFrame) -> dict:
    """The tables with every lab result removed: every lab feature is then what the engine gives with no labs."""
    return {**tables, "lab_results": tables["lab_results"].iloc[:0]}


def latest_labs_removed(tables: dict, pairs: pd.DataFrame) -> dict:
    return {**tables, "lab_results": without_latest_labs(tables["lab_results"], pairs)}


# ------------------------------------------------------------------ the other stress tests

def with_bp_noise(rows: pd.DataFrame, columns: list[str], sd: float, rng: np.random.Generator) -> pd.DataFrame:
    """Gaussian noise of `sd` mmHg added to each BP value feature, independently per row and feature; a missing
    value stays missing."""
    out = rows.copy()
    for c in columns:
        out[c] = out[c] + rng.normal(0.0, sd, len(out))
    return out


def incidence_sample(y, factor: float, rng: np.random.Generator) -> np.ndarray:
    """Row positions of a resample with `factor` times the event rate: to raise it, every event is kept and
    non-events are drawn without replacement; to lower it, every non-event is kept and events are drawn."""
    y = np.asarray(y)
    ev, ne = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    target = factor * len(ev) / len(y)
    if not 0 < target < 1:
        raise ValueError(f"an event rate of {target} is not possible")
    if factor >= 1:
        n_ne = int(round(len(ev) * (1 - target) / target))
        keep = np.concatenate([ev, rng.choice(ne, n_ne, replace=False)])
    else:
        n_ev = int(round(len(ne) * target / (1 - target)))
        keep = np.concatenate([rng.choice(ev, n_ev, replace=False), ne])
    return np.sort(keep)


def feature_limits(columns: list[str], catalogue: dict, dev: pd.DataFrame, suffixes: list[str]) -> pd.DataFrame:
    """Each feature's low and high plausibility limit. A measured lab or BP level (a single concept with limits in
    the schema, in the same unit, and a level name) takes the schema's limits; every other feature the smallest
    and largest value on development rows."""
    entries = {e["name"]: e for e in catalogue["features"]}
    measures = {**LAB_TESTS, **VITAL_MEASURES}
    rows = []
    for c in columns:
        e = entries.get(c, {})
        m = measures.get(e.get("concept")) if isinstance(e.get("concept"), str) else None
        if m is not None and m.unit == e.get("unit") and c.endswith(tuple(suffixes)):
            rows.append((c, float(m.low), float(m.high), f"schema ({m.label})"))
        else:
            rows.append((c, float(dev[c].min()), float(dev[c].max()), "development range"))
    return pd.DataFrame(rows, columns=["feature", "low", "high", "source"])


def extreme_frames(rows: pd.DataFrame, limits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Test rows with one feature at a time at its low and its high limit, then every feature at once. A feature
    set to a value is no longer missing, so its indicator is set to 0."""
    def at(frame, names, values):
        out = frame.copy()
        for n, v in zip(names, values):
            out[n] = v
            if f"{n}_missing" in out.columns:
                out[f"{n}_missing"] = 0
        return out
    frames = {}
    for r in limits.itertuples():
        frames[f"{r.feature} low"] = at(rows, [r.feature], [r.low])
        frames[f"{r.feature} high"] = at(rows, [r.feature], [r.high])
    frames["every feature low"] = at(rows, limits["feature"], limits["low"])
    frames["every feature high"] = at(rows, limits["feature"], limits["high"])
    return frames


# ------------------------------------------------------------------ the investigation

def group_table(groups, y, p, t: float) -> pd.DataFrame:
    """Per group of test rows: size, events, event rate, mean risk (overall, of events, of non-events), observed
    over expected, AUROC (when both outcomes occur), and at the operating threshold the share flagged,
    sensitivity and PPV."""
    groups, y, p = np.asarray(groups), np.asarray(y), np.asarray(p, dtype=float)
    out = []
    for g in sorted(pd.unique(groups)):
        m = groups == g
        r = threshold_row(y[m], p[m], t)
        out.append({"group": g, "n": int(m.sum()), "events": int(y[m].sum()), "event_rate": y[m].mean(),
                    "mean_risk": p[m].mean(), "o_e": y[m].sum() / p[m].sum(),
                    "risk_events": p[m & (y == 1)].mean() if y[m].sum() else np.nan,
                    "risk_non_events": p[m & (y == 0)].mean() if (m & (y == 0)).any() else np.nan,
                    "auroc": roc_auc_score(y[m], p[m]) if 0 < y[m].sum() < m.sum() else np.nan,
                    "flagged": r["flagged"], "sensitivity": r["sensitivity"], "ppv": r["ppv"]})
    return pd.DataFrame(out)


def error_samples(y, p, t: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Positions of up to `n` false negatives (events below the threshold) and `n` false positives (non-events at or
    above it), drawn at random without replacement, each sorted by risk (guide 15.7)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    def draw(pool):
        pick = rng.choice(pool, min(n, len(pool)), replace=False)
        return pick[np.argsort(p[pick], kind="stable")]
    return draw(np.flatnonzero((y == 1) & (p < t))), draw(np.flatnonzero((y == 0) & (p >= t)))
