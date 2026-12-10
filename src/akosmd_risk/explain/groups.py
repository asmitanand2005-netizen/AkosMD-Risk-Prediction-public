"""Step 8b: groups of related features, each member's top factors, and the reference risk (design sections 5 and 7;
K4, K5, K8).

- Related features are summed into a group before ranking (guide 17.2): a member sees "Blood sugar", not three
  overlapping lab features that could point opposite ways. Contributions add, so a group's contribution is exact.
- A member's top factors are the groups with the largest contributions by size; each keeps its direction (raises
  or lowers the predicted risk compared with the base). Members see direction and rank, never "adds 3%" (the
  contributions are on the log-odds scale).
- The reference risk shown beside an explanation is the median development risk for the member's age band and
  sex (K8): the mean would overstate what is typical (for diabetes it is more than 18 times the median).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "explanations.yaml"


def settings(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def group_of(feature: str, groups: list) -> str:
    """The group of a feature: the first prefix in the settings that it starts with."""
    for prefix, group in groups:
        if feature.startswith(prefix):
            return group
    raise ValueError(f"no group for {feature}")


def grouped(contrib: pd.DataFrame, groups: list) -> pd.DataFrame:
    """Contributions summed by group (columns in the order the groups first appear)."""
    return contrib.T.groupby(lambda f: group_of(f, groups), sort=False).sum().T


def top_factors(group_contrib: pd.DataFrame, k: int) -> pd.DataFrame:
    """For each row, its k groups with the largest contributions by size, as long rows: row, rank (1 is largest),
    group, contribution and direction ("raises" or "lowers" the predicted risk compared with the base). A
    contribution of exactly 0 is never a factor."""
    long = group_contrib.rename_axis(index="row", columns="group").stack().rename("contribution").reset_index()
    long = long[long["contribution"] != 0]
    long["size"] = long["contribution"].abs()
    long = long.sort_values(["row", "size", "group"], ascending=[True, False, True], kind="stable")
    long["rank"] = long.groupby("row").cumcount() + 1
    out = long[long["rank"] <= k].drop(columns="size")
    out["direction"] = np.where(out["contribution"] > 0, "raises", "lowers")
    return out[["row", "rank", "group", "contribution", "direction"]].reset_index(drop=True)


def age_band(age: pd.Series, bands: list) -> pd.Series:
    """Age bands as in the signed validation plan ([from, below); 200 means "and over")."""
    labels = [f"{a} to {b - 1}" if b < 200 else f"{a} and over" for a, b in bands]
    return pd.cut(age, [a for a, _ in bands] + [bands[-1][1]], right=False, labels=labels).astype(str)


def sex_of(demo_male: pd.Series) -> pd.Series:
    return demo_male.map({1.0: "male", 0.0: "female"}).fillna("not recorded")


def reference_risks(risk: np.ndarray, demo_age: pd.Series, demo_male: pd.Series, bands: list,
                    min_rows: int = 1) -> pd.DataFrame:
    """The "typical for age and sex" shown beside an explanation (K8): for every age band and sex, the median
    development risk of its rows. A cell with fewer than `min_rows` rows (or none) uses its age band with both
    sexes, and a band below `min_rows` uses every row (the user's decision of 3 Nov 2026: 30). `source` says which."""
    d = pd.DataFrame({"age_band": age_band(demo_age, bands).to_numpy(), "sex": sex_of(demo_male).to_numpy(),
                      "risk": np.asarray(risk, dtype=float)})
    cells = d.groupby(["age_band", "sex"])["risk"].agg(cell_median="median", rows="size")
    band = d.groupby("age_band")["risk"].agg(band_median="median", band_rows="size")
    labels = age_band(pd.Series([a for a, _ in bands], dtype=float), bands).tolist()
    grid = pd.MultiIndex.from_product([labels, ["female", "male", "not recorded"]], names=["age_band", "sex"])
    out = cells.reindex(grid).reset_index().merge(band.reset_index(), on="age_band", how="left")
    out["rows"] = out["rows"].fillna(0).astype(int)
    out["band_rows"] = out["band_rows"].fillna(0).astype(int)
    use_cell = out["rows"] >= min_rows
    use_band = ~use_cell & (out["band_rows"] >= min_rows)
    out["median_risk"] = np.where(use_cell, out["cell_median"],
                                  np.where(use_band, out["band_median"], d["risk"].median()))
    out["source"] = np.where(use_cell, "age band and sex", np.where(use_band, "age band, both sexes", "all rows"))
    return out[["age_band", "sex", "median_risk", "rows", "source"]]


def reference_for(table: pd.DataFrame, demo_age: pd.Series, demo_male: pd.Series, bands: list) -> pd.Series:
    """Each row's reference risk, looked up in the table by its age band and sex; missing where the table has no
    such cell."""
    key = pd.DataFrame({"age_band": age_band(demo_age, bands).to_numpy(), "sex": sex_of(demo_male).to_numpy()})
    return key.merge(table, on=["age_band", "sex"], how="left")["median_risk"].set_axis(demo_age.index)
