"""Step 8b: plant bugs in the explanation code and check its tests catch every one (tests/explain). The runner is
scripts/plant_leakage_bugs.py's: each bug in its own temporary copy, the unbugged code first.

Usage:  python scripts/plant_explain_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

C = "src/akosmd_risk/explain/contributions.py"
G = "src/akosmd_risk/explain/groups.py"
K = "src/akosmd_risk/explain/check.py"
R = "src/akosmd_risk/explain/reasons.py"
F = "src/akosmd_risk/explain/freshness.py"
Y = "configs/explanations.yaml"
X = "scripts/explain_models.py"

BUGS = {
    # contributions
    "not centred on the background": (C, "    per_column = pd.DataFrame((Z - mean) * w,", "    per_column = pd.DataFrame(Z * w,"),
    "base without the intercept": (C, "float(clf.intercept_[0] + mean @ w)", "float(mean @ w)"),
    "background ignored": (C, "    Zb = Z if background is None else prep.transform(background[cols])",
                           "    Zb = Z"),
    "indicator kept apart": (C, "    return column.removesuffix(MISSING)", "    return column"),
    "spline pieces given to the next feature": (C, "    return [c for c in prep.spline_cols_ for _ in range(per)] + list(prep.linear_cols_)",
                                                "    return [prep.spline_cols_[(i // per + 1) % k] for i in range(n_spline)] + list(prep.linear_cols_)"),
    "uneven split allowed": (C, "    if k and n_spline % k:", "    if False:"),
    "recalibration slope dropped": (C, "        return Explained(self.contributions * a, a * self.log_odds + b, a * self.base + b)",
                                    "        return Explained(self.contributions, a * self.log_odds + b, a * self.base + b)"),
    "brute force compares the wrong feature": (C, "            own = [c for c in cols if feature_of(c) == feat]",
                                               "            own = [cols[0]]"),
    # groups, top factors, reference
    "first group always wins": (G, "        if feature.startswith(prefix):", "        if True:"),
    "top factors by signed value": (G, '    long["size"] = long["contribution"].abs()', '    long["size"] = long["contribution"]'),
    "zero contributions shown": (G, '    long = long[long["contribution"] != 0]\n', ""),
    "direction reversed": (G, 'np.where(out["contribution"] > 0, "raises", "lowers")', 'np.where(out["contribution"] > 0, "lowers", "raises")'),
    "reference is the mean": (G, 'agg(cell_median="median", rows="size")', 'agg(cell_median="mean", rows="size")'),
    "small reference cells used": (G, '    use_cell = out["rows"] >= min_rows', '    use_cell = out["rows"] >= 1'),
    "zero counts shown": (R, '        return None if value == 0 else', '        return None if False else'),
    "missing sex joins female": (G, '    return demo_male.map({1.0: "male", 0.0: "female"}).fillna("not recorded")',
                                 '    return demo_male.map({1.0: "male", 0.0: "female"}).fillna("female")'),
    "age bands closed on the right": (G, "right=False, labels=labels).astype(str)", "right=True, labels=labels).astype(str)"),
    # the Phase 8 check
    "families of one member": (K, "        if len(members) > 1:", "        if len(members) > 0:"),
    "floor ignored": (K, '        judged = size >= s["floor"] and expected in SIGN', "        judged = expected in SIGN"),
    "ambiguous judged": (K, '        judged = size >= s["floor"] and expected in SIGN',
                         '        judged = size >= s["floor"] and expected in (*SIGN, "ambiguous")'),
    "one anchor is enough": (K, "            if any(v != want for v in d_dev.values()):",
                             "            if all(v != want for v in d_dev.values()):"),
    "test agreement not checked": (K, "            if d_test != d_dev:", "            if False:"),
    "perturbation sign not checked": (K, "                if not np.isfinite(p[\"change\"]) or np.sign(p[\"change\"]) != want:",
                                      "                if not np.isfinite(p[\"change\"]):"),
    "count goes below zero": (K, "        down[feature] = (rows[feature] - 1).clip(lower=0)", "        down[feature] = rows[feature] - 1"),
    "perturbation on missing rows too": (K, "    rows = test[test[feature].notna()]", "    rows = test"),
    "curve share counts with the declaration": (K, "    return float(np.mean(steps == -SIGN[expected]))",
                                                "    return float(np.mean(steps == SIGN[expected]))"),
    "flag share ignored": (K, '                if share is not None and share > s["flag_share"]:', "                if False:"),
    "rank sign on constant data": (K, "    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:", "    if ok.sum() < 3:"),
    # reason texts
    "missing main value left out": (R, '                pieces.append(f"{words} {t}" if words and t.startswith("not ") else t)',
                                    '                pass'),
    "a 'no' text joined to the words": (R, '                pieces.append(f"{words} {t}" if words and t.startswith("not ") else t)',
                                        '                pieces.append(f"{words} {t}" if words else t)'),
    "missing detail shown": (R, "            if missing_text:", "            if True:"),
    "unset flag shown": (R, "        return words if value == 1 else None", "        return words"),
    "female shown as male": (R, "        return \" \".join(w for w in (words, yes if value == 1 else no) if w)",
                             "        return \" \".join(w for w in (words, yes) if w)"),
    "nothing measured not described": (R, "    if parts and not measured_any and when_none and group in when_none:",
                                       "    if False:"),
    "causal wording": (R, '"raises": "associated with a higher predicted risk"', '"raises": "due to a higher predicted risk"'),
    "parts outside the model shown": (R, "    parts = [p for p in templates.get(group, []) if p[0] in in_model]",
                                      "    parts = list(templates.get(group, []))"),
    # settings and the script
    "a declaration flipped": (Y, "    demo_age: {expected: higher, mechanism: \"yes\"}\n    demo_fam_hx_diabetes",
                              "    demo_age: {expected: lower, mechanism: \"yes\"}\n    demo_fam_hx_diabetes"),
    "review samples of one kind only": (X, '        kind = "false negative" if "negative" in title else "false positive"',
                                        '        kind = "false negative"'),
    # added after the independent review of step 8b
    "review samples matched on the IST date": (X, '    day = test["index_time"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d")',
                                               '    day = test["index_time"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")'),
    "a lost review sample dropped silently": (X, '    if pick["index"].isna().any():',
                                              '    pick = pick.dropna(subset=["index"])\n    if False:'),
    "test rows as their own background": (X, "    return C.logistic(saved, test, background=dev)",
                                          "    return C.logistic(saved, test)"),
    "the left-out list not checked": (X, "    return [f for f in model_features if f not in parts and f not in left_out]",
                                      "    return []"),
    "perturbation SD from the test rows": (K, "        sd = dev[feature].std()", "        sd = rows[feature].std()"),
    "clipped share needs both values clipped": (K, "    return float(((up > hi) | (down < lo)).mean())",
                                                "    return float(((up > hi) & (down < lo)).mean())"),
    "missing against measured off the recalibrated scale": (
        K, '"mean_when_missing": float(contrib.loc[miss, f].mean() * platt["slope"])',
        '"mean_when_missing": float(contrib.loc[miss, f].mean())'),
    "family members not reported": (K, "        if unit in families:\n            out += [", "        if False:\n            out += ["),
    "member direction from the family sum": (K, 'f"{feature} {rank_sign(dev[feature], dev_contrib[feature]):+d}"',
                                             'f"{feature} {rank_sign(dev[feature], dev_contrib.sum(axis=1)):+d}"'),
    "negative zero shown": (R, "    return fmt.format(0.0) if text == fmt.format(-0.0) else text", "    return text"),
    "data as of counts rows seen later": (F, '    seen = j[j["available_time"] <= j["index_time"]]', "    seen = j"),
    "data as of misses rows seen exactly at T": (F, '    seen = j[j["available_time"] <= j["index_time"]]',
                                                 '    seen = j[j["available_time"] < j["index_time"]]'),
    "data as of reads every device": (F, '                t = t[t["device_type"] == device]', "                pass"),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/explain")
