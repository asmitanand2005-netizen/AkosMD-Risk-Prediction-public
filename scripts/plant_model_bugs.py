"""Phase 6 (from step 6b): plant bugs in the development rows, the folds and the models, and check their tests catch
every one (tests/models). The runner is scripts/plant_leakage_bugs.py's.

Usage:  python scripts/plant_model_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

D = "src/akosmd_risk/models/data.py"
F = "src/akosmd_risk/models/folds.py"
B = "src/akosmd_risk/models/baselines.py"
L = "src/akosmd_risk/models/logistic.py"
K = "src/akosmd_risk/models/checks.py"
G = "src/akosmd_risk/models/boosting.py"

BUGS = {
    "split file read without the loader": (D, "    dev = load_split(splits, task)[list(IDENTIFIERS)]",
                                           '    dev = pd.read_parquet(Path(splits) / f"{task}_split.parquet")[list(IDENTIFIERS)]'),
    "every cohort column read": (D, 'label = pd.read_parquet(Path(cohorts) / f"{task}_cohort.parquet", columns=[*IDENTIFIERS, TARGET])',
                                 'label = pd.read_parquet(Path(cohorts) / f"{task}_cohort.parquet")'),
    "the label leaking into a feature column": (D, "    if leaked:", "    if False:"),
    "a missing label let through": (D, "    if out[TARGET].isna().any():", "    if False:"),
    "folds not grouped by member": (F, 'groups=dev["member_id"]', "groups=np.arange(len(dev))"),
    "forward chain validates every fold": (F, "    validators = fold.isin([0, 1])", "    validators = fold >= 0"),
    "forward chain trains on the latest period": (F, '~latest & ~validators], ["validate", "train"]', '~validators], ["validate", "train"]'),
    "missing glucose result flagged": (B, 'return dev["lab_prediabetic_last"].fillna(0).astype(int)', 'return dev["lab_prediabetic_last"].fillna(1).astype(int)'),
    "age band edge included": (B, 'np.select([age < b["below"] for b in bands]', 'np.select([age <= b["below"] for b in bands]'),
    "unrecorded family history counted": (B, 'dev["demo_fam_hx_diabetes"].fillna(0)', 'dev["demo_fam_hx_diabetes"].fillna(1)'),
    "high-normal cut exclusive": (B, '(dev["kiosk_sbp_index"] >= cut["sbp"])', '(dev["kiosk_sbp_index"] > cut["sbp"])'),
    "sensitivity and specificity swapped": (B, '"sensitivity": flagged[y == 1].mean(), "specificity": (~flagged)[y == 0].mean()',
                                            '"sensitivity": (~flagged)[y == 0].mean(), "specificity": flagged[y == 1].mean()'),
    # step 6c: logistic regression
    "imputation fitted on every row": (L, "        model = make_model(C, s).fit(dev.loc[train, cols], y[train])",
                                       "        model = make_model(C, s).fit(dev.loc[train, cols], y[train]); model.steps[0][1].fit(dev[cols])"),
    "model fitted on the validation fold too": (L, "        model = make_model(C, s).fit(dev.loc[train, cols], y[train])",
                                                "        model = make_model(C, s).fit(dev[cols], y)"),
    "forward fit on the validation rows too": (L, ".fit(dev.loc[train, cols], dev.loc[train, TARGET])",
                                               ".fit(dev.loc[train | valid, cols], dev.loc[train | valid, TARGET])"),
    "balanced class weights": (L, 'LogisticRegression(C=C, max_iter=lr["max_iter"])',
                               'LogisticRegression(C=C, max_iter=lr["max_iter"], class_weight="balanced")'),
    "missing value filled with 0": (L, "        out = X.fillna(self.median_)", "        out = X.fillna(0)"),
    "knots from the filled values": (L, "        measured = X[self.clip_cols_]", "        measured = X[self.clip_cols_].fillna(self.median_)"),
    "uniform knots": (L, "knots = clipped.quantile(np.linspace(0, 1, self.n_knots)).to_numpy()",
                      "knots = np.linspace(clipped.min(), clipped.max(), self.n_knots)"),
    "every column clipped": (L, "if X[c].nunique() >= self.min_distinct]", "if True]"),
    "limits not applied": (L, "        out[self.clip_cols_] = out[self.clip_cols_].clip(self.low_, self.high_, axis=1)",
                           "        out[self.clip_cols_] = out[self.clip_cols_]"),
    "shuffle does nothing": (K, "out[idx] = rng.permutation(label[idx].to_numpy())", "out[idx] = label[idx].to_numpy()"),
    "shuffle across folds": (K, "        idx = label.index[fold == k]", "        idx = label.index"),
    "best takes the lowest AUROC": (L, 'ascending=[False, True, True]', 'ascending=[True, True, True]'),
    "tie goes to the larger set": (L, 'ascending=[False, True, True]', 'ascending=[False, False, True]'),
    "the label kept as a feature": (L, "if c not in (*IDENTIFIERS, TARGET)]", "if c not in IDENTIFIERS]"),
    "core set without missing indicators": (L, 'for c in (n, f"{n}_missing")', "for c in (n,)"),
    "linear terms not standardised": (L, "            parts.append(self.scaler_.transform(filled[self.linear_cols_]))",
                                      "            parts.append(filled[self.linear_cols_].to_numpy())"),
    "shuffle scored against the true labels": (K, "roc_auc_score(shuffled[fold == k], pred[fold == k])",
                                               "roc_auc_score(label[fold == k], pred[fold == k])"),
    "nullable integers not cast": (L, "        X = X.astype(float)   # nullable", "        X = X   # nullable"),
    # step 6d: LightGBM
    "inner fold is the validation fold": (G, "        inner_k = ks[(i + 1) % len(ks)]", "        inner_k = k"),
    "early stopping fitted with the inner rows": (G, "    fit_rows = train & ~inner", "    fit_rows = train"),
    "no refit on every training row": (G, "    return lgb.train(params, lgb.Dataset(X[train], y[train]), rounds), rounds",
                                       "    return lgb.train(params, lgb.Dataset(X[fit_rows], y[fit_rows]), rounds), rounds"),
    "refit factor ignored": (G, 'rounds = max(1, int(early.best_iteration * lg["refit_factor"]))',
                             "rounds = max(1, int(early.best_iteration))"),
    "boosted model fitted on the validation fold too": (G, "        model, n = fit(X, y, fold != k, fold == inner_k, params, s)",
                                                        "        model, n = fit(X, y, fold >= 0, fold == inner_k, params, s)"),
    "forward fit early-stops on the validation rows": (G, "    inner = train & (fold == fold[train].max())", "    inner = valid"),
    "monotone constraints dropped": (G, '"monotone_constraints": [1 if c in rising else 0 for c in cols]}',
                                     '"monotone_constraints": [0 for c in cols]}'),
    "balanced boosting": (G, '    return {**lg["params"], "num_leaves"', '    return {**lg["params"], "is_unbalance": True, "num_leaves"'),
    "monotone names not checked": (G, "    if unknown:\n        raise", "    if False:\n        raise"),
    "margin needs only the mean": (G, 'gain.mean() >= m["auroc"] and won >= m["folds_won"]', 'gain.mean() >= m["auroc"]'),
    "margin counts ties as wins": (G, "won = int((gain > 0).sum())", "won = int((gain >= 0).sum())"),
    "margin ignores the fold order": (G, '    if challenger["fold"].tolist() != incumbent["fold"].tolist():', "    if False:"),
    # step 7b: the final feature list and the final LightGBM fit
    "final fit one round more": (G, "dev[TARGET]), rounds)", "dev[TARGET]), rounds + 1)"),
    "final rounds the largest fold count": (G, "return int(round(float(np.mean(fold_rounds))))", "return int(max(fold_rounds))"),
    "boosting tie goes to more leaves": (G, "ascending=[False, True, True, False]", "ascending=[False, True, False, False]"),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/models")
