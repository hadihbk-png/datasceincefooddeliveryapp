"""Full reproducible training pipeline for predicting delivery_time_min.

Run:  python train.py            (full run, ~100 Optuna trials per model)
      python train.py --trials 20 (quicker smoke run)
Outputs: model.joblib, outputs/*.png|csv|json
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor, StackingRegressor)
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from delivery_pipeline import (ALL_EXTRA_FEATURES, CAT_COLS, FEATURE_COLS, TARGET, DataCleaner,
                               EarlyStoppingRegressor, FeatureBuilder, clean_rows)

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
N_JOBS = -1
RESULTS: dict = {}


def log(msg=""):
    print(msg, flush=True)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


# ----------------------------------------------------------------------------- model factory
def make_model(name, params=None, threads=1):
    p = dict(params or {})
    if name == "mean":
        return DummyRegressor(strategy="mean")
    if name == "linear":
        return LinearRegression()
    if name == "ridge":
        return Ridge(alpha=p.get("alpha", 1.0))
    if name == "rf":
        return RandomForestRegressor(n_estimators=p.pop("n_estimators", 400), random_state=SEED, n_jobs=threads, **p)
    if name == "et":
        return ExtraTreesRegressor(n_estimators=p.pop("n_estimators", 400), random_state=SEED, n_jobs=threads, **p)
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=3000, early_stopping=True, validation_fraction=0.15,
                                             n_iter_no_change=100, random_state=SEED,
                                             **{"learning_rate": 0.05, **p})
    if name in ("lgbm", "xgb", "cat"):
        defaults = {"learning_rate": 0.05}
        return EarlyStoppingRegressor(kind=name, params={**defaults, **p}, random_state=SEED, n_jobs=threads)
    raise ValueError(name)


LINEAR = {"mean", "linear", "ridge"}


def make_pipe(name, fb_kwargs, params=None, threads=1, log_target=False):
    steps = [("clean", DataCleaner()), ("features", FeatureBuilder(**fb_kwargs))]
    if name in LINEAR:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", make_model(name, params, threads)))
    pipe = Pipeline(steps)
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)
    return pipe


# ----------------------------------------------------------------------------- CV engine
def _fit_fold(model, X, y, tr, va):
    m = clone(model)
    m.fit(X.iloc[tr], y.iloc[tr])
    return va, m.predict(X.iloc[va])


def cv_eval(model, X, y, splits, n_repeats, n_jobs=N_JOBS):
    """Return per-fold metrics + out-of-fold predictions, shape (n_repeats, n)."""
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(model, X, y, tr, va) for tr, va in splits)
    oof = np.full((n_repeats, len(y)), np.nan)
    folds_per_rep = len(splits) // n_repeats
    rm, ma, r2 = [], [], []
    for i, (va, p) in enumerate(res):
        oof[i // folds_per_rep, va] = p
        yt = y.iloc[va].values
        rm.append(rmse(yt, p)); ma.append(mean_absolute_error(yt, p)); r2.append(r2_score(yt, p))
    return {"rmse": float(np.mean(rm)), "rmse_std": float(np.std(rm)), "mae": float(np.mean(ma)),
            "r2": float(np.mean(r2)), "fold_rmse": np.array(rm), "oof": oof}


def fmt(r):
    return f"RMSE {r['rmse']:.3f} ± {r['rmse_std']:.3f} | MAE {r['mae']:.3f} | R2 {r['r2']:.4f}"


def better(new, old):
    """Paired comparison over identical folds: is `new` reliably better than `old`?"""
    d = old["fold_rmse"] - new["fold_rmse"]
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() > 0 and d.mean() > se, d.mean(), se


# ============================================================================= main
def main(n_trials, smoke=False):
    t0 = time.time()
    # ------------------------------------------------------------------ 1-2. load + clean
    raw = pd.read_csv(ROOT / "dubai_food_delivery_time.csv")
    df, clean_log = clean_rows(raw)
    cleaned_preview = DataCleaner().transform(df)
    clean_log["distance_metres_converted"] = int((pd.to_numeric(df.distance_km, errors="coerce") > 100).sum())
    clean_log["items_zero_set_missing"] = int((pd.to_numeric(df.items_in_order, errors="coerce") <= 0).sum())
    clean_log["missing_after_cleaning"] = cleaned_preview.isna().sum().to_dict()
    clean_log["labels_after_cleaning"] = {c: sorted(cleaned_preview[c].dropna().unique()) for c in CAT_COLS}
    RESULTS["cleaning"] = clean_log
    log(f"[clean] {json.dumps(clean_log, indent=1, default=str)}")

    # ------------------------------------------------------------------ 3. split (before anything is fitted)
    X = df[FEATURE_COLS + ["order_id"]]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)
    if smoke:  # debugging mode: never touch the real test set; use a slice of train as a stand-in
        X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.2, random_state=1)
        X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
        y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)
        log("[SMOKE MODE] real test set is NOT used; 'test' below is a slice of the training data")
    log(f"[split] train {len(X_train)}  test {len(X_test)} (test is locked until the final step)")

    REPEATS = 3
    rkf = RepeatedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED)
    splits = list(rkf.split(X_train))
    cv = lambda m: cv_eval(m, X_train, y_train, splits, REPEATS)

    # quick driver overview on TRAIN only
    tr_clean = DataCleaner().transform(X_train).assign(y=y_train.values)
    drivers = {c: tr_clean.groupby(c, dropna=False)["y"].agg(["mean", "count"]).round(2).reset_index().astype(str).values.tolist()
               for c in CAT_COLS}
    drivers["corr_distance"] = float(tr_clean[["distance_km", "y"]].corr().iloc[0, 1])
    drivers["corr_items"] = float(tr_clean[["items_in_order", "y"]].corr().iloc[0, 1])
    RESULTS["train_driver_overview"] = drivers

    # ------------------------------------------------------------------ 5a. baselines
    log("\n[baselines]")
    base_fb = {"impute": "unknown", "flags": True, "extras": ()}
    RESULTS["baselines"] = {}
    for name in ("mean", "linear"):
        r = cv(make_pipe(name, base_fb))
        RESULTS["baselines"][name] = {k: v for k, v in r.items() if k not in ("oof", "fold_rmse")}
        log(f"  {name:8s} {fmt(r)}")

    # ------------------------------------------------------------------ 4a. imputation strategy
    # Two reference models: Ridge (stands for linear models) and LightGBM (stands for tree models).
    log("\n[imputation comparison] (no extra features)")
    refs = {"linear_family": "ridge", "tree_family": "lgbm"}
    imp_res = {}
    best_fb = {}
    for fam, mname in refs.items():
        best = None
        for imp in ("unknown", "mode", "mode_by_tod"):
            for flags in (False, True):
                fb = {"impute": imp, "flags": flags, "extras": ()}
                r = cv(make_pipe(mname, fb))
                imp_res[f"{fam}|{imp}|flags={flags}"] = round(r["rmse"], 4)
                log(f"  {fam:13s} impute={imp:11s} flags={flags!s:5s} {fmt(r)}")
                if best is None or r["rmse"] < best[1]["rmse"]:
                    best = (fb, r)
        best_fb[fam] = best
        log(f"  -> {fam}: best = {best[0]}")
    RESULTS["imputation"] = imp_res

    # ------------------------------------------------------------------ 4b. greedy forward feature selection
    log("\n[feature selection] keep a feature only if paired CV RMSE gain > 1 standard error")
    feat_res = {}
    for fam, mname in refs.items():
        fb, cur = best_fb[fam]
        chosen = []
        remaining = list(ALL_EXTRA_FEATURES)
        trace = []
        while remaining:
            trials = {}
            for f in remaining:
                trials[f] = cv(make_pipe(mname, {**fb, "extras": tuple(chosen + [f])}))
            fbest = min(trials, key=lambda k: trials[k]["rmse"])
            ok, gain, se = better(trials[fbest], cur)
            for f, r in trials.items():
                trace.append({"step": len(chosen) + 1, "feature": f, "rmse": round(r["rmse"], 4),
                              "gain_vs_current": round(cur["rmse"] - r["rmse"], 4)})
            log(f"  {fam:13s} step {len(chosen)+1}: best candidate {fbest:16s} gain {gain:+.4f} (SE {se:.4f}) -> {'KEEP' if ok else 'stop'}")
            if not ok:
                break
            chosen.append(fbest); remaining.remove(fbest); cur = trials[fbest]
        best_fb[fam] = ({**fb, "extras": tuple(chosen)}, cur)
        feat_res[fam] = {"chosen": chosen, "final_rmse": round(cur["rmse"], 4), "trace": trace}
        log(f"  -> {fam}: kept {chosen}  CV RMSE {cur['rmse']:.4f}")
    RESULTS["feature_selection"] = feat_res
    FB = {"linear_family": best_fb["linear_family"][0], "tree_family": best_fb["tree_family"][0]}
    fb_for = lambda name: FB["linear_family"] if name in LINEAR else FB["tree_family"]
    RESULTS["feature_config"] = {k: {**v, "extras": list(v["extras"])} for k, v in FB.items()}

    # ------------------------------------------------------------------ 5b. model comparison
    log("\n[model comparison] repeated 5-fold x3, default-ish settings")
    names = ["linear", "ridge", "rf", "et", "hgb", "xgb", "lgbm", "cat"]
    comp = {}
    comp_full = {}
    for name in names:
        t = time.time()
        r = cv(make_pipe(name, fb_for(name)))
        comp_full[name] = r
        comp[name] = {k: v for k, v in r.items() if k not in ("oof", "fold_rmse")}
        log(f"  {name:7s} {fmt(r)}  ({time.time()-t:.0f}s)")
    RESULTS["model_comparison"] = comp
    candidates = [n for n in names if n != "linear"]
    top3 = sorted(candidates, key=lambda n: comp[n]["rmse"])[:3]
    log(f"  -> top 3 to tune: {top3}")
    RESULTS["top3"] = top3

    # ------------------------------------------------------------------ 5c. Optuna tuning
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tune_splits = list(KFold(5, shuffle=True, random_state=2024).split(X_train))  # different folds from the reporting CV

    def space(trial, name):
        if name == "ridge":
            return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
        if name in ("rf", "et"):
            return {"n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
                    "max_features": trial.suggest_float("max_features", 0.2, 1.0),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 40),
                    "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 24])}
        if name == "hgb":
            return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 64, log=True),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 200, log=True),
                    "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10, log=True),
                    "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
        if name == "lgbm":
            return {"learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 4, 96, log=True),
                    "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 30, log=True)}
        if name == "xgb":
            return {"learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
                    "max_depth": trial.suggest_int("max_depth", 2, 8),
                    "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                    "gamma": trial.suggest_float("gamma", 1e-6, 5, log=True),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 30, log=True)}
        if name == "cat":
            return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    "depth": trial.suggest_int("depth", 3, 9),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 50, log=True),
                    "random_strength": trial.suggest_float("random_strength", 1e-3, 10, log=True),
                    "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1)}
        raise ValueError(name)

    tuned, tuned_res = {}, {}
    log(f"\n[optuna] {n_trials} trials each, TPE, 5-fold on separate seed; boosters early-stop on an inner split")
    for name in top3:
        t = time.time()

        def objective(trial):
            params = space(trial, name)
            r = cv_eval(make_pipe(name, fb_for(name), params, threads=3), X_train, y_train, tune_splits, 1, n_jobs=5)
            return r["rmse"]

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=n_trials)
        bp = dict(study.best_params)
        if name == "lgbm":
            bp["subsample_freq"] = 1
        tuned[name] = bp
        r = cv(make_pipe(name, fb_for(name), bp))
        tuned_res[name] = r
        log(f"  {name:6s} tuning-CV {study.best_value:.4f} | reporting CV {fmt(r)} | default was {comp[name]['rmse']:.4f} ({time.time()-t:.0f}s)")
        log(f"         params {bp}")
    RESULTS["tuned_params"] = tuned
    RESULTS["tuned_cv"] = {n: {k: v for k, v in r.items() if k not in ("oof", "fold_rmse")} for n, r in tuned_res.items()}

    # ------------------------------------------------------------------ 5d. log-transformed target
    log("\n[log target] same tuned params, predictions exponentiated back to minutes before scoring")
    log_res = {}
    for name in top3:
        r = cv(make_pipe(name, fb_for(name), tuned[name], log_target=True))
        log_res[name] = r
        ok, gain, se = better(r, tuned_res[name])
        log(f"  {name:6s} log-target {fmt(r)}  vs raw {tuned_res[name]['rmse']:.4f}  gain {gain:+.4f} (SE {se:.4f})")
    RESULTS["log_target_cv"] = {n: {k: v for k, v in r.items() if k not in ("oof", "fold_rmse")} for n, r in log_res.items()}

    # candidate singles: (name, log?) -> result
    singles = {(n, False): tuned_res[n] for n in top3}
    singles.update({(n, True): log_res[n] for n in top3})
    best_single_key = min(singles, key=lambda k: singles[k]["rmse"])
    best_single = singles[best_single_key]
    log(f"  -> best single model: {best_single_key[0]} (log target={best_single_key[1]}) CV RMSE {best_single['rmse']:.4f}")

    # ------------------------------------------------------------------ 5e. weighted blend (nested on OOF) + stacking
    log("\n[ensembles]")
    member_keys = [(n, singles[(n, True)]["rmse"] < singles[(n, False)]["rmse"]) for n in top3]
    fold_ids = np.zeros((REPEATS, len(y_train)), dtype=int)
    for i, (tr, va) in enumerate(splits):
        fold_ids[i // 5, va] = i % 5
    yv = y_train.values
    blend_fold_rmse, all_w = [], []
    for rep in range(REPEATS):
        P = np.column_stack([singles[k]["oof"][rep] for k in member_keys])
        for f in range(5):
            trm, vam = fold_ids[rep] != f, fold_ids[rep] == f
            obj = lambda w: np.sqrt(np.mean((P[trm] @ w - yv[trm]) ** 2))
            k = P.shape[1]
            w = minimize(obj, np.ones(k) / k, method="SLSQP", bounds=[(0, 1)] * k,
                         constraints={"type": "eq", "fun": lambda w: w.sum() - 1}).x
            all_w.append(w)
            blend_fold_rmse.append(rmse(yv[vam], P[vam] @ w))
    blend_fold_rmse = np.array(blend_fold_rmse)
    blend_w = np.mean(all_w, axis=0)
    blend = {"rmse": float(blend_fold_rmse.mean()), "rmse_std": float(blend_fold_rmse.std()), "fold_rmse": blend_fold_rmse}
    ok_b, gain_b, se_b = better(blend, best_single)
    labels = [n + ("(log)" if l else "") for n, l in member_keys]
    log(f"  weighted blend {dict(zip(labels, blend_w.round(3)))}: "
        f"nested CV RMSE {blend['rmse']:.4f}  vs best single {best_single['rmse']:.4f}  gain {gain_b:+.4f} (SE {se_b:.4f})")

    def member_pipe(k, threads=1):
        return make_pipe(k[0], fb_for(k[0]), tuned[k[0]], threads=threads, log_target=k[1])

    stack = StackingRegressor(estimators=[(f"{k[0]}{'_log' if k[1] else ''}", member_pipe(k)) for k in member_keys],
                              final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 13)), cv=5, n_jobs=1)
    t = time.time()
    stack_res = cv(stack)
    ok_s, gain_s, se_s = better(stack_res, best_single)
    log(f"  stacked (RidgeCV meta)  {fmt(stack_res)}  gain {gain_s:+.4f} (SE {se_s:.4f})  ({time.time()-t:.0f}s)")
    RESULTS["ensembles"] = {
        "members": [f"{n}{' (log target)' if l else ''}" for n, l in member_keys],
        "blend_weights": blend_w.round(4).tolist(), "blend_cv_rmse": blend["rmse"], "blend_cv_rmse_std": blend["rmse_std"],
        "blend_gain": gain_b, "blend_gain_se": se_b,
        "stack_cv": {k: v for k, v in stack_res.items() if k not in ("oof", "fold_rmse")},
        "stack_gain": gain_s, "stack_gain_se": se_s}

    # ------------------------------------------------------------------ 6. choose final by CV only
    options = [("single", best_single["rmse"], None)]
    if ok_b:
        options.append(("blend", blend["rmse"], None))
    if ok_s:
        options.append(("stack", stack_res["rmse"], None))
    choice = min(options, key=lambda o: o[1])[0]
    if choice == "single":
        final = member_pipe(best_single_key, threads=4)
        final_cv = best_single
        final_desc = f"{best_single_key[0]} (log target={best_single_key[1]})"
    elif choice == "blend":
        from sklearn.ensemble import VotingRegressor
        final = VotingRegressor([(f"m{i}", member_pipe(k, 4)) for i, k in enumerate(member_keys)], weights=blend_w)
        final_cv = {**blend, "mae": np.nan, "r2": np.nan}
        final_desc = f"weighted blend of {member_keys}"
    else:
        final = stack
        final_cv = stack_res
        final_desc = f"stack of {member_keys}"
    log(f"\n[final choice by CV] {final_desc}  CV RMSE {final_cv['rmse']:.4f}")

    # MAE / R2 for the CV row when the chosen model is a blend
    if choice == "blend":
        maes, r2s = [], []
        for rep in range(REPEATS):
            P = np.column_stack([singles[k]["oof"][rep] for k in member_keys]) @ blend_w
            maes.append(mean_absolute_error(yv, P)); r2s.append(r2_score(yv, P))
        final_cv["mae"], final_cv["r2"] = float(np.mean(maes)), float(np.mean(r2s))

    final.fit(X_train, y_train)
    p_tr = final.predict(X_train)
    # ---- the ONE AND ONLY look at the test set ----
    p_te = final.predict(X_test)
    metrics = {
        "train": {"rmse": rmse(y_train, p_tr), "mae": float(mean_absolute_error(y_train, p_tr)), "r2": float(r2_score(y_train, p_tr))},
        "cv": {"rmse": final_cv["rmse"], "rmse_std": final_cv["rmse_std"], "mae": final_cv["mae"], "r2": final_cv["r2"]},
        "test": {"rmse": rmse(y_test, p_te), "mae": float(mean_absolute_error(y_test, p_te)), "r2": float(r2_score(y_test, p_te))},
    }
    mean_base, lin_base = RESULTS["baselines"]["mean"]["rmse"], RESULTS["baselines"]["linear"]["rmse"]
    metrics["improvement_vs_mean_pct"] = 100 * (1 - metrics["cv"]["rmse"] / mean_base)
    metrics["improvement_vs_linear_pct"] = 100 * (1 - metrics["cv"]["rmse"] / lin_base)
    ratio = metrics["train"]["rmse"] / metrics["cv"]["rmse"]
    metrics["train_cv_ratio"] = ratio
    metrics["overfitting_flag"] = bool(ratio < 0.8)
    metrics["final_model"] = final_desc
    RESULTS["final"] = metrics
    log(json.dumps(metrics, indent=1))
    if metrics["overfitting_flag"]:
        log("  !! OVERFITTING FLAG: train RMSE is much lower than CV RMSE")

    # ------------------------------------------------------------------ leakage / sanity checks
    tr_c = DataCleaner().transform(X_train).assign(y=y_train.values).round(3)
    te_c = DataCleaner().transform(X_test).assign(y=y_test.values).round(3)
    key = lambda d: d.apply(lambda r: "|".join(map(str, r.tolist())), axis=1)
    overlap = int(key(te_c).isin(set(key(tr_c))).sum())
    oid_num = pd.to_numeric(X_train.order_id.str[1:], errors="coerce")
    leak = {"test_rows_identical_to_a_train_row_incl_target": overlap,
            "spearman_orderid_vs_target_train": float(pd.Series(oid_num).corr(y_train, method="spearman")),
            "order_id_used_as_feature": False}
    RESULTS["leakage_checks"] = leak
    log(f"[leakage checks] {leak}")

    # ------------------------------------------------------------------ error analysis on test
    te_view = DataCleaner().transform(X_test).fillna({"traffic_level": "Missing", "weather": "Missing"})
    te_view = te_view.assign(order_id=X_test.order_id.values, actual=y_test.values, predicted=p_te.round(1))
    te_view["error"] = te_view.predicted - te_view.actual
    te_view["abs_error"] = te_view.error.abs()
    groups = {}
    rows = []
    for g in ("area", "traffic_level", "vehicle_type", "time_of_day"):
        t = te_view.groupby(g).agg(n=("error", "size"), rmse=("error", lambda e: np.sqrt(np.mean(e ** 2))),
                                   mae=("abs_error", "mean"), bias=("error", "mean"), mean_actual=("actual", "mean")).round(2)
        groups[g] = t.reset_index().to_dict("records")
        rows.append(t.reset_index().rename(columns={g: "level"}).assign(group=g))
    pd.concat(rows)[["group", "level", "n", "rmse", "mae", "bias", "mean_actual"]].to_csv(OUT / "test_error_by_group.csv", index=False)
    worst = te_view.sort_values("abs_error", ascending=False).head(10)
    worst.to_csv(OUT / "test_worst10.csv", index=False)
    RESULTS["test_error_by_group"] = groups
    RESULTS["test_worst10"] = worst.astype(str).to_dict("records")
    log("\n[test error by group]"); log(pd.concat(rows).to_string())
    log("\n[10 worst test predictions]"); log(worst.to_string(index=False))

    # ------------------------------------------------------------------ noise ceiling + learning curve
    log("\n[noise / learning curve]")
    best_name = best_single_key
    lc = []
    lc_splits = list(KFold(5, shuffle=True, random_state=SEED).split(X_train))
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        sub = []
        for tr, va in lc_splits:
            n = int(len(tr) * frac)
            sub.append((np.random.RandomState(SEED).permutation(tr)[:n], va))
        r = cv_eval(member_pipe(best_name), X_train, y_train, sub, 1)
        lc.append({"train_rows": int(len(lc_splits[0][0]) * frac), "cv_rmse": round(r["rmse"], 4)})
        log(f"  train rows {lc[-1]['train_rows']:5d}: CV RMSE {r['rmse']:.4f}")
    # within-group spread of near-identical orders (same everything, distance within the same 0.5 km bin)
    g = tr_clean.dropna().copy()
    g["dbin"] = (g.distance_km * 2).round()
    grp = g.groupby(CAT_COLS + ["items_in_order", "dbin"])["y"]
    sizes = grp.transform("size")
    gg = g[sizes >= 2]
    within = gg.groupby(CAT_COLS + ["items_in_order", "dbin"])["y"]
    pooled_var = (within.var(ddof=1) * (within.size() - 1)).sum() / (within.size() - 1).sum()
    noise = {"learning_curve": lc, "near_identical_groups": int(within.ngroups), "near_identical_rows": int(len(gg)),
             "near_identical_pooled_sd": float(np.sqrt(pooled_var))}
    RESULTS["noise"] = noise
    log(f"  near-identical orders: {noise['near_identical_groups']} groups / {noise['near_identical_rows']} rows, pooled SD {noise['near_identical_pooled_sd']:.3f} min")

    # ------------------------------------------------------------------ plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, p_te, s=8, alpha=0.4, color="#3b6ea8")
    lo, hi = min(y_test.min(), p_te.min()), max(y_test.max(), p_te.max())
    ax.plot([lo, hi], [lo, hi], color="#c0392b", lw=1.2, label="perfect prediction")
    ax.set_xlabel("Actual delivery time (min)"); ax.set_ylabel("Predicted (min)")
    ax.set_title(f"Test set: predicted vs actual (RMSE {metrics['test']['rmse']:.2f})"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "pred_vs_actual.png", dpi=130); plt.close(fig)

    res = y_test.values - p_te
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    axs[0].scatter(p_te, res, s=8, alpha=0.4, color="#3b6ea8"); axs[0].axhline(0, color="#c0392b", lw=1)
    axs[0].set_xlabel("Predicted (min)"); axs[0].set_ylabel("Actual − predicted (min)"); axs[0].set_title("Residuals vs predicted")
    axs[1].hist(res, bins=50, color="#3b6ea8"); axs[1].set_xlabel("Actual − predicted (min)"); axs[1].set_title("Residual distribution")
    fig.tight_layout(); fig.savefig(OUT / "residuals.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([d["train_rows"] for d in lc], [d["cv_rmse"] for d in lc], marker="o", color="#3b6ea8")
    ax.set_xlabel("Training rows"); ax.set_ylabel("CV RMSE (min)"); ax.set_title("Learning curve")
    fig.tight_layout(); fig.savefig(OUT / "learning_curve.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------------ SHAP (on the best tree pipeline)
    import shap
    shap_pipe = member_pipe(best_single_key, threads=4)
    shap_pipe.fit(X_train, y_train)
    inner = shap_pipe.regressor_ if isinstance(shap_pipe, TransformedTargetRegressor) else shap_pipe
    est = inner.named_steps["model"]
    est = getattr(est, "model_", est)
    Xt = inner[:-1].transform(X_test)
    try:
        sv = shap.TreeExplainer(est).shap_values(Xt)
    except Exception:
        sv = shap.Explainer(est.predict, Xt.iloc[:200])(Xt.iloc[:500]).values
        Xt = Xt.iloc[:500]
    cols = list(Xt.columns)
    def group_of(c):
        base = c.split("=")[0]
        return {"dist_x_vehicle_type": "distance x vehicle", "items_x_food_type": "items x food_type",
                "area_tod": "area x time_of_day"}.get(base, base)
    sv_df = pd.DataFrame(sv, columns=cols)
    grouped = sv_df.T.groupby([group_of(c) for c in cols]).sum().T
    imp = grouped.abs().mean().sort_values(ascending=True)
    RESULTS["shap_mean_abs"] = imp.sort_values(ascending=False).round(4).to_dict()
    RESULTS["shap_space"] = "log-minutes" if best_single_key[1] else "minutes"
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color="#3b6ea8")
    ax.set_xlabel(f"Mean |SHAP value| ({RESULTS['shap_space']}), one-hot columns summed per feature")
    ax.set_title(f"What drives predictions ({best_single_key[0]})")
    fig.tight_layout(); fig.savefig(OUT / "shap_importance.png", dpi=130); plt.close(fig)
    plt.figure()
    shap.summary_plot(sv, Xt, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(OUT / "shap_beeswarm.png", dpi=130); plt.close("all")
    log(f"\n[SHAP mean |value|] {RESULTS['shap_mean_abs']}")

    # ------------------------------------------------------------------ save
    if smoke:
        log("[SMOKE MODE] not saving model.joblib"); return
    joblib.dump({"pipeline": final, "description": final_desc, "cv_rmse": final_cv["rmse"],
                 "test_rmse": metrics["test"]["rmse"], "feature_columns": FEATURE_COLS}, ROOT / "model.joblib")
    RESULTS["runtime_min"] = (time.time() - t0) / 60
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"\nSaved model.joblib and outputs/. Total runtime {RESULTS['runtime_min']:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="debug run that never touches the test set")
    a = ap.parse_args()
    main(a.trials, a.smoke)
