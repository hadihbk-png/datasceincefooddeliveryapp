"""Shared cleaning + feature-engineering components for the Dubai delivery-time model.

Everything here is a scikit-learn transformer so it can live inside the saved
pipeline (model.joblib) and be fitted on training folds only.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.model_selection import train_test_split

CAT_COLS = ["area", "food_type", "time_of_day", "traffic_level", "weather", "vehicle_type"]
NUM_COLS = ["distance_km", "items_in_order"]
FEATURE_COLS = CAT_COLS + NUM_COLS
TARGET = "delivery_time_min"

# lower-cased label -> canonical label. Evidence for the non-obvious merges is in report.md
# ("Bike" behaves like Bicycle: never > 6 km; "Motorcycle" behaves like Motorbike).
LABEL_MAP = {
    "area": {
        "dubai marina": "Dubai Marina", "jumeirah village circle": "Jumeirah Village Circle",
        "jvc": "Jumeirah Village Circle", "business bay": "Business Bay",
        "downtown dubai": "Downtown Dubai", "downtown": "Downtown Dubai", "al barsha": "Al Barsha",
        "deira": "Deira", "jumeirah": "Jumeirah", "dubai silicon oasis": "Dubai Silicon Oasis",
        "dso": "Dubai Silicon Oasis",
    },
    "food_type": {
        "burgers": "Burgers", "burger": "Burgers", "pizza": "Pizza", "pizzas": "Pizza",
        "fried chicken": "Fried chicken", "grills": "Grills", "grill": "Grills",
        "sandwiches": "Sandwiches", "sandwich": "Sandwiches", "salads": "Salads", "salad": "Salads",
        "seafood": "Seafood", "desserts": "Desserts", "dessert": "Desserts",
    },
    "time_of_day": {
        "morning": "Morning", "lunch": "Lunch", "afternoon": "Afternoon", "evening": "Evening",
        "late night": "Late night", "latenight": "Late night", "late-night": "Late night",
    },
    "traffic_level": {"low": "Low", "medium": "Medium", "med": "Medium", "high": "High"},
    "weather": {
        "clear": "Clear", "extreme heat": "Extreme heat", "heat": "Extreme heat",
        "sandstorm": "Sandstorm", "sand storm": "Sandstorm", "rain": "Rain", "rainy": "Rain", "fog": "Fog",
    },
    "vehicle_type": {
        "motorbike": "Motorbike", "motorcycle": "Motorbike", "car": "Car",
        "bicycle": "Bicycle", "bike": "Bicycle", "cycle": "Bicycle",
    },
}
TRAFFIC_ORDER = {"Low": 1, "Medium": 2, "High": 3}
PEAK_TIMES = {"Lunch", "Evening"}
BAD_WEATHER = {"Sandstorm", "Rain", "Fog"}
METRES_THRESHOLD = 100.0   # no Dubai delivery is >100 km; such values were entered in metres
TARGET_MAX_PLAUSIBLE = 300  # minutes; the error values (seconds) start at 1320, valid ones end at 125

ALL_EXTRA_FEATURES = (
    "dist_x_traffic", "dist_x_vehicle", "dist_sq", "log_dist",
    "items_x_food", "peak_flag", "bad_weather_flag", "area_x_tod",
)


def _canon(series: pd.Series, col: str) -> pd.Series:
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    s = s.mask(s.isna() | (s == "") | s.str.lower().isin(["nan", "none", "null", "na", "n/a", "?"]))
    low = s.str.lower()
    mapped = low.map(LABEL_MAP[col])
    # unseen labels: keep them, title-cased (the encoder ignores unknown categories)
    out = mapped.where(mapped.notna(), s.str.title())
    return out.astype(object).where(out.notna(), np.nan)


class DataCleaner(TransformerMixin, BaseEstimator):
    """Stateless, row-preserving cleaning: label standardisation, numeric coercion, unit fixes."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X = X.drop(columns=[c for c in ("order_id", TARGET) if c in X.columns])
        for c in FEATURE_COLS:
            if c not in X.columns:
                X[c] = np.nan
        for c in CAT_COLS:
            X[c] = _canon(X[c], c)
        for c in NUM_COLS:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        d = X["distance_km"]
        X["distance_km"] = np.where(d > METRES_THRESHOLD, d / 1000.0, d)   # metres -> km
        X.loc[X["distance_km"] <= 0, "distance_km"] = np.nan                # impossible -> missing
        X.loc[X["items_in_order"] <= 0, "items_in_order"] = np.nan          # an order has >= 1 item
        return X[FEATURE_COLS]


def clean_rows(df: pd.DataFrame):
    """Row-level cleaning done once, before the split. Returns (clean_df, log)."""
    log = {"rows_in": len(df)}
    n = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_removed"] = n - len(df)
    log["repeated_order_ids_after_dedup"] = int(df["order_id"].duplicated().sum())
    y = pd.to_numeric(df[TARGET], errors="coerce")
    log["target_missing_removed"] = int(y.isna().sum())
    log["target_nonpositive_removed"] = int((y <= 0).sum())
    log["target_implausible_seconds_removed"] = int((y > TARGET_MAX_PLAUSIBLE).sum())
    keep = y.notna() & (y > 0) & (y <= TARGET_MAX_PLAUSIBLE)
    df = df.loc[keep].copy()
    df[TARGET] = y[keep].astype(float)
    log["rows_out"] = len(df)
    return df.reset_index(drop=True), log


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Imputation + encoding + optional engineered features. All statistics come from fit().

    impute: 'unknown' | 'mode' | 'mode_by_tod'  (for traffic_level and weather)
    flags:  add missing-value indicator columns
    extras: subset of ALL_EXTRA_FEATURES
    """

    def __init__(self, impute="unknown", flags=True, extras=()):
        self.impute = impute
        self.flags = flags
        self.extras = extras

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.num_median_ = {c: float(X[c].median()) for c in NUM_COLS}
        self.mode_ = {c: X[c].mode().iloc[0] for c in ("traffic_level", "weather")}
        self.mode_by_tod_ = {
            c: X.dropna(subset=[c]).groupby("time_of_day")[c].agg(lambda s: s.mode().iloc[0]).to_dict()
            for c in ("traffic_level", "weather")
        }
        Xi = self._impute(X)
        self.cats_ = {c: sorted(Xi[c].dropna().unique()) for c in ("area", "food_type", "time_of_day", "weather", "vehicle_type")}
        combo = Xi["area"].astype(str) + "|" + Xi["time_of_day"].astype(str)
        self.area_tod_cats_ = sorted(combo.unique())
        self.feature_names_ = list(self._build(Xi.head(1)).columns)
        return self

    def _impute(self, X):
        X = X.copy()
        for c in ("traffic_level", "weather"):
            m = X[c].isna()
            if self.impute == "unknown":
                X[c] = X[c].fillna("Unknown")
            elif self.impute == "mode":
                X[c] = X[c].fillna(self.mode_[c])
            elif self.impute == "mode_by_tod":
                fill = X["time_of_day"].map(self.mode_by_tod_[c]).fillna(self.mode_[c])
                X[c] = X[c].where(~m, fill)
            else:
                raise ValueError(self.impute)
            X[f"{c}_missing"] = m.astype(float)
        for c in NUM_COLS:
            X[f"{c}_missing"] = X[c].isna().astype(float)
            X[c] = X[c].fillna(self.num_median_[c])
        for c in ("area", "food_type", "time_of_day", "vehicle_type"):
            X[c] = X[c].fillna("Unknown")
        return X

    def _onehot(self, s, cats, prefix):
        return pd.DataFrame({f"{prefix}={k}": (s == k).astype(float).values for k in cats}, index=s.index)

    def _build(self, X):
        out = pd.DataFrame(index=X.index)
        out["distance_km"] = X["distance_km"]
        out["items_in_order"] = X["items_in_order"]
        # ordered traffic encoding; 'Unknown' -> 0 (the missing flag lets linear models correct it)
        out["traffic_ord"] = X["traffic_level"].map(TRAFFIC_ORDER).fillna(0.0).astype(float)
        if self.flags:
            for c in ("traffic_level", "weather", "distance_km", "items_in_order"):
                out[f"{c}_missing"] = X[f"{c}_missing"]
        oh = {c: self._onehot(X[c], self.cats_[c], c) for c in self.cats_}
        out = pd.concat([out] + list(oh.values()), axis=1)
        d = X["distance_km"]
        ex = set(self.extras)
        if "dist_x_traffic" in ex:
            out["dist_x_traffic"] = d * out["traffic_ord"]
        if "dist_x_vehicle" in ex:
            for col in oh["vehicle_type"]:
                out[f"dist_x_{col}"] = d * oh["vehicle_type"][col]
        if "dist_sq" in ex:
            out["dist_sq"] = d ** 2
        if "log_dist" in ex:
            out["log_dist"] = np.log1p(d)
        if "items_x_food" in ex:
            for col in oh["food_type"]:
                out[f"items_x_{col}"] = X["items_in_order"] * oh["food_type"][col]
        if "peak_flag" in ex:
            out["peak_flag"] = X["time_of_day"].isin(PEAK_TIMES).astype(float)
        if "bad_weather_flag" in ex:
            out["bad_weather_flag"] = X["weather"].isin(BAD_WEATHER).astype(float)
        if "area_x_tod" in ex:
            combo = X["area"].astype(str) + "|" + X["time_of_day"].astype(str)
            out = pd.concat([out, self._onehot(combo, self.area_tod_cats_, "area_tod")], axis=1)
        return out

    def transform(self, X):
        X = self._impute(pd.DataFrame(X))
        return self._build(X)[self.feature_names_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


class EarlyStoppingRegressor(RegressorMixin, BaseEstimator):
    """Gradient-boosting wrapper with honest early stopping.

    Inside fit(): hold out `es_fraction` of the *training* data, find the best number of
    rounds, then refit on all training data with that many rounds. The outer validation
    fold is never seen, so CV scores stay honest.
    """

    def __init__(self, kind="lgbm", params=None, max_rounds=4000, es_rounds=100,
                 es_fraction=0.15, random_state=42, n_jobs=1):
        self.kind = kind
        self.params = params
        self.max_rounds = max_rounds
        self.es_rounds = es_rounds
        self.es_fraction = es_fraction
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _make(self, n_rounds):
        p = dict(self.params or {})
        if self.kind == "lgbm":
            from lightgbm import LGBMRegressor
            return LGBMRegressor(n_estimators=n_rounds, random_state=self.random_state,
                                 n_jobs=self.n_jobs, verbose=-1, **p)
        if self.kind == "xgb":
            from xgboost import XGBRegressor
            return XGBRegressor(n_estimators=n_rounds, random_state=self.random_state,
                                n_jobs=self.n_jobs, tree_method="hist", **p)
        if self.kind == "cat":
            from catboost import CatBoostRegressor
            return CatBoostRegressor(iterations=n_rounds, random_seed=self.random_state,
                                     thread_count=self.n_jobs, verbose=0, allow_writing_files=False, **p)
        raise ValueError(self.kind)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=self.es_fraction, random_state=self.random_state)
        m = self._make(self.max_rounds)
        if self.kind == "lgbm":
            from lightgbm import early_stopping
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[early_stopping(self.es_rounds, verbose=False)])
            best = m.best_iteration_ or self.max_rounds
        elif self.kind == "xgb":
            m.set_params(early_stopping_rounds=self.es_rounds)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            best = m.best_iteration + 1
        else:
            m.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=self.es_rounds)
            best = m.get_best_iteration() + 1
        # refit on all training rows, scaling rounds up slightly for the extra data
        self.best_rounds_ = max(10, int(round(best / (1 - self.es_fraction))))
        self.model_ = self._make(self.best_rounds_)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float))
