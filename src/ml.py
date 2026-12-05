# src/ml.py (функції машинного навчання без оркестрації)
import json

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier as HGBC,
                              HistGradientBoostingRegressor as HGBR,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import TARGET, TASK, METRIC, SEED

ESTIMATORS = {
    "classification": {"logreg": lambda **p: LogisticRegression(max_iter=2000, **p),
                       "rf": lambda **p: RandomForestClassifier(random_state=SEED, **p),
                       "hgb": lambda **p: HGBC(random_state=SEED, **p),
                       "knn": lambda **p: KNeighborsClassifier(**p)},
    "regression": {"ridge": lambda **p: Ridge(**p),
                   "rf": lambda **p: RandomForestRegressor(random_state=SEED, **p),
                   "hgb": lambda **p: HGBR(random_state=SEED, **p),
                   "knn": lambda **p: KNeighborsRegressor(**p)}}

HIGHER_IS_BETTER = {"f1_macro", "roc_auc", "accuracy", "balanced_accuracy", "r2"}


def split_xy(df):
    return df.drop(columns=[TARGET]), df[TARGET]


def build_pipeline(family, params, X):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("pre", pre), ("model", ESTIMATORS[TASK][family](**params))])


def dummy_model():
    return DummyClassifier(strategy="prior") if TASK == "classification" \
        else DummyRegressor(strategy="median")


def score(model, X, y, metric=METRIC):
    if metric == "roc_auc":
        return metrics.roc_auc_score(y, model.predict_proba(X)[:, 1])
    pred = model.predict(X)
    return {"f1_macro": lambda: metrics.f1_score(y, pred, average="macro"),
            "accuracy": lambda: metrics.accuracy_score(y, pred),
            "balanced_accuracy": lambda: metrics.balanced_accuracy_score(y, pred),
            "mae": lambda: metrics.mean_absolute_error(y, pred),
            "rmse": lambda: metrics.root_mean_squared_error(y, pred),
            "r2": lambda: metrics.r2_score(y, pred)}[metric]()


def skill(m, m_dummy, metric=METRIC):
    """Частка можливого покращення відносно Dummy: 0 = як Dummy, 1 = ідеал."""
    if metric in HIGHER_IS_BETTER:
        best = 1.0
        return (m - m_dummy) / (best - m_dummy + 1e-12)
    return 1 - m / (m_dummy + 1e-12)


def is_better(a, b, margin=0.0, metric=METRIC):
    """Чи краще значення a за b щонайменше на margin (відносно)."""
    if metric in HIGHER_IS_BETTER:
        return a > b * (1 + margin)
    return a < b * (1 - margin)


def degradation(current, reference, metric=METRIC):
    """Відносне погіршення метрики: > 0 означає, що модель стала гіршою."""
    d = (reference - current) if metric in HIGHER_IS_BETTER else (current - reference)
    return d / (abs(reference) + 1e-12)


def psi(ref, cur, bins=10):
    """Population Stability Index для числової або категоріальної ознаки."""
    ref, cur = pd.Series(ref), pd.Series(cur)
    if pd.api.types.is_numeric_dtype(ref) and ref.nunique() > bins:
        edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = pd.cut(ref, edges).value_counts(normalize=True, sort=False)
        a = pd.cut(cur, edges).value_counts(normalize=True, sort=False)
    else:
        e = ref.astype(str).value_counts(normalize=True)
        a = cur.astype(str).value_counts(normalize=True)
    e, a = e.align(a, fill_value=0)
    e, a = np.clip(e.values, 1e-4, None), np.clip(a.values, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def validate_frame(df, schema, max_missing=0.2):
    """Повертає список проблем; порожній список означає, що дані придатні.
    Пропуски порівнюються з еталоном: допустимо на max_missing більше."""
    problems = []
    missing_cols = set(schema["columns"]) - set(df.columns) - {TARGET}
    if missing_cols:
        problems.append(f"немає стовпців: {sorted(missing_cols)}")
    for c in df.columns.intersection(schema["columns"]):
        share, base = df[c].isna().mean(), schema["missing"].get(c, 0.0)
        if share > base + max_missing:
            problems.append(f"{c}: пропусків {share:.0%} (в еталоні {base:.0%})")
    for c, known in schema["categories"].items():
        if c in df:
            new = set(df[c].dropna().astype(str)) - set(known)
            if new and df[c].astype(str).isin(new).mean() > 0.05:
                problems.append(f"{c}: нові категорії {sorted(new)[:3]}")
    for c in schema["numeric"]:
        if c not in df.columns:
            continue
        col = pd.to_numeric(df[c], errors="coerce").dropna()
        if col.empty:
            continue
        lo_ref, hi_ref = schema["min"][c], schema["max"][c]
        span = hi_ref - lo_ref
        lo, hi = lo_ref - 0.5 * span, hi_ref + 0.5 * span
        share = ((col < lo) | (col > hi)).mean()
        if share > 0.05:
            problems.append(
                f"{c}: {share:.0%} значень поза діапазоном "
                f"[{lo:.2f}; {hi:.2f}] еталону")
    return problems


def load_schema():
    return json.load(open("data/schema.json", encoding="utf-8"))