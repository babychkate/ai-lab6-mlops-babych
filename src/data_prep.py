# src/data_prep.py
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (DRIFT, DROP_COLS, MAX_ROWS, N_BATCHES, ORDER_BY, RAW_PATH,
                    RAW_SEP, REF_FRAC, SEED, TARGET, TASK, TIME_COL)

SERVICE_COLS = ["MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV",
                "StreamingMovies"]


def load_raw():
    df = pd.read_csv(RAW_PATH, sep=RAW_SEP).dropna(subset=[TARGET])

    # --- підготовка з Лаб. 2 ---
    # TotalCharges: текст -> число; порожні значення -> 0 (клієнти без рахунків)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # зведення надлишкових службових категорій до "No"
    df[SERVICE_COLS] = df[SERVICE_COLS].replace(
        {"No internet service": "No", "No phone service": "No"})

    # нові ознаки
    df["IsNewCustomer"] = (df["tenure"] == 0).astype(int)
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=[-1, 6, 12, 24, 48, np.inf],
        labels=["0-6", "7-12", "13-24", "25-48", "49+"]).astype(str)

    # ціль у 0/1
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    # --- кінець підготовки з Лаб. 2 ---

    if TIME_COL:
        df[TIME_COL] = pd.to_datetime(df[TIME_COL])
        df = df.sort_values(TIME_COL, kind="stable")
    elif ORDER_BY and ORDER_BY != "index":
        df = df.sort_values(ORDER_BY, kind="stable")
    elif not ORDER_BY:
        df = df.sample(frac=1, random_state=SEED)

    if len(df) > MAX_ROWS:
        df = df.iloc[np.linspace(0, len(df) - 1, MAX_ROWS).astype(int)]
    df = df.reset_index(drop=True)

    if TIME_COL:
        t = df.pop(TIME_COL)
        df["hour"], df["dow"], df["month"] = t.dt.hour, t.dt.day_of_week, t.dt.month

    return df.drop(columns=DROP_COLS, errors="ignore")


def inject_drift(batch, b, ref, rng):
    if DRIFT["kind"] == "none":
        return batch
    k = b - DRIFT["start"] + 1
    if k <= 0:
        return batch
    out, f, s = batch.copy(), DRIFT.get("feature"), DRIFT.get("step", 0)
    if DRIFT["kind"] == "shift":
        out[f] = out[f] + s * k * ref[f].std()
    elif DRIFT["kind"] == "scale":
        out[f] = out[f] * (1 + s * k)
    elif DRIFT["kind"] == "noise":
        out[f] = out[f] + rng.normal(0, s * k * ref[f].std(), len(out))
    elif DRIFT["kind"] == "missing":
        out.loc[rng.random(len(out)) < min(0.9, s * k), f] = np.nan
    elif DRIFT["kind"] == "category":
        out[f] = out[f].astype(object)
        out.loc[rng.random(len(out)) < min(0.9, s * k), f] = DRIFT["value"]
    elif DRIFT["kind"] == "prior":
        extra = out[out[f] == DRIFT["value"]].sample(
            n=int(s * k * len(out)), replace=True, random_state=SEED + b)
        out = pd.concat([out, extra]).sample(frac=1, random_state=SEED + b)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    df = load_raw()
    n_ref = int(len(df) * REF_FRAC)
    ref, rest = df.iloc[:n_ref].reset_index(drop=True), df.iloc[n_ref:]

    Path("data/batches").mkdir(parents=True, exist_ok=True)
    ref.to_csv("data/reference.csv", index=False)

    stats = []
    for b, idx in enumerate(np.array_split(np.arange(len(rest)), N_BATCHES), start=1):
        batch = inject_drift(rest.iloc[idx].reset_index(drop=True), b, ref, rng)
        batch.to_csv(f"data/batches/batch_{b:02d}.csv", index=False)
        stats.append(batch)

    num = ref.drop(columns=[TARGET]).select_dtypes("number").columns.tolist()
    schema = {"columns": ref.columns.tolist(), "numeric": num,
              "min": ref[num].min().to_dict(), "max": ref[num].max().to_dict(),
              "missing": ref.isna().mean().round(4).to_dict(),
              "categories": {c: sorted(map(str, ref[c].dropna().unique()))
                             for c in ref.columns if c not in num + [TARGET]}}
    json.dump(schema, open("data/schema.json", "w"), ensure_ascii=False, indent=1)

    print(f"Рядків: {len(df)}, еталон: {len(ref)}, "
          f"пакетів: {N_BATCHES} по ~{len(stats[0])}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    parts = [ref] + stats
    labels = ["ref"] + [str(b) for b in range(1, N_BATCHES + 1)]

    if TASK == "regression":
        ax[0].boxplot([p[TARGET] for p in parts], showfliers=False)
        ax[0].set_xticks(range(1, len(parts) + 1), labels)
        ax[0].set_ylabel(TARGET)
    else:
        share = pd.DataFrame([p[TARGET].value_counts(normalize=True) for p in parts],
                             index=labels).fillna(0)
        share.plot.bar(stacked=True, ax=ax[0], legend=False, rot=0)
        ax[0].set_ylabel(f"частка класів {TARGET}")
    ax[0].set_xlabel("пакет"); ax[0].set_title("Ціль за пакетами")

    # ознака дрейфу Contract категоріальна, тому на графіку показуємо tenure,
    # який змінюється разом із часткою місячних контрактів
    f = DRIFT["feature"] if DRIFT.get("feature") in num else "tenure"
    ax[1].plot(labels, [p[f].mean() for p in parts], marker="o")
    ax[1].axhspan(ref[f].mean() - ref[f].std(), ref[f].mean() + ref[f].std(),
                  alpha=0.15, label="еталон: середнє ± σ")
    ax[1].set_xlabel("пакет"); ax[1].set_ylabel(f); ax[1].legend()
    ax[1].set_title(f"Середнє ознаки {f}")

    plt.tight_layout(); plt.savefig("reports/figures/01_data_profile.png", dpi=150)