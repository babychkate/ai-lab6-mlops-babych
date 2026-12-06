# src/simulate.py
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow import MlflowClient

# З порогом варіанта (0.2) жодна тривога не спрацьовує, тому для
# демонстрації перенавчання в режимі retrain поріг знижено до рівня,
# трохи вищого за шумовий (на пакетах без дрейфу max PSI ≤ 0.050).
DEMO_PSI_THRESHOLD = 0.06

from config import (DEGRADATION, EXPERIMENT, METRIC, MODEL_NAME, N_BATCHES,
                    PSI_THRESHOLD)
from inference_flow import batch_inference_flow


def reset():
    """Повертає систему у стан «день 0»: перший чемпіон, пакети без карантину."""
    state = json.loads(Path("data/state.json").read_text())
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion",
                                              state["initial_version"])
    for f in Path("data/quarantine").glob("*.csv"):
        shutil.move(str(f), f"data/batches/{f.name}")
    Path("data/state.json").write_text(json.dumps({**state, "next_batch": 1}))


def run(mode, psi_threshold=PSI_THRESHOLD):
    reset()
    rows = [batch_inference_flow(batch_id=b, auto_retrain=(mode == "retrain"),
                                 psi_threshold=psi_threshold)
            for b in range(1, N_BATCHES + 1)]
    df = pd.DataFrame(rows)
    df.to_csv(f"reports/monitoring_{mode}.csv", index=False)
    return df


def plot_static(static):
    ok = static[static["status"] == "ok"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(ok["batch"], ok[METRIC], "o-", label=f"{METRIC} на пакеті")
    ax[0].set_ylabel(METRIC); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Моніторинг без перенавчання")

    ax[1].bar(ok["batch"], ok["max_psi"],
              color=["tab:red" if a else "tab:blue" for a in ok["alert"]])
    ax[1].axhline(PSI_THRESHOLD, color="red", ls="--", label=f"поріг {PSI_THRESHOLD}")
    ax[1].set_xlabel("пакет («день»)"); ax[1].set_ylabel("max PSI")
    ax[1].legend(loc="upper left")

    ax2 = ax[1].twinx()
    ax2.plot(ok["batch"], ok["degradation"] * 100, "k^--")
    ax2.axhline(DEGRADATION * 100, color="gray", ls=":")
    ax2.set_ylabel("деградація, % (чорна лінія)")

    plt.tight_layout(); plt.savefig("reports/figures/06_monitoring.png", dpi=150)


def plot_retrain(static, retrain):
    plt.figure(figsize=(9, 4))
    for df, name in [(static, "без перенавчання"), (retrain, "з перенавчанням")]:
        part = df[df["status"] == "ok"]
        plt.plot(part["batch"], part[METRIC], "o-", label=name)
    for b in retrain.loc[retrain["promoted"] == True, "batch"]:
        plt.axvline(b + 0.5, color="green", alpha=0.4, ls="--")
    plt.xlabel("пакет («день»)"); plt.ylabel(METRIC); plt.grid(alpha=0.3)
    plt.title("Зелені лінії: новий чемпіон працює з наступного пакета")
    plt.legend(); plt.tight_layout()
    plt.savefig("reports/figures/07_retrain_effect.png", dpi=150)


if __name__ == "__main__":
    import sys
    if "retrain" in sys.argv:                      # крок 8
        retrain = run("retrain", DEMO_PSI_THRESHOLD); reset()
        plot_retrain(pd.read_csv("reports/monitoring_static.csv"), retrain)
        runs = mlflow.search_runs(experiment_names=[EXPERIMENT])
        runs.to_csv("reports/mlflow_runs.csv", index=False)
        print(retrain[["batch", "status", "version", METRIC, "alert", "promoted"]])
    else:                                          # крок 7
        static = run("static"); reset()
        plot_static(static)
        print(static[["batch", "status", METRIC, "degradation", "max_psi"]])