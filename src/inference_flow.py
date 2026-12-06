# src/inference_flow.py
import json
import shutil
import sys
from pathlib import Path

import mlflow
import pandas as pd
from prefect import flow, task, get_run_logger
from prefect.artifacts import create_markdown_artifact

from config import (DEGRADATION, EXPERIMENT, METRIC, N_BATCHES, NO_DRIFT_COLS,
                    PSI_BINS, PSI_THRESHOLD, VARIANT)
from ml import degradation, psi, score, split_xy
from tasks import DataValidationError, load_champion, load_frame, validate_data
from training_flow import training_flow

STATE = Path("data/state.json")


def read_state():
    return json.loads(STATE.read_text())


@task
def monitor(ref: pd.DataFrame, batch: pd.DataFrame, model, tags: dict) -> dict:
    X, y = split_xy(batch)
    drift = {c: psi(ref[c], batch[c], PSI_BINS)
             for c in X.columns if c not in NO_DRIFT_COLS}
    current = score(model, X, y)
    deg = degradation(current, float(tags["val_score"]))
    return {"metric": current, "degradation": deg, "max_psi": max(drift.values()),
            "drift_feature": max(drift, key=drift.get), "psi": drift}


@flow(name=f"batch-inference-v{VARIANT}", log_prints=True)
def batch_inference_flow(batch_id: int = 0, auto_retrain: bool = False,
                         psi_threshold: float = PSI_THRESHOLD):
    log = get_run_logger()
    state = read_state()
    b = batch_id or state["next_batch"]
    if b > N_BATCHES:
        log.info("Усі пакети оброблено")
        return None

    path = f"data/batches/batch_{b:02d}.csv"
    batch = load_frame(path)
    model, version, tags = load_champion()

    try:
        validate_data(batch, f"batch_{b:02d}")
    except DataValidationError as e:
        Path("data/quarantine").mkdir(exist_ok=True)
        shutil.move(path, f"data/quarantine/batch_{b:02d}.csv")
        log.warning(f"Карантин: {e}")
        STATE.write_text(json.dumps({**state, "next_batch": b + 1}))
        return {"batch": b, "status": "quarantine", "version": version}

    X, _ = split_xy(batch)
    out = batch.assign(prediction=model.predict(X))
    Path("data/predictions").mkdir(exist_ok=True)
    out.to_csv(f"data/predictions/batch_{b:02d}.csv", index=False)

    m = monitor(load_frame("data/reference.csv"), batch, model, tags)
    alert = m["max_psi"] > psi_threshold or m["degradation"] > DEGRADATION

    mlflow.set_experiment(EXPERIMENT + "-monitoring")
    with mlflow.start_run(run_name=f"batch-{b:02d}"):
        mlflow.log_params({"batch": b, "model_version": version,
                           "psi_threshold": psi_threshold})
        mlflow.log_metrics({METRIC: m["metric"], "degradation": m["degradation"],
                            "max_psi": m["max_psi"], "alert": int(alert)})

    retrained = None
    if alert and auto_retrain:
        retrained = training_flow(upto_batch=b, search=False)

    create_markdown_artifact(
        key=f"monitoring-v{VARIANT}",
        markdown=(f"### Пакет {b}, модель v{version}\n\n"
                  f"| {METRIC} | деградація | max PSI | ознака | тривога |\n"
                  "|---|---|---|---|---|\n"
                  f"| {m['metric']:.4f} | {m['degradation']:+.1%} | "
                  f"{m['max_psi']:.3f} | {m['drift_feature']} | "
                  f"{'так' if alert else 'ні'} |"))

    STATE.write_text(json.dumps({**state, "next_batch": b + 1}))
    row = {"batch": b, "status": "ok", "version": version, METRIC: m["metric"],
           "degradation": m["degradation"], "max_psi": m["max_psi"],
           "drift_feature": m["drift_feature"], "alert": alert,
           "promoted": bool(retrained and retrained["promoted"])}
    print(row)
    return row


if __name__ == "__main__":
    if "--serve" in sys.argv:
        batch_inference_flow.serve(name=f"daily-v{VARIANT}", interval=60,
                                   parameters={"auto_retrain": "--retrain" in sys.argv})
    else:
        batch_inference_flow(auto_retrain="--retrain" in sys.argv)