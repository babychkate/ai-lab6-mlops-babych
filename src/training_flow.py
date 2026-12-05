# src/training_flow.py
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow import MlflowClient
from prefect import flow, get_run_logger, unmapped
from prefect.artifacts import create_table_artifact
from prefect.exceptions import FlowPauseTimeout
from prefect.flow_runs import pause_flow_run
from prefect.input import RunInput
from sklearn.model_selection import train_test_split

from config import (APPROVAL, EXPERIMENT, GATE, MARGIN, METRIC, MODEL_NAME,
                    MODELS, SEED, VARIANT)
from ml import dummy_model, is_better, score, skill, split_xy
from tasks import load_champion, load_frame, train_candidate, validate_data


class Approval(RunInput):
    approve: bool = False
    comment: str = ""


def make_grid(models):
    return [(family, dict(zip(space, values)))
            for family, space in models.items()
            for values in itertools.product(*space.values())]


@flow(name=f"training-v{VARIANT}", log_prints=True)
def training_flow(upto_batch: int = 0, search: bool = True):
    log = get_run_logger()
    ref = validate_data(load_frame("data/reference.csv"), "reference")

    if upto_batch == 0:
        train, valid = train_test_split(ref, test_size=0.25, random_state=SEED)
    else:
        paths = [f"data/batches/batch_{b:02d}.csv" for b in range(1, upto_batch)]
        olds = [load_frame(p) for p in paths if Path(p).exists()]
        train = pd.concat([ref, *olds], ignore_index=True)
        valid = load_frame(f"data/batches/batch_{upto_batch:02d}.csv")

    Xv, yv = split_xy(valid)
    base = score(dummy_model().fit(*split_xy(train)), Xv, yv)

    champion, version, tags = load_champion()
    grid = make_grid(MODELS) if (search or champion is None) \
        else [(tags["family"], json.loads(tags["params"]))]

    futures = train_candidate.map([g[0] for g in grid], [g[1] for g in grid],
                                  unmapped(train), unmapped(valid))
    results = [f.result() for f in futures]

    best = results[0]
    for r in results[1:]:
        if is_better(r["score"], best["score"]):
            best = r

    champ_score = score(champion, Xv, yv) if champion is not None else None
    passed = skill(best["score"], base) >= GATE and (
        champion is None or is_better(best["score"], champ_score, MARGIN))

    decision = "auto"
    if passed and champion is not None and APPROVAL == "manual":
        log.info(f"Претендент {best['score']:.4f} проти чемпіона {champ_score:.4f}: "
                 "натисніть Resume в UI Prefect")
        try:
            answer = pause_flow_run(wait_for_input=Approval, timeout=600)
        except FlowPauseTimeout:
            answer = None
        passed = bool(answer and answer.approve)
        decision = f"manual approve={passed} {answer.comment if answer else 'timeout'}"

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"train-upto-{upto_batch}"):
        mlflow.log_params({"upto_batch": upto_batch, "n_train": len(train),
                           "n_valid": len(valid), "candidates": len(results),
                           "decision": decision[:200]})
        mlflow.log_metrics({f"dummy_{METRIC}": base, f"best_{METRIC}": best["score"],
                            "promoted": int(passed)})
        if champ_score is not None:
            mlflow.log_metric(f"champion_{METRIC}", champ_score)

        for r in results:
            with mlflow.start_run(run_name=r["family"], nested=True):
                mlflow.log_params({"family": r["family"], **r["params"]})
                mlflow.log_metrics({METRIC: r["score"],
                                    "skill": skill(r["score"], base),
                                    "fit_seconds": r["fit_seconds"]})
                if r is best:
                    info = mlflow.sklearn.log_model(
                        r["model"], name="model",
                        serialization_format="cloudpickle")

        new_version = None
        if passed:
            mv = mlflow.register_model(info.model_uri, MODEL_NAME)
            client = MlflowClient()
            for k, v in {"family": best["family"],
                         "params": json.dumps(best["params"]),
                         "val_score": best["score"],
                         "upto_batch": upto_batch}.items():
                client.set_model_version_tag(MODEL_NAME, mv.version, k, str(v))
            client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
            new_version = int(mv.version)

        rows = [{"family": r["family"], "params": json.dumps(r["params"]),
                 METRIC: round(r["score"], 4),
                 "skill": round(skill(r["score"], base), 3),
                 "fit_s": round(r["fit_seconds"], 2)} for r in results]
        create_table_artifact(rows, key=f"candidates-v{VARIANT}",
                              description=f"Кандидати, Dummy {METRIC}={base:.4f}")

    print(f"Dummy={base:.4f} best={best['family']} {best['score']:.4f} "
          f"champion={champ_score} promoted={passed} version={new_version}")
    return {"rows": rows, "dummy": base, "promoted": passed, "version": new_version,
            "old_version": version, "best_score": best["score"],
            "champion_score": champ_score}


if __name__ == "__main__":
    res = training_flow()
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT])
    runs.to_csv("reports/mlflow_runs.csv", index=False)

    df = pd.DataFrame(res["rows"])
    df.to_csv("reports/grid_results.csv", index=False)
    if res["version"]:
        json.dump({"initial_version": res["version"], "next_batch": 1},
                  open("data/state.json", "w"))

    fams = df["family"].unique()
    fig, axes = plt.subplots(1, len(fams), figsize=(5 * len(fams), 4), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        part = df[df["family"] == fam].reset_index(drop=True)
        ax.bar(range(len(part)), part[METRIC])
        labels = ["\n".join(f"{k}={v}" for k, v in json.loads(p).items())
                  for p in part["params"]]
        ax.set_xticks(range(len(part)), labels, fontsize=7)
        ax.axhline(res["dummy"], color="red", ls="--",
                   label=f"Dummy {res['dummy']:.3f}")
        ax.set_title(fam); ax.set_ylabel(METRIC); ax.legend()
    plt.tight_layout(); plt.savefig("reports/figures/02_grid_search.png", dpi=150)