# src/experiment.py
"""Експеримент Е4: тайм-аут навчання кандидата і запасна модель.

Порівнюються три пороги тайм-ауту і два виконавці задач: потоковий
(ThreadPoolTaskRunner, усталений) і процесний (ProcessPoolTaskRunner).
Контрольна задача перевіряє, що механізм тайм-ауту налаштовано правильно.
"""
import json
import time

import matplotlib.pyplot as plt
import pandas as pd
from prefect import flow, get_run_logger, task, unmapped
from prefect.task_runners import ProcessPoolTaskRunner
from sklearn.model_selection import train_test_split

from config import METRIC, MODELS, SEED, VARIANT
from ml import is_better
from tasks import load_frame, train_candidate
from training_flow import make_grid

FALLBACK = ("logreg", {"C": 0.1})   # запасна модель: найшвидше сімейство


@flow(name=f"timeout-demo-v{VARIANT}", log_prints=True)
def timeout_flow(timeout_seconds: float = 0.0):
    """timeout_seconds = 0 означає «без тайм-ауту»."""
    log = get_run_logger()
    ref = load_frame("data/reference.csv")
    train, valid = train_test_split(ref, test_size=0.25, random_state=SEED)
    grid = make_grid(MODELS)

    step = (train_candidate if timeout_seconds <= 0
            else train_candidate.with_options(timeout_seconds=timeout_seconds))

    t0 = time.perf_counter()
    states = step.map([g[0] for g in grid], [g[1] for g in grid],
                      unmapped(train), unmapped(valid), return_state=True)

    rows, results = [], []
    for (family, params), st in zip(grid, states):
        ok = st.is_completed()
        r = st.result() if ok else None
        rows.append({"timeout": timeout_seconds, "family": family,
                     "params": json.dumps(params), "state": st.name,
                     "fit_s": round(r["fit_seconds"], 2) if ok else None,
                     METRIC: round(r["score"], 4) if ok else None})
        if ok:
            results.append(r)
    wall = time.perf_counter() - t0

    if results:
        best = results[0]
        for r in results[1:]:
            if is_better(r["score"], best["score"]):
                best = r
        fallback = False
    else:
        log.warning("Усі кандидати перевищили тайм-аут — запасна модель")
        best = train_candidate(FALLBACK[0], FALLBACK[1], train, valid)
        fallback = True

    print(f"timeout={timeout_seconds} вижило={len(results)}/{len(grid)} "
          f"best={best['family']} {best['score']:.4f} "
          f"wall={wall:.2f}s fallback={fallback}")
    return {"timeout": timeout_seconds, "rows": rows, "wall": round(wall, 2),
            "survived": len(results), "total": len(grid),
            "best_family": best["family"], "best_score": best["score"],
            "fallback": fallback}


def run_case(timeout: float, runner: str):
    """Один прогін: заданий тайм-аут і заданий виконавець задач."""
    f = (timeout_flow if runner == "потоки"
         else timeout_flow.with_options(
             task_runner=ProcessPoolTaskRunner(max_workers=4)))
    res = f(timeout)
    res["runner"] = runner
    for r in res["rows"]:
        r["runner"] = runner
    return res


@task(timeout_seconds=0.5)
def slow_python_step(seconds: float = 3.0) -> str:
    """Контроль: та сама конфігурація тайм-ауту, але робота в чистому Python."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        time.sleep(0.01)
    return "завершилась без переривання"


@flow(name=f"timeout-control-v{VARIANT}", log_prints=True)
def timeout_control_flow():
    st = slow_python_step(3.0, return_state=True)
    print(f"Контрольна задача: стан {st.name}")
    return st.name


if __name__ == "__main__":
    base = run_case(0.0, "потоки")
    durations = sorted(r["fit_s"] for r in base["rows"] if r["fit_s"] is not None)
    t_mid = round(durations[len(durations) // 2], 2)      # медіана
    t_low = round(durations[0] * 1.1, 2)                  # трохи більше мінімуму

    cases = [base,
             run_case(t_mid, "потоки"), run_case(t_low, "потоки"),
             run_case(t_mid, "процеси"), run_case(t_low, "процеси")]

    control_state = timeout_control_flow()

    detail = pd.DataFrame([r for c in cases for r in c["rows"]])
    detail.to_csv("reports/experiment_timeout.csv", index=False)
    summary = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"}
                            for c in cases])
    print()
    print(summary.to_string(index=False))
    print(f"\nКонтрольна задача (3 с роботи в Python, тайм-аут 0.5 с): "
          f"стан {control_state}")

    labels = ["\n".join(f"{k}={v}" for k, v in json.loads(r["params"]).items())
              for r in base["rows"]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

    ax[0].bar(range(len(base["rows"])),
              [r["fit_s"] for r in base["rows"]], color="tab:blue")
    ax[0].axhline(t_mid, color="tab:orange", ls="--", label=f"тайм-аут {t_mid} с")
    ax[0].axhline(t_low, color="tab:red", ls=":", label=f"тайм-аут {t_low} с")
    ax[0].set_xticks(range(len(labels)), labels, fontsize=7)
    ax[0].set_ylabel("час навчання, с")
    ax[0].set_title("Тривалість навчання кандидатів (без тайм-ауту)")
    ax[0].legend()

    names = [f"{c['runner']}\n{c['timeout'] or 'без т/а'}" for c in cases]
    colors = ["tab:gray" if c["runner"] == "потоки" else "tab:green" for c in cases]
    ax[1].bar(names, [c["survived"] for c in cases], color=colors)
    ax[1].set_ylabel("кандидатів вижило")
    ax[1].set_ylim(0, len(base["rows"]) + 1)
    ax2 = ax[1].twinx()
    ax2.plot(names, [c["best_score"] for c in cases], "k^--")
    ax2.set_ylabel(f"{METRIC} обраного кандидата")
    for i, c in enumerate(cases):
        ax2.annotate(c["best_family"] + ("\n(запасна)" if c["fallback"] else ""),
                     (i, c["best_score"]), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8)
    ax[1].set_title("Тайм-аут: потоковий і процесний виконавці")

    fig.text(0.5, 0.005,
             f"Контроль: задача з 3 с роботи в чистому Python і тим самим "
             f"тайм-аутом 0.5 с отримала стан {control_state}",
             ha="center", fontsize=9)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig("reports/figures/08_experiment.png", dpi=150)