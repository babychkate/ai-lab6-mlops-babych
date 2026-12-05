# src/reliability.py
import hashlib
import inspect
import random
import time
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prefect import flow, get_client, task, unmapped
from prefect.client.schemas.filters import (FlowFilter, FlowFilterName,
                                            FlowRunFilter, FlowRunFilterId)
from prefect.client.schemas.sorting import FlowRunSort
from prefect.runtime import task_run
from sklearn.model_selection import train_test_split

from config import FAIL_RATE, MODELS, SEED, VARIANT
from tasks import load_frame, train_candidate
from training_flow import make_grid

K = 3           # кількість «ненадійних» кроків у потоці
RUNS = 20       # запусків на кожне значення retries
ATTEMPTS = []   # журнал спроб (задачі виконуються в цьому процесі)
RNG = random.Random(SEED)


# ---------------------------------------------------------------- хаос


@task
def flaky_step(name: str, fail_rate: float) -> int:
    ATTEMPTS.append(name)
    if RNG.random() < fail_rate:
        raise ConnectionError(f"{name}: джерело даних тимчасово недоступне")
    time.sleep(0.05)
    return task_run.run_count


@flow(name=f"chaos-v{VARIANT}")
def chaos_flow(retries: int, fail_rate: float = FAIL_RATE):
    step = flaky_step.with_options(retries=retries, retry_delay_seconds=0.2)
    return [step(f"step{i}", fail_rate) for i in range(1, K + 1)]


def chaos_experiment():
    RNG.seed(SEED)
    rows = []
    for r in [0, 1, 2, 3]:
        for i in range(RUNS):
            ATTEMPTS.clear()
            t0 = time.perf_counter()
            state = chaos_flow(r, return_state=True)
            rows.append({"retries": r, "run": i, "ok": state.is_completed(),
                         "attempts": len(ATTEMPTS),
                         "seconds": time.perf_counter() - t0})
    df = pd.DataFrame(rows)
    df.to_csv("reports/chaos_runs.csv", index=False)

    s = df.groupby("retries").agg(success=("ok", "mean"),
                                  attempts=("attempts", "mean"),
                                  seconds=("seconds", "mean")).reset_index()
    s["theory"] = (1 - FAIL_RATE ** (s["retries"] + 1)) ** K
    print(s.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    err = 1.96 * np.sqrt(s["success"] * (1 - s["success"]) / RUNS)
    ax[0].errorbar(s["retries"], s["success"], yerr=err, fmt="o", capsize=4,
                   label=f"експеримент ({RUNS} запусків)")
    ax[0].plot(s["retries"], s["theory"], "--", label="теорія (1 - p^(r+1))^K")
    ax[0].set_xlabel("retries"); ax[0].set_ylabel("частка успішних запусків потоку")
    ax[0].set_ylim(0, 1.05); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_xticks(s["retries"]); ax[1].set_xticks(s["retries"])
    ax[1].bar(s["retries"], s["seconds"])
    ax[1].set_xlabel("retries"); ax[1].set_ylabel("середня тривалість запуску, с")
    plt.tight_layout(); plt.savefig("reports/figures/03_retries.png", dpi=150)


# ---------------------------------------------------------------- кеш

# Політика INPUTS хешує внутрішнє представлення об'єкта, тому два однакові
# DataFrame дають різні ключі і кеш ніколи не влучає. Ключ будуємо явно:
# сімейство, гіперпараметри, хеш ВМІСТУ вибірок і текст функції задачі
# (аналог INPUTS + TASK_SOURCE, але стабільний між запусками).

TRAIN_SOURCE = inspect.getsource(train_candidate.fn)


def frame_hash(df: pd.DataFrame) -> str:
    return hashlib.md5(
        pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()


def candidate_cache_key(context, parameters):
    parts = (parameters["family"],
             sorted(parameters["params"].items()),
             frame_hash(parameters["train"]),
             frame_hash(parameters["valid"]),
             TRAIN_SOURCE)
    return hashlib.md5(repr(parts).encode()).hexdigest()


cached_train = train_candidate.with_options(
    cache_key_fn=candidate_cache_key, cache_expiration=timedelta(days=1),
    persist_result=True)


@flow(name=f"cache-demo-v{VARIANT}")
def cache_demo_flow(refresh: bool = False, valid_seed: int = SEED):
    ref = load_frame("data/reference.csv")
    train, valid = train_test_split(ref, test_size=0.25, random_state=valid_seed)
    grid = make_grid(MODELS)
    step = cached_train.with_options(refresh_cache=refresh)
    futures = step.map([g[0] for g in grid], [g[1] for g in grid],
                       unmapped(train), unmapped(valid))
    return [f.result()["score"] for f in futures]


def cache_experiment():
    runs = [("холодний (refresh)", dict(refresh=True)), ("повторний", {}),
            ("ще раз", {}), ("інший поділ даних", dict(valid_seed=int(time.time())))]
    rows = []
    for name, kw in runs:
        t0 = time.perf_counter()
        cache_demo_flow(**kw)
        rows.append({"run": name, "seconds": time.perf_counter() - t0})
    df = pd.DataFrame(rows)
    df.to_csv("reports/cache_runs.csv", index=False)
    print(df.round(2).to_string(index=False))

    plt.figure(figsize=(7, 4))
    plt.bar(df["run"], df["seconds"],
            color=["tab:gray", "tab:green", "tab:green", "tab:orange"])
    plt.ylabel("тривалість запуску потоку, с")
    plt.tight_layout(); plt.savefig("reports/figures/04_cache.png", dpi=150)


# ---------------------------------------------------------------- Ганта


def gantt(flow_name=f"cache-demo-v{VARIANT}"):
    """Діаграма Ганта задач останнього запуску потоку за даними API Prefect."""
    with get_client(sync_client=True) as client:
        fr = client.read_flow_runs(
            flow_filter=FlowFilter(name=FlowFilterName(any_=[flow_name])),
            sort=FlowRunSort.START_TIME_DESC, limit=1)[0]
        trs = client.read_task_runs(
            flow_run_filter=FlowRunFilter(id=FlowRunFilterId(any_=[fr.id])))
    trs = sorted([t for t in trs if t.start_time], key=lambda t: t.start_time)
    t0 = fr.start_time

    plt.figure(figsize=(9, 0.35 * len(trs) + 1.2))
    for i, t in enumerate(trs):
        start = (t.start_time - t0).total_seconds()
        dur = ((t.end_time or t.start_time) - t.start_time).total_seconds()
        plt.barh(i, max(dur, 0.02), left=start,
                 color="tab:red" if t.state_name == "Failed" else "tab:blue")
    plt.yticks(range(len(trs)), [t.name for t in trs], fontsize=7)
    plt.gca().invert_yaxis()
    plt.xlabel(f"секунди від початку запуску {fr.name}")
    plt.tight_layout(); plt.savefig("reports/figures/05_gantt.png", dpi=150)
    print(f"{fr.name}: {len(trs)} задач, тривалість {fr.total_run_time}")


if __name__ == "__main__":
    chaos_experiment()
    cache_experiment()
    gantt()