# src/tasks.py (кроки ML, загорнуті в задачі Prefect)
import time

import mlflow
import pandas as pd
from mlflow import MlflowClient
from prefect import task, get_run_logger

from config import MLFLOW_URI, MODEL_NAME
from ml import build_pipeline, load_schema, score, split_xy, validate_frame

mlflow.set_tracking_uri(MLFLOW_URI)


class DataValidationError(Exception):
    """Дані не відповідають схемі еталону: повторювати спробу немає сенсу."""


@task(retries=3, retry_delay_seconds=1)
def load_frame(path: str) -> pd.DataFrame:
    """Читання CSV. Повтори — на випадок тимчасової недоступності джерела."""
    return pd.read_csv(path)


@task
def validate_data(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Перевірка кадру за схемою еталону. Кидає DataValidationError."""
    log = get_run_logger()
    problems = validate_frame(df, load_schema())
    if problems:
        raise DataValidationError(f"{name}: " + "; ".join(problems))
    log.info(f"{name}: валідація пройдена, рядків {len(df)}")
    return df


@task
def train_candidate(family: str, params: dict,
                    train: pd.DataFrame, valid: pd.DataFrame) -> dict:
    """Навчання одного кандидата і його оцінювання на валідації."""
    Xt, yt = split_xy(train)
    Xv, yv = split_xy(valid)
    model = build_pipeline(family, params, Xt)
    t0 = time.perf_counter()
    model.fit(Xt, yt)
    fit_seconds = time.perf_counter() - t0
    return {"family": family, "params": params, "model": model,
            "score": score(model, Xv, yv), "fit_seconds": fit_seconds}


@task
def load_champion():
    """Чинний чемпіон з реєстру MLflow або (None, None, None), якщо його ще немає."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except Exception:
        return None, None, None
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    return model, int(mv.version), dict(mv.tags)