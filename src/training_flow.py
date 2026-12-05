# src/training_flow.py (версія кроку 3)
from prefect import flow
from sklearn.model_selection import train_test_split

from config import MODELS, SEED, VARIANT
from ml import dummy_model, score, split_xy
from tasks import load_frame, train_candidate, validate_data


@flow(name=f"training-v{VARIANT}", log_prints=True)
def training_flow(path: str = "data/reference.csv"):
    ref = validate_data(load_frame(path), path)
    train, valid = train_test_split(ref, test_size=0.25, random_state=SEED)
    family = next(iter(MODELS))
    params = {k: v[0] for k, v in MODELS[family].items()}
    r = train_candidate(family, params, train, valid)
    base = score(dummy_model().fit(*split_xy(train)), *split_xy(valid))
    print(f"Dummy: {base:.4f}; {family} {params}: {r['score']:.4f}")


if __name__ == "__main__":
    training_flow()