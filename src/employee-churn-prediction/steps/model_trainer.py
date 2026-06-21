import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from typing_extensions import Annotated
from zenml import ArtifactConfig, step
from zenml.logger import get_logger

log = get_logger(__name__)


MODEL_ARTIFACT_NAME = "predictor"


@step
def model_trainer(
    X_train: pd.DataFrame, y_train: pd.DataFrame, model_type: str
) -> Annotated[
    ClassifierMixin,
    ArtifactConfig(name=MODEL_ARTIFACT_NAME, is_model_artifact=True),
]:
    if model_type == "rf":
        model = RandomForestClassifier(
            n_estimators=10,
            min_samples_split=2,
            min_samples_leaf=2,
            max_depth=5,
            random_state=7,
        )
    else:
        raise ValueError(f"Unknown model type {model_type}")

    model.fit(X_train, y_train)
    log.info(f"Training model {model}...")
    return model
