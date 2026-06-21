import pandas as pd
from sklearn.base import ClassifierMixin
from zenml import log_artifact_metadata, step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def model_evaluator(
    model: ClassifierMixin,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    mode_name: str,
) -> float:
    trn_acc = model.score(
        X_train,
        y_train,
    )
    tst_acc = model.score(
        X_test,
        y_test,
    )
    logger.info(f"Train accuracy={trn_acc * 100:.2f}%")
    logger.info(f"Test accuracy={tst_acc * 100:.2f}%")

    log_artifact_metadata(
        metadata={
            "train_accuracy": float(trn_acc),
            "test_accuracy": float(tst_acc),
        },
        artifact_name=mode_name,
    )
    return float(tst_acc)
