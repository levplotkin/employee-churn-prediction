from typing import List, Optional

from steps.data_loader import data_loader
from steps.data_splitter import data_splitter
from steps.drop_columns import drop
from steps.encoding import encoding
from steps.scaling import scaling
from steps.target import get_target
from zenml import pipeline
from zenml.logger import get_logger

logger = get_logger(__name__)


@pipeline
def feature_engineering(
    source: dict = None,
    test_size: float = 0.2,
    drop_columns: Optional[List[str]] = None,
    target: Optional[str] = "target",
    random_state: int = 17,
):
    logger.info("Feature Engineering Pipeline")

    raw_data = data_loader(source.get("path"))
    encoded = encoding(raw_data)
    scaled = scaling(encoded, target)
    # drop_na: Optional[bool] = None,
    # normalize: Optional[bool] = None,
    y = get_target(encoded, target)
    X = drop(scaled, drop_columns)
    X_train, X_test, y_train, y_test = data_splitter(X, y, test_size, random_state)

    logger.info("Feature Engineering Pipeline completed.")

    return X_train, X_test, y_train, y_test
