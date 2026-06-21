import pandas as pd
from typing_extensions import Annotated
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def data_loader(path) -> Annotated[pd.DataFrame, "dataset"]:
    logger.info(f"Loading data from {path}")
    raw_data = pd.read_csv(path)
    return raw_data
