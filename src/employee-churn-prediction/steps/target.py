import pandas as pd
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def get_target(data: pd.DataFrame | pd.Series, target: str):
    return pd.DataFrame(data, columns=[target]).copy()
