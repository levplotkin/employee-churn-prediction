import pandas as pd
from typing_extensions import Annotated
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def drop(data: pd.DataFrame, columns: list[str]) -> Annotated[pd.DataFrame, "drop"]:
    data.drop(
        columns,
        axis=1,
        inplace=True,
    )
    return data
