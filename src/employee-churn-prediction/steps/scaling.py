import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing_extensions import Annotated
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def scaling(data: pd.DataFrame, target) -> Annotated[pd.DataFrame, "MinMaxScaler"]:
    scaler = MinMaxScaler(feature_range=(0, 5))
    HR_col = list(data.columns)
    HR_col.remove(target)
    for col in HR_col:
        data[col] = data[col].astype(float)
        data[[col]] = scaler.fit_transform(data[[col]])
    data[target] = pd.to_numeric(data[target], downcast="float")
    return data
