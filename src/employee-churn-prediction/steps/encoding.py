import pandas as pd
from sklearn.preprocessing import LabelEncoder
from typing_extensions import Annotated
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def encoding(data: pd.DataFrame) -> Annotated[pd.DataFrame, "LabelEncoder"]:
    le = LabelEncoder()
    logger.info("Label Encoding will be used for columns with 2 or less unique values")
    le_count = 0
    for col in data.columns[1:]:
        if data[col].dtype == "object" and len(list(data[col].unique())) <= 2:
            le.fit(data[col])
            data[col] = le.transform(data[col])
            le_count += 1
    logger.info("convert rest of categorical variable into dummy")
    data = pd.get_dummies(data, drop_first=True)
    return data
