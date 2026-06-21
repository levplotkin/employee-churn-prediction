from steps.model_evaluator import model_evaluator
from steps.model_trainer import model_trainer, MODEL_ARTIFACT_NAME
from zenml import pipeline
from zenml.client import Client
from zenml.logger import get_logger

logger = get_logger(__name__)


@pipeline
def training(
    model_type: str = "sgd",
):
    logger.info("Starting training pipeline...")
    client = Client()
    X_train = client.get_artifact_version(name_id_or_prefix="X_train")
    y_train = client.get_artifact_version(name_id_or_prefix="y_train")

    X_test = client.get_artifact_version(name_id_or_prefix="X_test")
    y_test = client.get_artifact_version(name_id_or_prefix="y_test")

    model = model_trainer(X_train, y_train, model_type)

    test_score = model_evaluator(
        model, X_test, y_test, X_train, y_train, MODEL_ARTIFACT_NAME
    )

    logger.info("Training pipeline completed.")

    return test_score
    # model_promoter(accuracy=acc)
