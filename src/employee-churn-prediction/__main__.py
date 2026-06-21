import pathlib

import hydra
from config import ProjectConfig
from hydra.core.config_store import ConfigStore
from zenml.logger import get_logger

cs = ConfigStore.instance()
cs.store(name="config", node=ProjectConfig)

logger = get_logger(__name__)

Module = __import__("pipelines")


def get_config_path(config_path):
    project_root_dir = pathlib.Path(__file__).parent.parent.parent
    return str(project_root_dir.joinpath(config_path))


@hydra.main(version_base="1.3", config_path="../../conf", config_name="configuration")
def main(
    config: ProjectConfig,
):
    logger.info("Start")

    for pipeline_config in config.pipelines:
        logger.info(f"Running {pipeline_config.name} pipeline")
        pipeline_args = {
            "enable_cache": pipeline_config.enable_cache,
            "config_path": get_config_path(pipeline_config.config_path),
        }

        module = __import__(pipeline_config.source.module)
        pipeline = getattr(module, pipeline_config.source.function)

        pipeline.with_options(**pipeline_args)(**pipeline_config.parameters)
    logger.info("Done")


if __name__ == "__main__":
    main()
