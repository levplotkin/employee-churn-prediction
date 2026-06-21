from dataclasses import dataclass


@dataclass
class Dataset:
    path: str
    name: str
    versioned: bool
    source: str


@dataclass
class PipelineSourceCode:
    function: str
    module: str


@dataclass
class Pipeline:
    name: str
    source: PipelineSourceCode
    enable_cache: bool
    config_path: str
    function: str
    parameters: dict


@dataclass
class ProjectConfig:
    dataset: Dataset
    pipelines: list[Pipeline]
    data_dir: str
    logs_dir: str
