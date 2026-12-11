"""``tolomeo gain``: the configuration of its YAML file and the pipeline that runs it."""

from .config import GainConfig
from .pipeline import GainPipeline

__all__ = ["GainConfig", "GainPipeline"]
