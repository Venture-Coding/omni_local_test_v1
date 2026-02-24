# Makes /src a proper Python package
from .pipeline import OmniPipeline
from .config import get_config, PipelineConfig

__all__ = ["OmniPipeline", "get_config", "PipelineConfig"]
