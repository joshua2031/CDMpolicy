"""CDMpolicy: Continuous-Time Distribution Matching distillation of PI0.5 into SmolVLA for LIBERO."""

from .config import LEROBOT_VERSION, ConfigError, load_config

__version__ = "0.1.0"

__all__ = ["ConfigError", "LEROBOT_VERSION", "__version__", "load_config"]
