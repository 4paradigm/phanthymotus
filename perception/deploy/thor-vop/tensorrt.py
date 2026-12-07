"""Expose NVIDIA's CUDA 12 Python bindings without the PyPI runtime libraries."""
from tensorrt_bindings import *  # noqa: F403
from tensorrt_bindings import __version__ as __version__
