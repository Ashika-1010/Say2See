"""
Backend selection for Say2See.

Reads SAY2SEE_BACKEND from the environment and returns the appropriate
image generation backend instance.

Environment variable values:
    "mock"  (default) — MockBackend; no ML model, works without a GPU.
    "sd"              — DiffusersBackend with Stable Diffusion 1.5;
                        requires diffusers and a CUDA GPU.

The backend is constructed once at application startup. DiffusersBackend
uses lazy loading: the SD pipeline is not downloaded until the first
generate() call.
"""

import os
import logging

from src.image_generation import MockBackend, DiffusersBackend
from src.image_generation.base_backend import ImageGenerationBackend

logger = logging.getLogger(__name__)

BACKEND_ENV_VAR = "SAY2SEE_BACKEND"
_VALID_VALUES = ("mock", "sd")


def get_backend() -> ImageGenerationBackend:
    """
    Return the configured image generation backend.

    Reads SAY2SEE_BACKEND from the environment (case-insensitive).
    Defaults to MockBackend when the variable is absent or empty.

    Returns:
        An ImageGenerationBackend instance.

    Raises:
        ValueError: if SAY2SEE_BACKEND is set to an unrecognised value.
    """
    raw = os.getenv(BACKEND_ENV_VAR, "mock")
    value = raw.strip().lower()

    if value == "mock":
        logger.info("Backend: MockBackend (local development mode).")
        return MockBackend()

    if value == "sd":
        logger.info("Backend: DiffusersBackend (Stable Diffusion 1.5).")
        return DiffusersBackend()

    raise ValueError(
        f"{BACKEND_ENV_VAR} is set to {raw!r}, which is not recognised. "
        f"Valid values are: {', '.join(_VALID_VALUES)}."
    )


def backend_label(backend: ImageGenerationBackend) -> str:
    """Return a short human-readable label for display in the UI."""
    if isinstance(backend, MockBackend):
        return "⚠️ Mock Backend — no real GPU inference"
    if isinstance(backend, DiffusersBackend):
        return "🚀 Stable Diffusion 1.5 (GPU)"
    return f"Unknown backend: {type(backend).__name__}"
