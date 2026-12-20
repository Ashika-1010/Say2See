"""
Stable Diffusion 1.5 backend using Hugging Face Diffusers.

All heavy imports (torch, diffusers) are deferred so that importing this
module — or MockBackend — does not load the ML stack. torch is imported
inside __init__() (needed for device/dtype resolution at construction).
diffusers is imported inside _load_pipeline(), which runs only on the
first generate() call.

Configuration:
    model  : stable-diffusion-v1-5/stable-diffusion-v1-5
    dtype  : float16 on CUDA, float32 on CPU
    extras : attention slicing enabled on CUDA to reduce VRAM usage
"""

import logging
import math
import random
from typing import Optional

from PIL import Image

from .base_backend import ImageGenerationBackend

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared input validation (mirrors MockBackend contract).
# ---------------------------------------------------------------------------

def _validate_inputs(
    prompt: str,
    negative_prompt: str,
    steps: int,
    guidance_scale: float,
    seed: Optional[int],
) -> None:
    """Raise ValueError for any invalid parameter."""
    if not prompt or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            f"prompt must be a non-empty string, got {prompt!r}."
        )
    if not isinstance(negative_prompt, str):
        raise ValueError(
            f"negative_prompt must be a string, got {type(negative_prompt).__name__!r}."
        )
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError(
            f"steps must be a positive integer, got {steps!r}."
        )
    if (
        not isinstance(guidance_scale, (int, float))
        or isinstance(guidance_scale, bool)
        or not math.isfinite(guidance_scale)
        or guidance_scale <= 0
    ):
        raise ValueError(
            f"guidance_scale must be a finite positive number, got {guidance_scale!r}."
        )
    if seed is not None and (
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
    ):
        raise ValueError(
            f"seed must be a non-negative integer or None, got {seed!r}."
        )


# ---------------------------------------------------------------------------
# DiffusersBackend
# ---------------------------------------------------------------------------

class DiffusersBackend(ImageGenerationBackend):
    """
    Stable Diffusion 1.5 backend via Hugging Face Diffusers.

    The pipeline is loaded lazily on the first generate() call and cached
    for all subsequent calls. No network access or model files are needed
    at import time. torch is imported at construction; diffusers is imported
    only when _load_pipeline() first runs.

    Usage:
        backend = DiffusersBackend()           # no model loaded yet
        image   = backend.generate("a cat")    # loads pipeline on first call

    Args:
        model_id: Hugging Face repo ID. Defaults to SD 1.5.
        device:   "cuda" or "cpu". Defaults to auto-detection.
                  Requesting "cuda" on a machine without CUDA raises
                  RuntimeError immediately at construction time.
    """

    MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        # torch is imported here — not at module level — so that importing
        # DiffusersBackend (or MockBackend via __init__.py) does not load
        # the full PyTorch stack until a backend is actually constructed.
        import torch

        self._pipeline = None

        # --- model_id validation ---
        # None means "not supplied" → use the class default.
        # Any other value must be a non-empty, non-whitespace string.
        if model_id is None:
            self.model_id: str = self.MODEL_ID
        elif not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(
                f"model_id must be a non-empty string, got {model_id!r}."
            )
        else:
            self.model_id = model_id

        # --- Device selection ---
        if device is not None:
            if device not in ("cuda", "cpu"):
                raise ValueError(
                    f"device must be 'cuda' or 'cpu', got {device!r}."
                )
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "Device 'cuda' was requested but CUDA is not available "
                    "on this machine. Use device='cpu' or omit the argument "
                    "for automatic selection."
                )
            self.device: str = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32

        logger.info(
            "DiffusersBackend configured: model=%s device=%s dtype=%s "
            "(pipeline not loaded yet)",
            self.model_id, self.device, self.torch_dtype,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """True if the Stable Diffusion pipeline has been loaded."""
        return self._pipeline is not None

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = 25,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
    ) -> Image.Image:
        """
        Generate an image using Stable Diffusion 1.5.

        The pipeline is loaded on the first call and reused thereafter.

        Args:
            prompt:          Non-empty text prompt.
            negative_prompt: Concepts to suppress. Empty string disables it.
            steps:           Positive integer inference steps.
            guidance_scale:  Finite positive guidance scale.
            seed:            Non-negative integer, or None for a random seed.

        Returns:
            A PIL Image (mode "RGB"), 512×512 by default.

        Raises:
            ValueError:   if any input is invalid (checked before loading).
            RuntimeError: if Diffusers is not installed, the model cannot be
                          loaded, or inference fails.
        """
        import torch  # already imported in __init__, but re-imported here
                      # so generate() works even if called on an instance
                      # that was constructed in a different scope.

        _validate_inputs(prompt, negative_prompt, steps, guidance_scale, seed)

        if seed is None:
            seed = random.randint(0, 2**31 - 1)

        try:
            if self._pipeline is None:
                self._load_pipeline()

            generator = torch.Generator(device=self.device).manual_seed(seed)

            result = self._pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            return result.images[0]

        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Image generation failed for prompt {prompt!r}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load_pipeline(self) -> None:
        """
        Load and configure the Stable Diffusion pipeline.

        Called automatically by generate() on first use.
        diffusers is imported here — the first and only place it is needed.

        Raises:
            RuntimeError: if diffusers is not installed, or the model
                          cannot be loaded from the Hub.
        """
        try:
            from diffusers import StableDiffusionPipeline
        except ImportError as exc:
            raise RuntimeError(
                "The 'diffusers' package is not installed. "
                "Install it in your Colab environment with:\n"
                "    pip install diffusers accelerate\n"
                "Do not install it locally unless you have a CUDA GPU."
            ) from exc

        logger.info("Loading pipeline %s on %s ...", self.model_id, self.device)

        try:
            pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.torch_dtype,
            )
            pipe = pipe.to(self.device)

            if self.device == "cuda":
                pipe.enable_attention_slicing()
                logger.info("Attention slicing enabled.")

            self._pipeline = pipe
            logger.info("Pipeline loaded successfully.")

        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model {self.model_id!r}: {exc}"
            ) from exc
