"""
Abstract base class for image generation backends.

All backends (mock, Stable Diffusion, etc.) must implement generate().
The UI layer depends only on this interface and never imports a concrete
backend directly — it receives one at construction time.
"""

from abc import ABC, abstractmethod
from PIL import Image


class ImageGenerationBackend(ABC):
    """Interface that every image generation backend must satisfy."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = 25,
        guidance_scale: float = 7.5,
        seed: int | None = None,
    ) -> Image.Image:
        """
        Generate an image from a text prompt.

        Args:
            prompt:          The (optionally enhanced) text prompt. Must be a
                             non-empty string.
            negative_prompt: Concepts to suppress in the output. Empty string
                             means no negative guidance.
            steps:           Number of diffusion inference steps. Must be a
                             positive integer.
            guidance_scale:  Classifier-free guidance scale. Must be a positive
                             float.
            seed:            Integer seed for reproducible output. Pass None to
                             let the backend choose a random seed.

        Returns:
            A PIL Image (mode "RGB"). Gradio's gr.Image accepts this directly.

        Raises:
            ValueError:   if prompt is empty/None, steps < 1, or
                          guidance_scale <= 0.
            RuntimeError: if generation fails for a backend-specific reason.
        """
