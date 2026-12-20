"""
Mock image generation backend for local development without a GPU.

Generates a deterministic 512×512 RGB placeholder image using only Pillow.
No ML models are loaded. The output depends on both the prompt and the seed,
so identical inputs always produce identical pixel output across processes.

Colour derivation
-----------------
Background colour: SHA-256 of the UTF-8 prompt → first 3 bytes → (R, G, B).
Foreground tint  : seeded random offset applied to each channel.

This means:
  - Same prompt  + same seed  → identical image (deterministic).
  - Same prompt  + diff seed  → same colour, different tint.
  - Diff prompt  + same seed  → different colour and tint.
"""

import hashlib
import random
from PIL import Image, ImageDraw, ImageFont

from .base_backend import ImageGenerationBackend

# Image dimensions — match Stable Diffusion 1.5 default output size.
IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512


def _validate_inputs(
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int | None,
) -> None:
    """Raise ValueError for any invalid parameter."""
    if not prompt or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            "prompt must be a non-empty string, "
            f"got {prompt!r}."
        )
    if not isinstance(steps, int) or steps < 1:
        raise ValueError(
            f"steps must be a positive integer, got {steps!r}."
        )
    if not isinstance(guidance_scale, (int, float)) or guidance_scale <= 0:
        raise ValueError(
            f"guidance_scale must be a positive number, got {guidance_scale!r}."
        )
    if seed is not None and (not isinstance(seed, int) or seed < 0):
        raise ValueError(
            f"seed must be a non-negative integer or None, got {seed!r}."
        )


def _prompt_to_base_colour(prompt: str) -> tuple[int, int, int]:
    """
    Derive a stable (R, G, B) colour from the prompt text using SHA-256.
    The result is identical across Python processes for the same prompt.
    """
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return digest[0], digest[1], digest[2]


def _apply_seed_tint(
    base_colour: tuple[int, int, int],
    seed: int,
) -> tuple[int, int, int]:
    """
    Offset each channel by a small seed-derived amount (+/- 30).
    Keeps the colour recognisably prompt-derived while varying with seed.
    """
    rng = random.Random(seed)
    r = max(0, min(255, base_colour[0] + rng.randint(-30, 30)))
    g = max(0, min(255, base_colour[1] + rng.randint(-30, 30)))
    b = max(0, min(255, base_colour[2] + rng.randint(-30, 30)))
    return r, g, b


def _draw_label(
    draw: ImageDraw.ImageDraw,
    prompt: str,
    seed: int,
    text_colour: tuple[int, int, int],
) -> None:
    """
    Overlay a text label so the mock is visually identifiable in the UI.
    Uses the default PIL bitmap font — no font files required.
    Only prompt and seed are drawn, keeping pixel output deterministic on
    those two inputs alone.
    """
    font = ImageFont.load_default()

    # Truncate long prompts so they fit in the image.
    display_prompt = prompt if len(prompt) <= 55 else prompt[:52] + "..."

    lines = [
        "[MOCK BACKEND]",
        f"Prompt : {display_prompt}",
        f"Seed   : {seed}",
    ]

    x, y = 16, 16
    line_height = 14
    for line in lines:
        draw.text((x, y), line, fill=text_colour, font=font)
        y += line_height


class MockBackend(ImageGenerationBackend):
    """
    Pillow-only mock backend for local development and UI testing.

    Returns a 512×512 RGB image. The image is deterministic: the same
    prompt and seed always produce the same pixels across runs.
    """

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = 25,
        guidance_scale: float = 7.5,
        seed: int | None = None,
    ) -> Image.Image:
        """
        Generate a placeholder image.

        Args:
            prompt:          Non-empty text prompt.
            negative_prompt: Ignored by the mock; accepted for interface compatibility.
            steps:           Must be a positive integer.
            guidance_scale:  Must be a positive number.
            seed:            Non-negative integer, or None for a random seed.

        Returns:
            A 512×512 PIL Image (mode "RGB").

        Raises:
            ValueError: if prompt is empty/None, steps < 1, guidance_scale <= 0,
                        or seed is negative.
        """
        _validate_inputs(prompt, steps, guidance_scale, seed)

        # Resolve seed — if None, pick a reproducible-ish random one.
        if seed is None:
            seed = random.randint(0, 2**31 - 1)

        base_colour = _prompt_to_base_colour(prompt.strip())
        fill_colour = _apply_seed_tint(base_colour, seed)

        # Choose text colour: white on dark backgrounds, black on light ones.
        luminance = 0.299 * fill_colour[0] + 0.587 * fill_colour[1] + 0.114 * fill_colour[2]
        text_colour = (255, 255, 255) if luminance < 128 else (0, 0, 0)

        image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), fill_colour)
        draw = ImageDraw.Draw(image)
        _draw_label(draw, prompt, seed, text_colour)

        return image
