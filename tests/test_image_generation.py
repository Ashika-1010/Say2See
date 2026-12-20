"""
Unit tests for src/image_generation/.

Covers:
  - Abstract base class enforcement.
  - MockBackend output type, size, and mode.
  - Input validation (prompt, steps, guidance_scale, seed).
  - Deterministic behaviour: same inputs → same pixels.
  - Variance: different inputs → different images.

No ML models are loaded. No GPU required.
"""

import pytest
from PIL import Image

from src.image_generation import ImageGenerationBackend, MockBackend


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _images_are_equal(img_a: Image.Image, img_b: Image.Image) -> bool:
    """Return True if two PIL Images have identical pixel data."""
    if img_a.size != img_b.size or img_a.mode != img_b.mode:
        return False
    return img_a.tobytes() == img_b.tobytes()


# ---------------------------------------------------------------------------
# Abstract base class enforcement
# ---------------------------------------------------------------------------

class TestBackendInterface:
    def test_cannot_instantiate_base_class_directly(self):
        with pytest.raises(TypeError):
            ImageGenerationBackend()

    def test_subclass_missing_generate_raises_on_instantiation(self):
        class IncompleteBackend(ImageGenerationBackend):
            pass

        with pytest.raises(TypeError):
            IncompleteBackend()

    def test_valid_subclass_instantiates(self):
        class MinimalBackend(ImageGenerationBackend):
            def generate(self, prompt, negative_prompt="", steps=25,
                         guidance_scale=7.5, seed=None):
                return Image.new("RGB", (8, 8), (0, 0, 0))

        backend = MinimalBackend()
        assert isinstance(backend, ImageGenerationBackend)

    def test_mock_backend_is_subclass_of_interface(self):
        assert issubclass(MockBackend, ImageGenerationBackend)

    def test_mock_backend_instantiates_without_arguments(self):
        backend = MockBackend()
        assert isinstance(backend, MockBackend)


# ---------------------------------------------------------------------------
# MockBackend output type, size, and mode
# ---------------------------------------------------------------------------

class TestMockBackendOutput:
    def setup_method(self):
        self.backend = MockBackend()

    def test_returns_pil_image(self):
        result = self.backend.generate("a red fox")
        assert isinstance(result, Image.Image)

    def test_image_mode_is_rgb(self):
        result = self.backend.generate("a red fox")
        assert result.mode == "RGB"

    def test_image_width_is_512(self):
        result = self.backend.generate("a red fox")
        assert result.width == 512

    def test_image_height_is_512(self):
        result = self.backend.generate("a red fox")
        assert result.height == 512

    def test_image_has_pixel_data(self):
        result = self.backend.generate("a red fox")
        # 512*512 pixels * 3 bytes (RGB) = 786432 bytes
        assert len(result.tobytes()) == 512 * 512 * 3

    @pytest.mark.parametrize("style_prompt", [
        "a mountain at sunset, photorealistic, realistic textures, natural lighting, high quality",
        "a mountain at sunset, anime art style, detailed illustration, vibrant colors, high quality",
        "a mountain at sunset, 3D render, realistic materials, cinematic lighting, high quality",
        "a mountain at sunset, watercolor painting, soft brush strokes, artistic, high quality",
        "a mountain at sunset, digital artwork, highly detailed, creative composition, high quality",
    ])
    def test_all_five_style_enhanced_prompts_produce_images(self, style_prompt):
        result = self.backend.generate(style_prompt, seed=42)
        assert isinstance(result, Image.Image)
        assert result.size == (512, 512)


# ---------------------------------------------------------------------------
# Prompt validation
# ---------------------------------------------------------------------------

class TestPromptValidation:
    def setup_method(self):
        self.backend = MockBackend()

    def test_empty_prompt_raises_value_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            self.backend.generate("")

    def test_none_prompt_raises_value_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            self.backend.generate(None)

    def test_whitespace_only_prompt_raises_value_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            self.backend.generate("   ")

    def test_valid_prompt_does_not_raise(self):
        result = self.backend.generate("a cat on a mat", seed=1)
        assert isinstance(result, Image.Image)


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------

class TestParameterValidation:
    def setup_method(self):
        self.backend = MockBackend()

    # steps
    def test_steps_zero_raises_value_error(self):
        with pytest.raises(ValueError, match="steps"):
            self.backend.generate("a cat", steps=0)

    def test_steps_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="steps"):
            self.backend.generate("a cat", steps=-1)

    def test_steps_one_is_valid(self):
        result = self.backend.generate("a cat", steps=1, seed=1)
        assert isinstance(result, Image.Image)

    def test_steps_large_value_is_valid(self):
        result = self.backend.generate("a cat", steps=150, seed=1)
        assert isinstance(result, Image.Image)

    # guidance_scale
    def test_guidance_scale_zero_raises_value_error(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            self.backend.generate("a cat", guidance_scale=0)

    def test_guidance_scale_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            self.backend.generate("a cat", guidance_scale=-1.0)

    def test_guidance_scale_small_positive_is_valid(self):
        result = self.backend.generate("a cat", guidance_scale=0.1, seed=1)
        assert isinstance(result, Image.Image)

    # seed
    def test_seed_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="seed"):
            self.backend.generate("a cat", seed=-1)

    def test_seed_zero_is_valid(self):
        result = self.backend.generate("a cat", seed=0)
        assert isinstance(result, Image.Image)

    def test_seed_large_value_is_valid(self):
        result = self.backend.generate("a cat", seed=2**31 - 1)
        assert isinstance(result, Image.Image)

    def test_seed_none_is_valid(self):
        result = self.backend.generate("a cat", seed=None)
        assert isinstance(result, Image.Image)

    # negative_prompt
    def test_negative_prompt_empty_string_is_valid(self):
        result = self.backend.generate("a cat", negative_prompt="", seed=1)
        assert isinstance(result, Image.Image)

    def test_negative_prompt_non_empty_is_valid(self):
        result = self.backend.generate("a cat", negative_prompt="blurry, low quality", seed=1)
        assert isinstance(result, Image.Image)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def setup_method(self):
        self.backend = MockBackend()

    def test_same_prompt_same_seed_produces_identical_images(self):
        img1 = self.backend.generate("a golden retriever on a beach", seed=42)
        img2 = self.backend.generate("a golden retriever on a beach", seed=42)
        assert _images_are_equal(img1, img2)

    def test_same_prompt_same_seed_with_different_other_params_still_identical(self):
        # negative_prompt, steps, guidance_scale do not affect pixel output in mock.
        img1 = self.backend.generate(
            "a golden retriever", negative_prompt="", steps=20,
            guidance_scale=7.0, seed=99,
        )
        img2 = self.backend.generate(
            "a golden retriever", negative_prompt="blurry", steps=50,
            guidance_scale=9.0, seed=99,
        )
        assert _images_are_equal(img1, img2)

    def test_different_seeds_same_prompt_produce_different_images(self):
        img1 = self.backend.generate("a cat", seed=1)
        img2 = self.backend.generate("a cat", seed=2)
        assert not _images_are_equal(img1, img2)

    def test_different_prompts_same_seed_produce_different_images(self):
        img1 = self.backend.generate("a cat", seed=42)
        img2 = self.backend.generate("a dog", seed=42)
        assert not _images_are_equal(img1, img2)

    def test_none_seed_still_returns_a_valid_image(self):
        result = self.backend.generate("a cat", seed=None)
        assert isinstance(result, Image.Image)
        assert result.size == (512, 512)

    def test_determinism_holds_across_two_separate_backend_instances(self):
        backend_a = MockBackend()
        backend_b = MockBackend()
        img1 = backend_a.generate("a mountain lake", seed=7)
        img2 = backend_b.generate("a mountain lake", seed=7)
        assert _images_are_equal(img1, img2)
