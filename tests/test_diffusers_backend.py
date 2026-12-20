"""
Unit tests for src/image_generation/diffusers_backend.py.

All tests are mock-based. No model is downloaded, no GPU is used,
and Diffusers does not need to be installed for the test suite to run.

Mocking strategy
----------------
diffusers is not a module-level name in diffusers_backend.py, so it cannot
be patched via patch("src...StableDiffusionPipeline"). Instead:

  - To inject a mock pipeline class during load:
        fake_diffusers = MagicMock()
        fake_diffusers.StableDiffusionPipeline = mock_cls
        with patch.dict("sys.modules", {"diffusers": fake_diffusers}):
            backend._load_pipeline()

  - To simulate diffusers absent:
        with patch.dict("sys.modules", {"diffusers": None}):
            backend._load_pipeline()   # raises RuntimeError

  - To control CUDA availability (torch is imported inside __init__):
        with patch("torch.cuda.is_available", return_value=False):
            backend = DiffusersBackend()

  - To pre-load a pipeline without touching the import machinery:
        backend._pipeline = mock_pipe   # direct injection
"""

import sys
import pytest
from unittest.mock import MagicMock, patch
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_pipeline(image: Image.Image | None = None) -> MagicMock:
    """Return a mock that behaves like a loaded StableDiffusionPipeline."""
    if image is None:
        image = Image.new("RGB", (512, 512), (100, 150, 200))

    mock_result = MagicMock()
    mock_result.images = [image]

    mock_pipe = MagicMock()
    mock_pipe.return_value = mock_result
    mock_pipe.to.return_value = mock_pipe          # pipe.to(device) returns pipe
    mock_pipe.enable_attention_slicing = MagicMock()
    return mock_pipe


def _make_mock_pipeline_class(pipe: MagicMock | None = None) -> MagicMock:
    """Return a mock class whose from_pretrained() returns pipe."""
    if pipe is None:
        pipe = _make_mock_pipeline()
    mock_cls = MagicMock()
    mock_cls.from_pretrained.return_value = pipe
    return mock_cls


def _fake_diffusers(mock_cls: MagicMock) -> MagicMock:
    """Return a fake diffusers module whose StableDiffusionPipeline is mock_cls."""
    fake = MagicMock()
    fake.StableDiffusionPipeline = mock_cls
    return fake


def _make_cpu_backend(**kwargs):
    """Construct a DiffusersBackend on CPU without touching CUDA detection."""
    from src.image_generation.diffusers_backend import DiffusersBackend
    return DiffusersBackend(device="cpu", **kwargs)


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------

class TestDiffusersBackendInstantiation:
    def test_instantiates_without_arguments(self):
        with patch("torch.cuda.is_available", return_value=False):
            from src.image_generation.diffusers_backend import DiffusersBackend
            backend = DiffusersBackend()
        assert backend is not None

    def test_is_loaded_false_after_construction(self):
        backend = _make_cpu_backend()
        assert backend.is_loaded is False

    def test_pipeline_is_none_after_construction(self):
        backend = _make_cpu_backend()
        assert backend._pipeline is None

    def test_accepts_custom_model_id(self):
        backend = _make_cpu_backend(model_id="org/custom-model")
        assert backend.model_id == "org/custom-model"

    def test_default_model_id_is_sd15(self):
        backend = _make_cpu_backend()
        assert backend.model_id == "stable-diffusion-v1-5/stable-diffusion-v1-5"

    def test_accepts_explicit_cpu_device(self):
        backend = _make_cpu_backend()
        assert backend.device == "cpu"

    def test_invalid_device_raises_value_error(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with pytest.raises(ValueError, match="device"):
            DiffusersBackend(device="mps")

    def test_cuda_requested_but_unavailable_raises_runtime_error(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with patch("torch.cuda.is_available", return_value=False):
            with pytest.raises(RuntimeError, match="CUDA is not available"):
                DiffusersBackend(device="cuda")

    def test_cuda_requested_and_available_succeeds(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with patch("torch.cuda.is_available", return_value=True):
            backend = DiffusersBackend(device="cuda")
        assert backend.device == "cuda"

    def test_no_model_download_on_construction(self):
        # diffusers must not be touched at all during construction.
        mock_cls = _make_mock_pipeline_class()
        fake = _fake_diffusers(mock_cls)
        with patch.dict("sys.modules", {"diffusers": fake}):
            backend = _make_cpu_backend()
        mock_cls.from_pretrained.assert_not_called()


# ---------------------------------------------------------------------------
# Device and dtype selection
# ---------------------------------------------------------------------------

class TestDeviceAndDtype:
    def test_cpu_device_gives_float32(self):
        import torch
        backend = _make_cpu_backend()
        assert backend.torch_dtype == torch.float32

    def test_cuda_device_gives_float16(self):
        import torch
        from src.image_generation.diffusers_backend import DiffusersBackend
        with patch("torch.cuda.is_available", return_value=True):
            backend = DiffusersBackend(device="cuda")
        assert backend.torch_dtype == torch.float16

    def test_auto_selects_cpu_when_cuda_unavailable(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with patch("torch.cuda.is_available", return_value=False):
            backend = DiffusersBackend()
        assert backend.device == "cpu"

    def test_auto_selects_cuda_when_available(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with patch("torch.cuda.is_available", return_value=True):
            backend = DiffusersBackend()
        assert backend.device == "cuda"

    def test_float32_passed_to_from_pretrained_on_cpu(self):
        import torch
        mock_cls = _make_mock_pipeline_class()
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend._load_pipeline()
        _, kwargs = mock_cls.from_pretrained.call_args
        assert kwargs["torch_dtype"] == torch.float32

    def test_float16_passed_to_from_pretrained_on_cuda(self):
        import torch
        from src.image_generation.diffusers_backend import DiffusersBackend
        mock_cls = _make_mock_pipeline_class()
        with patch("torch.cuda.is_available", return_value=True):
            backend = DiffusersBackend(device="cuda")
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend._load_pipeline()
        _, kwargs = mock_cls.from_pretrained.call_args
        assert kwargs["torch_dtype"] == torch.float16


# ---------------------------------------------------------------------------
# Lazy loading and pipeline caching
# ---------------------------------------------------------------------------

class TestLazyLoading:
    def test_pipeline_not_loaded_at_construction(self):
        mock_cls = _make_mock_pipeline_class()
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend = _make_cpu_backend()
        mock_cls.from_pretrained.assert_not_called()

    def test_pipeline_loaded_on_first_generate(self):
        mock_cls = _make_mock_pipeline_class()
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend.generate("a cat", seed=1)
        mock_cls.from_pretrained.assert_called_once()

    def test_pipeline_loaded_only_once_across_multiple_calls(self):
        mock_cls = _make_mock_pipeline_class()
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend.generate("a cat", seed=1)
            backend.generate("a dog", seed=2)
            backend.generate("a fish", seed=3)
        assert mock_cls.from_pretrained.call_count == 1

    def test_is_loaded_becomes_true_after_generate(self):
        mock_cls = _make_mock_pipeline_class()
        backend = _make_cpu_backend()
        assert backend.is_loaded is False
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend.generate("a cat", seed=1)
        assert backend.is_loaded is True


# ---------------------------------------------------------------------------
# Attention slicing
# ---------------------------------------------------------------------------

class TestAttentionSlicing:
    def test_attention_slicing_enabled_on_cuda(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        mock_pipe = _make_mock_pipeline()
        mock_cls = _make_mock_pipeline_class(mock_pipe)
        with patch("torch.cuda.is_available", return_value=True):
            backend = DiffusersBackend(device="cuda")
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend._load_pipeline()
        mock_pipe.enable_attention_slicing.assert_called_once()

    def test_attention_slicing_not_called_on_cpu(self):
        mock_pipe = _make_mock_pipeline()
        mock_cls = _make_mock_pipeline_class(mock_pipe)
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend._load_pipeline()
        mock_pipe.enable_attention_slicing.assert_not_called()


# ---------------------------------------------------------------------------
# Pipeline call parameters
# ---------------------------------------------------------------------------

class TestPipelineParameters:
    def _loaded_backend(self, mock_pipe=None):
        """Return a DiffusersBackend with a mock pipeline already loaded."""
        backend = _make_cpu_backend()
        if mock_pipe is None:
            mock_pipe = _make_mock_pipeline()
        backend._pipeline = mock_pipe
        return backend, mock_pipe

    def test_prompt_forwarded_correctly(self):
        backend, mock_pipe = self._loaded_backend()
        backend.generate("a golden retriever", seed=1)
        kwargs = mock_pipe.call_args[1]
        assert kwargs["prompt"] == "a golden retriever"

    def test_negative_prompt_forwarded(self):
        backend, mock_pipe = self._loaded_backend()
        backend.generate("a cat", negative_prompt="blurry", seed=1)
        kwargs = mock_pipe.call_args[1]
        assert kwargs["negative_prompt"] == "blurry"

    def test_empty_negative_prompt_forwarded(self):
        backend, mock_pipe = self._loaded_backend()
        backend.generate("a cat", negative_prompt="", seed=1)
        kwargs = mock_pipe.call_args[1]
        assert kwargs["negative_prompt"] == ""

    def test_steps_forwarded_as_num_inference_steps(self):
        backend, mock_pipe = self._loaded_backend()
        backend.generate("a cat", steps=30, seed=1)
        kwargs = mock_pipe.call_args[1]
        assert kwargs["num_inference_steps"] == 30

    def test_guidance_scale_forwarded(self):
        backend, mock_pipe = self._loaded_backend()
        backend.generate("a cat", guidance_scale=8.5, seed=1)
        kwargs = mock_pipe.call_args[1]
        assert kwargs["guidance_scale"] == 8.5

    def test_generator_passed_when_seed_provided(self):
        backend, mock_pipe = self._loaded_backend()
        backend.generate("a cat", seed=42)
        kwargs = mock_pipe.call_args[1]
        assert "generator" in kwargs

    def test_generator_passed_when_seed_is_none(self):
        backend, mock_pipe = self._loaded_backend()
        backend.generate("a cat", seed=None)
        kwargs = mock_pipe.call_args[1]
        assert "generator" in kwargs

    def test_model_id_passed_to_from_pretrained(self):
        mock_cls = _make_mock_pipeline_class()
        backend = _make_cpu_backend(model_id="myorg/mymodel")
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            backend._load_pipeline()
        args, _ = mock_cls.from_pretrained.call_args
        assert args[0] == "myorg/mymodel"


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class TestReturnType:
    def test_generate_returns_pil_image(self):
        backend = _make_cpu_backend()
        backend._pipeline = _make_mock_pipeline()
        result = backend.generate("a cat", seed=1)
        assert isinstance(result, Image.Image)

    def test_returned_image_is_rgb(self):
        backend = _make_cpu_backend()
        backend._pipeline = _make_mock_pipeline()
        result = backend.generate("a cat", seed=1)
        assert result.mode == "RGB"

    def test_generate_returns_first_image_from_pipeline(self):
        expected = Image.new("RGB", (512, 512), (200, 100, 50))
        backend = _make_cpu_backend()
        backend._pipeline = _make_mock_pipeline(expected)
        result = backend.generate("a cat", seed=1)
        assert result is expected


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestInputValidation:
    def setup_method(self):
        self.backend = _make_cpu_backend()
        self.backend._pipeline = _make_mock_pipeline()

    def test_empty_prompt_raises_value_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            self.backend.generate("")

    def test_none_prompt_raises_value_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            self.backend.generate(None)

    def test_whitespace_prompt_raises_value_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            self.backend.generate("   ")

    def test_steps_zero_raises_value_error(self):
        with pytest.raises(ValueError, match="steps"):
            self.backend.generate("a cat", steps=0)

    def test_steps_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="steps"):
            self.backend.generate("a cat", steps=-5)

    def test_steps_float_raises_value_error(self):
        with pytest.raises(ValueError, match="steps"):
            self.backend.generate("a cat", steps=25.0)

    def test_guidance_scale_zero_raises_value_error(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            self.backend.generate("a cat", guidance_scale=0)

    def test_guidance_scale_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            self.backend.generate("a cat", guidance_scale=-1.0)

    def test_guidance_scale_nan_raises_value_error(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            self.backend.generate("a cat", guidance_scale=float("nan"))

    def test_guidance_scale_inf_raises_value_error(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            self.backend.generate("a cat", guidance_scale=float("inf"))

    def test_seed_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="seed"):
            self.backend.generate("a cat", seed=-1)

    def test_seed_float_raises_value_error(self):
        with pytest.raises(ValueError, match="seed"):
            self.backend.generate("a cat", seed=1.5)

    def test_seed_zero_is_valid(self):
        result = self.backend.generate("a cat", seed=0)
        assert isinstance(result, Image.Image)

    def test_seed_none_is_valid(self):
        result = self.backend.generate("a cat", seed=None)
        assert isinstance(result, Image.Image)

    def test_valid_inputs_do_not_raise(self):
        result = self.backend.generate(
            "a mountain at sunset",
            negative_prompt="blurry",
            steps=20,
            guidance_scale=7.5,
            seed=42,
        )
        assert isinstance(result, Image.Image)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    def test_diffusers_not_installed_raises_runtime_error(self):
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": None}):
            with pytest.raises(RuntimeError, match="diffusers"):
                backend.generate("a cat", seed=1)

    def test_diffusers_not_installed_message_mentions_pip(self):
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": None}):
            with pytest.raises(RuntimeError, match="pip install"):
                backend.generate("a cat", seed=1)

    def test_load_failure_raises_runtime_error(self):
        mock_cls = MagicMock()
        mock_cls.from_pretrained.side_effect = OSError("model not found")
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            with pytest.raises(RuntimeError, match="Failed to load model"):
                backend.generate("a cat", seed=1)

    def test_load_failure_chains_original_exception(self):
        original = OSError("model not found")
        mock_cls = MagicMock()
        mock_cls.from_pretrained.side_effect = original
        backend = _make_cpu_backend()
        with patch.dict("sys.modules", {"diffusers": _fake_diffusers(mock_cls)}):
            with pytest.raises(RuntimeError) as exc_info:
                backend.generate("a cat", seed=1)
        assert exc_info.value.__cause__ is original

    def test_inference_failure_raises_runtime_error(self):
        mock_pipe = _make_mock_pipeline()
        mock_pipe.side_effect = Exception("CUDA out of memory")
        backend = _make_cpu_backend()
        backend._pipeline = mock_pipe
        with pytest.raises(RuntimeError, match="Image generation failed"):
            backend.generate("a cat", seed=1)

    def test_inference_failure_chains_original_exception(self):
        original = Exception("CUDA out of memory")
        mock_pipe = _make_mock_pipeline()
        mock_pipe.side_effect = original
        backend = _make_cpu_backend()
        backend._pipeline = mock_pipe
        with pytest.raises(RuntimeError) as exc_info:
            backend.generate("a cat", seed=1)
        assert exc_info.value.__cause__ is original

    def test_value_error_from_validation_not_wrapped(self):
        backend = _make_cpu_backend()
        backend._pipeline = _make_mock_pipeline()
        try:
            backend.generate("")
        except Exception as e:
            assert type(e) is ValueError, f"Expected ValueError, got {type(e)}"


# ---------------------------------------------------------------------------
# Confirm MockBackend is unaffected
# ---------------------------------------------------------------------------

class TestMockBackendUnaffected:
    def test_mock_backend_still_importable(self):
        from src.image_generation import MockBackend
        assert MockBackend is not None

    def test_mock_backend_still_generates(self):
        from src.image_generation import MockBackend
        result = MockBackend().generate("a cat", seed=42)
        assert isinstance(result, Image.Image)
        assert result.size == (512, 512)

    def test_mock_backend_works_with_diffusers_absent(self):
        # MockBackend must work even when sys.modules["diffusers"] is None.
        with patch.dict("sys.modules", {"diffusers": None}):
            from src.image_generation import MockBackend
            result = MockBackend().generate("a cat", seed=1)
        assert isinstance(result, Image.Image)

# ---------------------------------------------------------------------------
# negative_prompt validation (new in validation fix)
# ---------------------------------------------------------------------------

class TestNegativePromptValidation:
    def setup_method(self):
        self.backend = _make_cpu_backend()
        self.backend._pipeline = _make_mock_pipeline()

    def test_empty_string_is_valid(self):
        result = self.backend.generate("a cat", negative_prompt="", seed=1)
        assert isinstance(result, Image.Image)

    def test_non_empty_string_is_valid(self):
        result = self.backend.generate("a cat", negative_prompt="blurry, low quality", seed=1)
        assert isinstance(result, Image.Image)

    def test_none_raises_value_error(self):
        with pytest.raises(ValueError, match="negative_prompt"):
            self.backend.generate("a cat", negative_prompt=None, seed=1)

    def test_integer_raises_value_error(self):
        with pytest.raises(ValueError, match="negative_prompt"):
            self.backend.generate("a cat", negative_prompt=42, seed=1)

    def test_list_raises_value_error(self):
        with pytest.raises(ValueError, match="negative_prompt"):
            self.backend.generate("a cat", negative_prompt=["blurry"], seed=1)

    def test_bool_raises_value_error(self):
        with pytest.raises(ValueError, match="negative_prompt"):
            self.backend.generate("a cat", negative_prompt=False, seed=1)

    def test_error_message_includes_type_name(self):
        with pytest.raises(ValueError) as exc_info:
            self.backend.generate("a cat", negative_prompt=99, seed=1)
        assert "int" in str(exc_info.value)


# ---------------------------------------------------------------------------
# model_id validation (new in validation fix)
# ---------------------------------------------------------------------------

class TestModelIdValidation:
    def test_none_uses_default_model_id(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        backend = DiffusersBackend(device="cpu", model_id=None)
        assert backend.model_id == "stable-diffusion-v1-5/stable-diffusion-v1-5"

    def test_omitted_uses_default_model_id(self):
        backend = _make_cpu_backend()
        assert backend.model_id == "stable-diffusion-v1-5/stable-diffusion-v1-5"

    def test_valid_string_is_accepted(self):
        backend = _make_cpu_backend(model_id="org/my-model")
        assert backend.model_id == "org/my-model"

    def test_empty_string_raises_value_error(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with pytest.raises(ValueError, match="model_id"):
            DiffusersBackend(device="cpu", model_id="")

    def test_whitespace_only_raises_value_error(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with pytest.raises(ValueError, match="model_id"):
            DiffusersBackend(device="cpu", model_id="   ")

    def test_integer_raises_value_error(self):
        from src.image_generation.diffusers_backend import DiffusersBackend
        with pytest.raises(ValueError, match="model_id"):
            DiffusersBackend(device="cpu", model_id=123)

    def test_empty_string_not_silently_replaced_with_default(self):
        # Confirm the error is raised rather than falling back to MODEL_ID.
        from src.image_generation.diffusers_backend import DiffusersBackend
        try:
            DiffusersBackend(device="cpu", model_id="")
            assert False, "Expected ValueError was not raised"
        except ValueError as e:
            assert "model_id" in str(e)
