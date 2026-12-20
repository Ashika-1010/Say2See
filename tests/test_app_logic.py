"""
Unit tests for app/backend_config.py and app/app.py handler functions.

No Gradio server is started. No model is downloaded. No GPU is required.
Handler functions are called directly as plain Python functions.
"""

import os
import pytest
from unittest.mock import MagicMock, patch
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_image() -> Image.Image:
    return Image.new("RGB", (512, 512), (100, 150, 200))


# ---------------------------------------------------------------------------
# backend_config: get_backend()
# ---------------------------------------------------------------------------

class TestGetBackend:
    def _get(self, env_value):
        """Call get_backend() with SAY2SEE_BACKEND set to env_value."""
        from app.backend_config import get_backend
        env = {} if env_value is None else {"SAY2SEE_BACKEND": env_value}
        with patch.dict(os.environ, env, clear=(env_value is None)):
            # For None case, also remove the key if present.
            if env_value is None:
                env_copy = dict(os.environ)
                env_copy.pop("SAY2SEE_BACKEND", None)
                with patch.dict(os.environ, env_copy, clear=True):
                    return get_backend()
            return get_backend()

    def test_no_env_var_returns_mock_backend(self):
        from src.image_generation import MockBackend
        with patch.dict(os.environ, {}, clear=False):
            # Remove the key if set in the outer environment.
            os.environ.pop("SAY2SEE_BACKEND", None)
            from app.backend_config import get_backend
            backend = get_backend()
        assert isinstance(backend, MockBackend)

    def test_mock_explicit_returns_mock_backend(self):
        from src.image_generation import MockBackend
        from app.backend_config import get_backend
        with patch.dict(os.environ, {"SAY2SEE_BACKEND": "mock"}):
            backend = get_backend()
        assert isinstance(backend, MockBackend)

    def test_mock_uppercase_returns_mock_backend(self):
        from src.image_generation import MockBackend
        from app.backend_config import get_backend
        with patch.dict(os.environ, {"SAY2SEE_BACKEND": "MOCK"}):
            backend = get_backend()
        assert isinstance(backend, MockBackend)

    def test_sd_returns_diffusers_backend(self):
        from src.image_generation import DiffusersBackend
        from app.backend_config import get_backend
        with patch.dict(os.environ, {"SAY2SEE_BACKEND": "sd"}):
            with patch("torch.cuda.is_available", return_value=False):
                backend = get_backend()
        assert isinstance(backend, DiffusersBackend)

    def test_sd_uppercase_returns_diffusers_backend(self):
        from src.image_generation import DiffusersBackend
        from app.backend_config import get_backend
        with patch.dict(os.environ, {"SAY2SEE_BACKEND": "SD"}):
            with patch("torch.cuda.is_available", return_value=False):
                backend = get_backend()
        assert isinstance(backend, DiffusersBackend)

    def test_unknown_value_raises_value_error(self):
        from app.backend_config import get_backend
        with patch.dict(os.environ, {"SAY2SEE_BACKEND": "banana"}):
            with pytest.raises(ValueError, match="banana"):
                get_backend()

    def test_returned_backend_satisfies_interface(self):
        from src.image_generation.base_backend import ImageGenerationBackend
        from app.backend_config import get_backend
        with patch.dict(os.environ, {"SAY2SEE_BACKEND": "mock"}):
            backend = get_backend()
        assert isinstance(backend, ImageGenerationBackend)


# ---------------------------------------------------------------------------
# backend_config: backend_label()
# ---------------------------------------------------------------------------

class TestBackendLabel:
    def test_mock_backend_label_mentions_mock(self):
        from src.image_generation import MockBackend
        from app.backend_config import backend_label
        label = backend_label(MockBackend())
        assert "Mock" in label or "mock" in label.lower()

    def test_diffusers_backend_label_mentions_stable_diffusion(self):
        from src.image_generation import DiffusersBackend
        from app.backend_config import backend_label
        with patch("torch.cuda.is_available", return_value=False):
            backend = DiffusersBackend(device="cpu")
        label = backend_label(backend)
        assert "Stable Diffusion" in label or "SD" in label

    def test_unknown_backend_label_includes_class_name(self):
        from src.image_generation.base_backend import ImageGenerationBackend
        from app.backend_config import backend_label

        class WeirdBackend(ImageGenerationBackend):
            def generate(self, *a, **kw):
                pass

        label = backend_label(WeirdBackend())
        assert "WeirdBackend" in label


# ---------------------------------------------------------------------------
# handle_transcribe
# ---------------------------------------------------------------------------

class TestHandleTranscribe:
    def test_none_audio_returns_empty_prompt_and_warning(self):
        from app.app import handle_transcribe
        prompt, status = handle_transcribe(None)
        assert prompt == ""
        assert "No audio" in status or "⚠️" in status

    def test_missing_file_returns_empty_prompt_and_error(self, tmp_path):
        from app.app import handle_transcribe
        missing = str(tmp_path / "nonexistent.wav")
        prompt, status = handle_transcribe(missing)
        assert prompt == ""
        assert "⚠️" in status

    def test_successful_transcription_returns_text(self, tmp_path):
        from app.app import handle_transcribe
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        mock_result = {"text": "a cat on a mat", "language": "en", "language_probability": 0.99}
        with patch("src.speech.transcriber.WhisperModel") as MockModel:
            mock_instance = MagicMock()
            mock_instance.transcribe.return_value = (
                iter([MagicMock(text=" a cat on a mat")]),
                MagicMock(language="en", language_probability=0.99),
            )
            MockModel.return_value = mock_instance

            import src.speech.transcriber as mod
            mod._model = None
            prompt, status = handle_transcribe(str(audio))
            mod._model = None

        assert prompt == "a cat on a mat"
        assert "✅" in status

    def test_successful_transcription_includes_language(self, tmp_path):
        from app.app import handle_transcribe
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        with patch("src.speech.transcriber.WhisperModel") as MockModel:
            mock_instance = MagicMock()
            mock_instance.transcribe.return_value = (
                iter([MagicMock(text=" नमस्ते")]),
                MagicMock(language="hi", language_probability=0.95),
            )
            MockModel.return_value = mock_instance

            import src.speech.transcriber as mod
            mod._model = None
            _, status = handle_transcribe(str(audio))
            mod._model = None

        assert "hi" in status

    def test_empty_transcription_returns_warning(self, tmp_path):
        from app.app import handle_transcribe
        audio = tmp_path / "silence.wav"
        audio.write_bytes(b"")

        with patch("src.speech.transcriber.WhisperModel") as MockModel:
            mock_instance = MagicMock()
            mock_instance.transcribe.return_value = (
                iter([]),
                MagicMock(language="en", language_probability=0.5),
            )
            MockModel.return_value = mock_instance

            import src.speech.transcriber as mod
            mod._model = None
            prompt, status = handle_transcribe(str(audio))
            mod._model = None

        assert prompt == ""
        assert "⚠️" in status


# ---------------------------------------------------------------------------
# handle_enhance
# ---------------------------------------------------------------------------

class TestHandleEnhance:
    def test_empty_prompt_returns_warning(self):
        from app.app import handle_enhance
        orig, enhanced, status = handle_enhance("", "Anime")
        assert orig == ""
        assert enhanced == ""
        assert "⚠️" in status

    def test_whitespace_prompt_returns_warning(self):
        from app.app import handle_enhance
        orig, enhanced, status = handle_enhance("   ", "Anime")
        assert "⚠️" in status

    def test_valid_prompt_returns_original_unchanged(self):
        from app.app import handle_enhance
        orig, _, _ = handle_enhance("a mountain", "Photorealistic")
        assert orig == "a mountain"

    def test_enhanced_contains_style_description(self):
        from app.app import handle_enhance
        from src.prompt_enhancement import STYLE_PRESETS
        _, enhanced, _ = handle_enhance("a mountain", "Anime")
        assert STYLE_PRESETS["Anime"] in enhanced

    def test_success_status_contains_style_name(self):
        from app.app import handle_enhance
        _, _, status = handle_enhance("a mountain", "Watercolor")
        assert "Watercolor" in status

    @pytest.mark.parametrize("style", [
        "Photorealistic", "Anime", "3D Render", "Watercolor", "Digital Art"
    ])
    def test_all_five_styles_produce_enhanced_output(self, style):
        from app.app import handle_enhance
        orig, enhanced, status = handle_enhance("a cat", style)
        assert orig == "a cat"
        assert enhanced
        assert "✅" in status


# ---------------------------------------------------------------------------
# handle_generate
# ---------------------------------------------------------------------------

class TestHandleGenerate:
    """Tests for the generate handler. Backend is replaced with MockBackend."""

    def _run(self, prompt="a cat", negative="", steps=25,
             guidance=7.5, seed=42, random_seed=False):
        from app.app import handle_generate
        return handle_generate(prompt, negative, steps, guidance, seed, random_seed)

    def test_empty_prompt_returns_none_image_and_warning(self):
        image, seed, final_prompt, status = self._run(prompt="")
        assert image is None
        assert "⚠️" in status

    def test_whitespace_prompt_returns_warning(self):
        image, _, _, status = self._run(prompt="   ")
        assert image is None
        assert "⚠️" in status

    def test_valid_prompt_returns_png_filepath(self):
        path, _, _, status = self._run()
        assert isinstance(path, str)
        assert path.endswith(".png")
        assert "✅" in status

    def test_png_file_exists_on_disk(self):
        import os
        path, _, _, _ = self._run()
        assert os.path.isfile(path)

    def test_png_file_is_valid_png(self):
        from PIL import Image as PILImage
        path, _, _, _ = self._run()
        img = PILImage.open(path)
        assert img.format == "PNG"

    def test_png_file_is_rgb_512x512(self):
        from PIL import Image as PILImage
        path, _, _, _ = self._run()
        img = PILImage.open(path)
        assert img.mode == "RGB"
        assert img.size == (512, 512)

    def test_explicit_seed_is_used_and_displayed(self):
        _, seed_display, _, _ = self._run(seed=1234, random_seed=False)
        assert seed_display == "1234"

    def test_random_seed_flag_produces_valid_seed_string(self):
        _, seed_display, _, _ = self._run(random_seed=True)
        assert seed_display.isdigit()
        assert 0 <= int(seed_display) <= 2**31 - 1

    def test_final_prompt_matches_input(self):
        _, _, final_prompt, _ = self._run(prompt="a golden retriever")
        assert final_prompt == "a golden retriever"

    def test_negative_seed_returns_error(self):
        image, _, _, status = self._run(seed=-1, random_seed=False)
        assert image is None
        assert "⚠️" in status

    def test_generation_uses_steps_from_input(self):
        """Verify steps are forwarded without error at boundary values."""
        path, _, _, status = self._run(steps=1)
        assert isinstance(path, str)
        assert path.endswith(".png")

    def test_backend_error_returns_error_message(self):
        """Simulate a backend RuntimeError and confirm graceful handling."""
        from app import app as app_module
        original_backend = app_module._backend
        mock_backend = MagicMock()
        mock_backend.generate.side_effect = RuntimeError("GPU exploded")
        app_module._backend = mock_backend
        try:
            image, _, _, status = self._run()
            assert image is None
            assert "⚠️" in status
            assert "GPU exploded" in status
        finally:
            app_module._backend = original_backend

    def test_generate_twice_same_seed_same_png_pixels(self):
        """MockBackend is deterministic: same prompt+seed → identical PNG pixel data."""
        from PIL import Image as PILImage
        path1, _, _, _ = self._run(prompt="a cat", seed=99, random_seed=False)
        path2, _, _, _ = self._run(prompt="a cat", seed=99, random_seed=False)
        img1 = PILImage.open(path1)
        img2 = PILImage.open(path2)
        assert img1.tobytes() == img2.tobytes()

    def test_concurrent_generations_use_distinct_files(self):
        """Each generate call must produce a unique file path (no overwrite risk)."""
        path1, _, _, _ = self._run(prompt="a cat", seed=1)
        path2, _, _, _ = self._run(prompt="a cat", seed=2)
        assert path1 != path2


# ---------------------------------------------------------------------------
# build_ui — smoke test
# ---------------------------------------------------------------------------

class TestBuildUi:
    def test_build_ui_returns_blocks_instance(self):
        import gradio as gr
        from app.app import build_ui
        demo = build_ui()
        assert isinstance(demo, gr.Blocks)

    def test_build_ui_does_not_launch_server(self):
        """build_ui() must not start a server or open a port."""
        from app.app import build_ui
        demo = build_ui()
        # If the server were running, demo.server_port would be set.
        assert not getattr(demo, "server_port", None)
