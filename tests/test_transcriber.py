"""
Unit tests for src/speech/transcriber.py.

All tests use mocks. No model is downloaded and no audio file is processed.
Real transcription against the WAV files in the repo root is covered by
the manual smoke-test section at the bottom (skipped by default).
"""

import os
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_segment(text: str) -> MagicMock:
    seg = MagicMock()
    seg.text = text
    return seg


def _make_info(language: str = "en", probability: float = 0.99) -> MagicMock:
    info = MagicMock()
    info.language = language
    info.language_probability = probability
    return info


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_model_cache():
    """Ensure the module-level model cache is cleared before every test."""
    import src.speech.transcriber as mod
    mod._model = None
    yield
    mod._model = None


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestInputValidation:
    def test_empty_string_raises_value_error(self):
        from src.speech.transcriber import transcribe
        with pytest.raises(ValueError, match="non-empty"):
            transcribe("")

    def test_none_raises_value_error(self):
        from src.speech.transcriber import transcribe
        with pytest.raises(ValueError, match="non-empty"):
            transcribe(None)

    def test_missing_file_raises_file_not_found(self, tmp_path):
        from src.speech.transcriber import transcribe
        with pytest.raises(FileNotFoundError, match="not found"):
            transcribe(str(tmp_path / "nonexistent.wav"))


# ---------------------------------------------------------------------------
# Successful transcription
# ---------------------------------------------------------------------------

class TestSuccessfulTranscription:
    def _run(self, segments, info, audio_path):
        """Patch WhisperModel and run transcribe() against a real temp file."""
        from src.speech.transcriber import transcribe

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(segments), info)

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            return transcribe(audio_path)

    def test_returns_dict_with_required_keys(self, tmp_path):
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        result = self._run(
            [_make_segment(" Hello world")],
            _make_info("en", 0.98),
            str(audio),
        )
        assert set(result.keys()) == {"text", "language", "language_probability"}

    def test_text_is_joined_and_stripped(self, tmp_path):
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        result = self._run(
            [_make_segment(" Hello"), _make_segment(" world")],
            _make_info("en", 0.98),
            str(audio),
        )
        assert result["text"] == "Hello world"

    def test_language_is_returned(self, tmp_path):
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        result = self._run(
            [_make_segment(" नमस्ते")],
            _make_info("hi", 0.95),
            str(audio),
        )
        assert result["language"] == "hi"

    def test_language_probability_is_returned(self, tmp_path):
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        result = self._run(
            [_make_segment(" नमस्ते")],
            _make_info("hi", 0.95),
            str(audio),
        )
        assert result["language_probability"] == pytest.approx(0.95)

    def test_single_segment(self, tmp_path):
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        result = self._run(
            [_make_segment(" A single sentence.")],
            _make_info("en", 0.99),
            str(audio),
        )
        assert result["text"] == "A single sentence."

    def test_multiple_segments_concatenated(self, tmp_path):
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        result = self._run(
            [_make_segment(" First."), _make_segment(" Second."), _make_segment(" Third.")],
            _make_info("en", 0.97),
            str(audio),
        )
        assert result["text"] == "First. Second. Third."

    def test_empty_segments_produce_empty_text(self, tmp_path):
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        result = self._run([], _make_info("en", 0.5), str(audio))
        assert result["text"] == ""


# ---------------------------------------------------------------------------
# Language and task arguments
# ---------------------------------------------------------------------------

class TestLanguageAndTask:
    def _mock_model(self):
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            iter([_make_segment(" test")]),
            _make_info("en", 0.99),
        )
        return mock_model

    def test_language_code_forwarded_to_model(self, tmp_path):
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")
        mock_model = self._mock_model()

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            transcribe(str(audio), language="hi")

        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["language"] == "hi"

    def test_no_language_arg_when_none(self, tmp_path):
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")
        mock_model = self._mock_model()

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            transcribe(str(audio), language=None)

        call_kwargs = mock_model.transcribe.call_args[1]
        assert "language" not in call_kwargs

    def test_task_translate_forwarded(self, tmp_path):
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")
        mock_model = self._mock_model()

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            transcribe(str(audio), task="translate")

        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["task"] == "translate"

    def test_beam_size_is_always_sent(self, tmp_path):
        from src.speech.transcriber import transcribe, BEAM_SIZE

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")
        mock_model = self._mock_model()

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            transcribe(str(audio))

        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["beam_size"] == BEAM_SIZE


# ---------------------------------------------------------------------------
# Model caching
# ---------------------------------------------------------------------------

class TestModelCaching:
    def test_model_loaded_only_once_across_multiple_calls(self, tmp_path):
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            iter([_make_segment(" hi")]), _make_info()
        )

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model) as MockClass:
            transcribe(str(audio))
            # Reset the iterator for the second call
            mock_model.transcribe.return_value = (
                iter([_make_segment(" hi")]), _make_info()
            )
            transcribe(str(audio))

        assert MockClass.call_count == 1

    def test_model_is_reused_on_second_call(self, tmp_path):
        import src.speech.transcriber as mod
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            iter([_make_segment(" hi")]), _make_info()
        )

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            transcribe(str(audio))
            cached = mod._model
            mock_model.transcribe.return_value = (
                iter([_make_segment(" hi")]), _make_info()
            )
            transcribe(str(audio))

        assert mod._model is cached

    def test_unload_model_clears_cache(self, tmp_path):
        import src.speech.transcriber as mod
        from src.speech.transcriber import transcribe, unload_model

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            iter([_make_segment(" hi")]), _make_info()
        )

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            transcribe(str(audio))

        assert mod._model is not None
        unload_model()
        assert mod._model is None


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    def test_model_transcribe_exception_raises_runtime_error(self, tmp_path):
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        mock_model = MagicMock()
        mock_model.transcribe.side_effect = Exception("codec error")

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            with pytest.raises(RuntimeError, match="Transcription failed"):
                transcribe(str(audio))

    def test_runtime_error_message_includes_path(self, tmp_path):
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        mock_model = MagicMock()
        mock_model.transcribe.side_effect = Exception("bad file")

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            with pytest.raises(RuntimeError) as exc_info:
                transcribe(str(audio))

        # The filename must appear in the error message regardless of OS path quoting.
        assert "clip.wav" in str(exc_info.value)

    def test_original_exception_is_chained(self, tmp_path):
        from src.speech.transcriber import transcribe

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        original_exc = Exception("root cause")
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = original_exc

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model):
            with pytest.raises(RuntimeError) as exc_info:
                transcribe(str(audio))

        assert exc_info.value.__cause__ is original_exc


# ---------------------------------------------------------------------------
# Model configuration constants
# ---------------------------------------------------------------------------

class TestModelConfiguration:
    def test_model_size_is_base(self):
        from src.speech.transcriber import MODEL_SIZE
        assert MODEL_SIZE == "base"

    def test_device_is_cpu(self):
        from src.speech.transcriber import DEVICE
        assert DEVICE == "cpu"

    def test_compute_type_is_int8(self):
        from src.speech.transcriber import COMPUTE_TYPE
        assert COMPUTE_TYPE == "int8"

    def test_whisper_model_constructed_with_correct_args(self, tmp_path):
        from src.speech.transcriber import transcribe, MODEL_SIZE, DEVICE, COMPUTE_TYPE

        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([_make_segment(" hi")]), _make_info())

        with patch("src.speech.transcriber.WhisperModel", return_value=mock_model) as MockClass:
            transcribe(str(audio))

        MockClass.assert_called_once_with(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)


# ---------------------------------------------------------------------------
# Slow / integration tests (skipped unless -m slow is passed)
# Run manually: pytest -m slow -v
# Requires faster-whisper installed and WAV files present in repo root.
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestRealTranscription:
    """These tests download/use the real Whisper base model."""

    REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")

    def test_english_sample(self):
        from src.speech.transcriber import transcribe, unload_model
        path = os.path.join(self.REPO_ROOT, "sample.wav")
        if not os.path.exists(path):
            pytest.skip("sample.wav not present")
        result = transcribe(path)
        assert result["text"]
        assert result["language"] == "en"
        unload_model()

    def test_hindi_pure(self):
        from src.speech.transcriber import transcribe, unload_model
        path = os.path.join(self.REPO_ROOT, "hindi_pure.wav")
        if not os.path.exists(path):
            pytest.skip("hindi_pure.wav not present")
        result = transcribe(path, language="hi")
        assert result["text"]
        assert result["language"] == "hi"
        unload_model()

    def test_hindi_sample_auto_detect(self):
        from src.speech.transcriber import transcribe, unload_model
        path = os.path.join(self.REPO_ROOT, "hindi_sample.wav")
        if not os.path.exists(path):
            pytest.skip("hindi_sample.wav not present")
        result = transcribe(path)
        assert result["text"]
        assert result["language_probability"] > 0.5
        unload_model()
