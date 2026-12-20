"""
Reusable Faster-Whisper transcription module.

The WhisperModel is loaded once on first use and cached for the lifetime
of the process. Call unload_model() to release it explicitly if needed.

Configuration (matches M1 experiment):
    model size : base
    device     : cpu
    compute    : int8
    beam size  : 5
"""

import os
import logging
from typing import Optional

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — change here to affect the whole module.
# ---------------------------------------------------------------------------

MODEL_SIZE = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
BEAM_SIZE = 5

# ---------------------------------------------------------------------------
# Module-level model cache (lazy-loaded on first transcription call).
# ---------------------------------------------------------------------------

_model = None


def _get_model():
    """Return the cached WhisperModel, loading it on first call."""
    global _model
    if _model is None:
        logger.info(
            "Loading Whisper model '%s' on %s (%s)...",
            MODEL_SIZE, DEVICE, COMPUTE_TYPE,
        )
        _model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
        logger.info("Whisper model loaded.")
    return _model


def unload_model() -> None:
    """Release the cached model and free its memory."""
    global _model
    _model = None
    logger.info("Whisper model unloaded.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def transcribe(
    audio_path: str,
    language: Optional[str] = None,
    task: str = "transcribe",
) -> dict:
    """
    Transcribe an audio file using Faster-Whisper.

    Args:
        audio_path: Path to the audio file (.wav, .mp3, .m4a, etc.).
        language:   BCP-47 language code to pin (e.g. "en", "hi").
                    Pass None to let Whisper auto-detect the language.
        task:       "transcribe" (default) keeps the original language.
                    "translate" produces an English translation.

    Returns:
        A dict with three keys:
            "text"              : full transcription as a single string.
            "language"          : detected (or pinned) language code.
            "language_probability": confidence of the language detection (0–1).

    Raises:
        FileNotFoundError: if audio_path does not exist.
        ValueError:        if audio_path is empty or None.
        RuntimeError:      if Faster-Whisper raises during transcription.
    """
    if not audio_path:
        raise ValueError("audio_path must be a non-empty string.")

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path!r}")

    try:
        model = _get_model()

        kwargs = {"beam_size": BEAM_SIZE, "task": task}
        if language is not None:
            kwargs["language"] = language

        segments, info = model.transcribe(audio_path, **kwargs)
        text = "".join(segment.text for segment in segments).strip()
    except Exception as exc:
        raise RuntimeError(
            f"Transcription failed for {audio_path!r}: {exc}"
        ) from exc

    return {
        "text": text,
        "language": info.language,
        "language_probability": info.language_probability,
    }
