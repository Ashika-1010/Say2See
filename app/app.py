"""
Say2See — Gradio application.

Run from the repository root:
    python -m app.app

Backend selection (set before running):
    SAY2SEE_BACKEND=mock   (default) — placeholder images, no GPU needed.
    SAY2SEE_BACKEND=sd     — Stable Diffusion 1.5, requires CUDA GPU.

Colab with real inference:
    GRADIO_SHARE=true SAY2SEE_BACKEND=sd python -m app.app
"""

import random
import logging

import gradio as gr

from src.prompt_enhancement import enhance_prompt, get_style_names
from app.backend_config import get_backend, backend_label

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Backend — constructed once at startup; model loaded lazily on first generate.
# ---------------------------------------------------------------------------

_backend = get_backend()
_backend_label = backend_label(_backend)

# ---------------------------------------------------------------------------
# Event handler functions — plain Python, testable independently of Gradio.
# ---------------------------------------------------------------------------

def handle_transcribe(audio_path: str | None) -> tuple[str, str]:
    """
    Transcribe an audio file and return (prompt_text, status_message).

    Args:
        audio_path: Path to the audio file provided by gr.Audio(type="filepath"),
                    or None if no audio was supplied.

    Returns:
        A tuple of:
            [0] prompt text to populate the prompt textbox (transcription).
            [1] status message describing the result or error.
    """
    if audio_path is None:
        return "", "⚠️ No audio provided. Record or upload a clip first."

    try:
        from src.speech import transcribe
        result = transcribe(audio_path)
        text = result["text"]
        lang = result["language"]
        prob = result["language_probability"]

        if not text:
            return "", "⚠️ Transcription produced no text. The audio may be silent."

        status = f"✅ Transcribed — language: {lang} (confidence: {prob:.0%})"
        return text, status

    except FileNotFoundError:
        return "", "⚠️ Audio file not found. Please try recording again."
    except RuntimeError as exc:
        return "", f"⚠️ Transcription failed: {exc}"
    except Exception as exc:
        logger.exception("Unexpected transcription error.")
        return "", f"⚠️ Unexpected error during transcription: {exc}"


def handle_enhance(prompt: str, style: str) -> tuple[str, str, str]:
    """
    Enhance the prompt with the selected style.

    Args:
        prompt: The user's current prompt text.
        style:  One of the five style names.

    Returns:
        A tuple of:
            [0] original prompt (read-only display).
            [1] enhanced prompt (editable before generation).
            [2] status message.
    """
    if not prompt or not prompt.strip():
        return "", "", "⚠️ Enter a prompt before enhancing."

    try:
        result = enhance_prompt(prompt, style)
        original = result["original"]
        enhanced = result["enhanced"]
        if not enhanced:
            return original, original, "⚠️ Enhancement produced no output — check the style."
        return original, enhanced, f"✅ Enhanced with style: {style}"
    except Exception as exc:
        logger.exception("Unexpected enhancement error.")
        return prompt, prompt, f"⚠️ Enhancement error: {exc}"


def handle_generate(
    enhanced_prompt: str,
    negative_prompt: str,
    steps: int,
    guidance_scale: float,
    seed_value: int | float | None,
    use_random_seed: bool,
) -> tuple:
    """
    Generate an image from the (possibly edited) enhanced prompt.

    Args:
        enhanced_prompt: The final prompt to generate from (may have been
                         edited by the user after enhancement).
        negative_prompt: Concepts to suppress.
        steps:           Inference steps (from slider).
        guidance_scale:  Guidance scale (from slider).
        seed_value:      Seed from the number input.
        use_random_seed: If True, ignore seed_value and pick randomly.

    Returns a tuple of:
        [0] PIL Image (or None on error).
        [1] Seed actually used (int, for display).
        [2] Final prompt used (str, for display).
        [3] Status message.
    """
    if not enhanced_prompt or not enhanced_prompt.strip():
        return None, "", "", "⚠️ The prompt is empty. Enhance or type a prompt first."

    # Resolve seed.
    if use_random_seed:
        seed = random.randint(0, 2**31 - 1)
    else:
        try:
            seed = int(seed_value) if seed_value is not None else random.randint(0, 2**31 - 1)
            if seed < 0:
                return None, "", "", "⚠️ Seed must be a non-negative integer."
        except (TypeError, ValueError):
            return None, "", "", "⚠️ Invalid seed value. Enter a non-negative integer."

    steps = int(steps)
    guidance_scale = float(guidance_scale)

    try:
        image = _backend.generate(
            prompt=enhanced_prompt.strip(),
            negative_prompt=negative_prompt.strip() if negative_prompt else "",
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        status = f"✅ Generated — seed: {seed}, steps: {steps}, CFG: {guidance_scale}"
        return image, str(seed), enhanced_prompt.strip(), status

    except ValueError as exc:
        return None, "", "", f"⚠️ Invalid input: {exc}"
    except RuntimeError as exc:
        return None, "", "", f"⚠️ Generation failed: {exc}"
    except Exception as exc:
        logger.exception("Unexpected generation error.")
        return None, "", "", f"⚠️ Unexpected error: {exc}"


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    style_names = get_style_names()

    with gr.Blocks(title="Say2See") as demo:

        gr.Markdown("# 🖼️ Say2See\nConvert speech or text into AI-generated images.")
        gr.Markdown(f"**{_backend_label}**")

        with gr.Row():

            # ----------------------------------------------------------------
            # Left column — inputs and controls
            # ----------------------------------------------------------------
            with gr.Column(scale=1):

                gr.Markdown("### 📝 Prompt Input")
                prompt_box = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe what you want to see…",
                    lines=3,
                )

                gr.Markdown("### 🎙️ Speech Input")
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Record or upload audio",
                )
                transcribe_btn = gr.Button("Transcribe", variant="secondary")
                transcribe_status = gr.Markdown("")

                gr.Markdown("### ✨ Prompt Enhancement")
                style_dropdown = gr.Dropdown(
                    choices=style_names,
                    value=style_names[0],
                    label="Artistic style",
                )
                enhance_btn = gr.Button("Enhance Prompt", variant="secondary")
                original_prompt_display = gr.Textbox(
                    label="Original prompt",
                    interactive=False,
                    lines=2,
                )
                enhanced_prompt_box = gr.Textbox(
                    label="Enhanced prompt (editable)",
                    placeholder="Click Enhance Prompt to populate this…",
                    lines=3,
                )
                enhance_status = gr.Markdown("")

                gr.Markdown("### ⚙️ Generation Settings")
                with gr.Row():
                    steps_slider = gr.Slider(
                        minimum=1, maximum=150, value=25, step=1,
                        label="Inference steps",
                    )
                    cfg_slider = gr.Slider(
                        minimum=1.0, maximum=20.0, value=7.5, step=0.5,
                        label="Guidance scale (CFG)",
                    )
                negative_prompt_box = gr.Textbox(
                    label="Negative prompt",
                    placeholder="blurry, low quality, watermark…",
                    lines=2,
                )
                with gr.Row():
                    seed_input = gr.Number(
                        label="Seed",
                        value=42,
                        precision=0,
                        minimum=0,
                    )
                    random_seed_checkbox = gr.Checkbox(
                        label="Random seed",
                        value=False,
                    )
                generate_btn = gr.Button("Generate Image", variant="primary")
                generate_status = gr.Markdown("")

            # ----------------------------------------------------------------
            # Right column — outputs
            # ----------------------------------------------------------------
            with gr.Column(scale=1):
                gr.Markdown("### 🖼️ Generated Image")
                output_image = gr.Image(
                    label="Output",
                    type="pil",
                    interactive=False,
                )
                seed_display = gr.Textbox(
                    label="Seed used",
                    interactive=False,
                )
                final_prompt_display = gr.Textbox(
                    label="Final prompt used",
                    interactive=False,
                    lines=3,
                )

        # --------------------------------------------------------------------
        # Event wiring
        # --------------------------------------------------------------------

        transcribe_btn.click(
            fn=handle_transcribe,
            inputs=[audio_input],
            outputs=[prompt_box, transcribe_status],
        )

        enhance_btn.click(
            fn=handle_enhance,
            inputs=[prompt_box, style_dropdown],
            outputs=[original_prompt_display, enhanced_prompt_box, enhance_status],
        )

        generate_btn.click(
            fn=handle_generate,
            inputs=[
                enhanced_prompt_box,
                negative_prompt_box,
                steps_slider,
                cfg_slider,
                seed_input,
                random_seed_checkbox,
            ],
            outputs=[
                output_image,
                seed_display,
                final_prompt_display,
                generate_status,
            ],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    demo = build_ui()
    demo.launch(
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
        server_name="0.0.0.0",
    )
