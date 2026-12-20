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

import os
import random
import logging
import tempfile
from pathlib import Path

import gradio as gr

from src.prompt_enhancement import enhance_prompt, get_style_names
from app.backend_config import get_backend, backend_label

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ASSETS_DIR = Path(__file__).parent / "assets"
LOGO_PATH = ASSETS_DIR / "Say2See Robot Mascot Logo.png"

# ---------------------------------------------------------------------------
# Backend — constructed once at startup; model loaded lazily on first generate.
# ---------------------------------------------------------------------------

_backend = get_backend()
_backend_label = backend_label(_backend)

# ---------------------------------------------------------------------------
# Color palette (matches design spec)
# ---------------------------------------------------------------------------

MIDNIGHT    = "#111018"   # main background
DEEP_PLUM   = "#21182B"   # cards / panels
PINK        = "#F04FA6"   # primary buttons / highlights
LAVENDER    = "#9565F5"   # secondary accents
SOFT_WHITE  = "#F4EFF8"   # main text
MUTED_GREY  = "#A99CAF"   # secondary text
BORDER      = "#382B42"   # card borders / separators
PINK_HOVER  = "#D93A91"   # primary button hover
LAV_HOVER   = "#7A4ED6"   # secondary button hover
INPUT_BG    = "#1A1324"   # input / textarea fill
FOCUS_GLOW  = "#F04FA630" # subtle focus ring (semi-transparent pink)

# ---------------------------------------------------------------------------
# Gradio theme
# ---------------------------------------------------------------------------

def _build_theme() -> gr.themes.Base:
    """
    Build a fully customised gr.themes.Base for the Say2See dark theme.
    Every _dark variant is set to the same value so the app looks correct
    in both Gradio's light and dark rendering modes.
    """
    t = gr.themes.Base(
        primary_hue=gr.themes.Color(
            c50=SOFT_WHITE, c100="#fce4f3", c200="#f9bfe4", c300="#f596d2",
            c400="#f170bc", c500=PINK, c600=PINK_HOVER,
            c700="#b82d7a", c800="#8c1f5c", c900="#61133f", c950="#3a0a26",
        ),
        neutral_hue=gr.themes.Color(
            c50=SOFT_WHITE, c100="#e8dff0", c200="#c9b8d9", c300="#aa91c2",
            c400=MUTED_GREY, c500="#8a7498", c600="#6e5a7c", c700="#534160",
            c800="#382b42", c900=DEEP_PLUM, c950=MIDNIGHT,
        ),
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )

    t.set(
        # ---- Page background ----
        body_background_fill=MIDNIGHT,
        body_background_fill_dark=MIDNIGHT,
        body_text_color=SOFT_WHITE,
        body_text_color_dark=SOFT_WHITE,
        body_text_color_subdued=MUTED_GREY,
        body_text_color_subdued_dark=MUTED_GREY,
        body_text_size="*text_md",

        # ---- Blocks / cards ----
        block_background_fill=DEEP_PLUM,
        block_background_fill_dark=DEEP_PLUM,
        block_border_color=BORDER,
        block_border_color_dark=BORDER,
        block_border_width="1px",
        block_border_width_dark="1px",
        block_radius="12px",
        block_padding="20px 24px",
        block_shadow="0 2px 12px rgba(0,0,0,0.4)",
        block_shadow_dark="0 2px 12px rgba(0,0,0,0.4)",

        block_label_background_fill=DEEP_PLUM,
        block_label_background_fill_dark=DEEP_PLUM,
        block_label_text_color=MUTED_GREY,
        block_label_text_color_dark=MUTED_GREY,
        block_label_text_size="*text_sm",
        block_label_text_weight="500",

        block_title_text_color=SOFT_WHITE,
        block_title_text_color_dark=SOFT_WHITE,
        block_title_text_size="*text_md",
        block_title_text_weight="600",
        block_title_background_fill=DEEP_PLUM,
        block_title_background_fill_dark=DEEP_PLUM,

        # ---- Panel ----
        panel_background_fill=MIDNIGHT,
        panel_background_fill_dark=MIDNIGHT,
        panel_border_color=BORDER,
        panel_border_color_dark=BORDER,

        # ---- Inputs (textbox, number, dropdown) ----
        input_background_fill=INPUT_BG,
        input_background_fill_dark=INPUT_BG,
        input_background_fill_hover=INPUT_BG,
        input_background_fill_hover_dark=INPUT_BG,
        input_background_fill_focus=INPUT_BG,
        input_background_fill_focus_dark=INPUT_BG,
        input_border_color=BORDER,
        input_border_color_dark=BORDER,
        input_border_color_hover=LAVENDER,
        input_border_color_hover_dark=LAVENDER,
        input_border_color_focus=PINK,
        input_border_color_focus_dark=PINK,
        input_border_width="1px",
        input_border_width_dark="1px",
        input_radius="8px",
        input_shadow="none",
        input_shadow_dark="none",
        input_shadow_focus=f"0 0 0 3px {FOCUS_GLOW}",
        input_shadow_focus_dark=f"0 0 0 3px {FOCUS_GLOW}",
        input_placeholder_color=MUTED_GREY,
        input_placeholder_color_dark=MUTED_GREY,
        input_text_size="*text_md",
        input_padding="10px 14px",

        # ---- Primary button (Generate) ----
        button_primary_background_fill=PINK,
        button_primary_background_fill_dark=PINK,
        button_primary_background_fill_hover=PINK_HOVER,
        button_primary_background_fill_hover_dark=PINK_HOVER,
        button_primary_text_color=SOFT_WHITE,
        button_primary_text_color_dark=SOFT_WHITE,
        button_primary_text_color_hover=SOFT_WHITE,
        button_primary_text_color_hover_dark=SOFT_WHITE,
        button_primary_border_color=PINK,
        button_primary_border_color_dark=PINK,
        button_primary_border_color_hover=PINK_HOVER,
        button_primary_border_color_hover_dark=PINK_HOVER,
        button_primary_shadow="0 2px 8px rgba(240,79,166,0.3)",
        button_primary_shadow_dark="0 2px 8px rgba(240,79,166,0.3)",
        button_primary_shadow_hover="0 4px 14px rgba(240,79,166,0.45)",
        button_primary_shadow_hover_dark="0 4px 14px rgba(240,79,166,0.45)",

        # ---- Secondary button (Transcribe, Enhance) ----
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_dark="transparent",
        button_secondary_background_fill_hover=f"{LAVENDER}22",
        button_secondary_background_fill_hover_dark=f"{LAVENDER}22",
        button_secondary_text_color=LAVENDER,
        button_secondary_text_color_dark=LAVENDER,
        button_secondary_text_color_hover=SOFT_WHITE,
        button_secondary_text_color_hover_dark=SOFT_WHITE,
        button_secondary_border_color=LAVENDER,
        button_secondary_border_color_dark=LAVENDER,
        button_secondary_border_color_hover=LAVENDER,
        button_secondary_border_color_hover_dark=LAVENDER,

        # ---- Button shape ----
        button_large_radius="8px",
        button_medium_radius="8px",
        button_small_radius="6px",
        button_large_padding="12px 24px",
        button_medium_padding="10px 20px",
        button_large_text_size="*text_md",
        button_large_text_weight="600",
        button_medium_text_weight="600",
        button_transform_active="scale(0.98)",
        button_transition="all 0.15s ease",

        # ---- Slider ----
        slider_color=PINK,
        slider_color_dark=PINK,

        # ---- Checkbox ----
        checkbox_background_color=INPUT_BG,
        checkbox_background_color_dark=INPUT_BG,
        checkbox_background_color_selected=PINK,
        checkbox_background_color_selected_dark=PINK,
        checkbox_border_color=BORDER,
        checkbox_border_color_dark=BORDER,
        checkbox_border_color_selected=PINK,
        checkbox_border_color_selected_dark=PINK,
        checkbox_border_color_focus=PINK,
        checkbox_border_color_focus_dark=PINK,
        checkbox_label_text_color=SOFT_WHITE,
        checkbox_label_text_color_dark=SOFT_WHITE,
        checkbox_label_background_fill=INPUT_BG,
        checkbox_label_background_fill_dark=INPUT_BG,
        checkbox_label_background_fill_hover=f"{LAVENDER}22",
        checkbox_label_background_fill_hover_dark=f"{LAVENDER}22",
        checkbox_label_border_color=BORDER,
        checkbox_label_border_color_dark=BORDER,

        # ---- Accents ----
        color_accent=PINK,
        color_accent_soft=f"{PINK}33",
        color_accent_soft_dark=f"{PINK}33",
        border_color_accent=PINK,
        border_color_accent_dark=PINK,
        border_color_accent_subdued=BORDER,
        border_color_accent_subdued_dark=BORDER,
        border_color_primary=BORDER,
        border_color_primary_dark=BORDER,

        # ---- Loader ----
        loader_color=PINK,
        loader_color_dark=PINK,

        # ---- Links ----
        link_text_color=LAVENDER,
        link_text_color_dark=LAVENDER,
        link_text_color_hover=PINK,
        link_text_color_hover_dark=PINK,
    )
    return t


# ---------------------------------------------------------------------------
# Custom CSS — minimal, targeted, only what the theme can't do
# ---------------------------------------------------------------------------

CUSTOM_CSS = f"""
/* ── Page chrome ─────────────────────────────────────────────── */
body, .gradio-container {{
    background-color: {MIDNIGHT} !important;
}}

/* Remove Gradio's default white outer wrapper */
.gradio-container > .main {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 0 16px 40px;
}}

/* ── Header ──────────────────────────────────────────────────── */
.s2s-header {{
    display: flex;
    align-items: center;
    gap: 20px;
    padding: 28px 0 20px;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 28px;
}}

.s2s-header img {{
    height: 72px;
    width: auto;
    object-fit: contain;
    flex-shrink: 0;
}}

.s2s-header-text {{
    display: flex;
    flex-direction: column;
    gap: 2px;
}}

.s2s-header-text h1 {{
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    color: {SOFT_WHITE};
    letter-spacing: -0.02em;
    line-height: 1.2;
}}

.s2s-header-text h1 span {{
    color: {PINK};
}}

.s2s-tagline {{
    margin: 0;
    font-size: 0.875rem;
    color: {MUTED_GREY};
    letter-spacing: 0.01em;
}}

/* ── Backend badge ───────────────────────────────────────────── */
.s2s-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    background: {DEEP_PLUM};
    border: 1px solid {BORDER};
    color: {MUTED_GREY};
    margin-bottom: 24px;
}}

.s2s-badge.mock {{
    border-color: {BORDER};
    color: {MUTED_GREY};
}}

.s2s-badge.gpu {{
    border-color: {PINK};
    color: {PINK};
    background: {PINK}18;
}}

/* ── Section headings ────────────────────────────────────────── */
.s2s-section {{
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {LAVENDER};
    margin: 20px 0 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid {BORDER};
}}

/* ── Status messages ─────────────────────────────────────────── */
.s2s-status {{
    font-size: 0.8rem;
    min-height: 1.4em;
    color: {MUTED_GREY};
    padding: 2px 0;
}}

.s2s-status p {{ margin: 0; }}

/* ── Original prompt card (read-only) ───────────────────────── */
.s2s-original-prompt textarea {{
    background: {MIDNIGHT} !important;
    border-color: {BORDER} !important;
    color: {MUTED_GREY} !important;
    font-style: italic;
    font-size: 0.875rem;
}}

/* ── Enhanced prompt box — subtle highlight to signal editability */
.s2s-enhanced-prompt textarea {{
    border-color: {LAVENDER}88 !important;
}}

.s2s-enhanced-prompt textarea:focus {{
    border-color: {LAVENDER} !important;
}}

/* ── Generate button — full width, prominent ────────────────── */
.s2s-generate-btn button {{
    width: 100%;
    font-size: 1rem !important;
    padding: 14px 24px !important;
    letter-spacing: 0.02em;
}}

/* ── Output image panel ──────────────────────────────────────── */
.s2s-output-image {{
    border-radius: 12px;
    overflow: hidden;
    background: {DEEP_PLUM};
    border: 1px solid {BORDER};
    min-height: 320px;
}}

.s2s-output-image img {{
    border-radius: 12px;
}}

/* ── Output metadata textboxes ───────────────────────────────── */
.s2s-meta textarea,
.s2s-meta input {{
    font-size: 0.8rem !important;
    color: {MUTED_GREY} !important;
    background: {MIDNIGHT} !important;
    border-color: {BORDER} !important;
}}

/* ── Sliders ─────────────────────────────────────────────────── */
input[type="range"]::-webkit-slider-track {{
    background: {BORDER};
    border-radius: 4px;
}}

input[type="range"]::-webkit-slider-thumb {{
    background: {PINK};
    border: none;
    box-shadow: 0 0 0 3px {MIDNIGHT};
}}

/* ── Dropdown menu ───────────────────────────────────────────── */
.ts-wrapper.single .ts-control {{
    background: {INPUT_BG} !important;
    border-color: {BORDER} !important;
    color: {SOFT_WHITE} !important;
}}

.ts-dropdown {{
    background: {DEEP_PLUM} !important;
    border-color: {BORDER} !important;
    color: {SOFT_WHITE} !important;
}}

.ts-dropdown .option:hover, .ts-dropdown .option.active {{
    background: {PINK}33 !important;
    color: {SOFT_WHITE} !important;
}}

/* ── Audio component ─────────────────────────────────────────── */
.s2s-audio .waveform-container {{
    background: {INPUT_BG} !important;
    border-radius: 8px;
}}

/* ── Scrollbars ─────────────────────────────────────────────── */
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-track {{ background: {MIDNIGHT}; }}
::-webkit-scrollbar-thumb {{
    background: {BORDER};
    border-radius: 3px;
}}
::-webkit-scrollbar-thumb:hover {{ background: {MUTED_GREY}; }}

/* ── Hide the default Gradio footer ─────────────────────────── */
footer {{ display: none !important; }}
"""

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
        [1] Seed actually used (str, for display).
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

        # Save as lossless PNG to a unique temporary file.
        # delete=False: Gradio reads the file after this function returns.
        # Each call gets its own file so concurrent generations don't collide.
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            prefix="say2see_generated_",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name

        image.save(tmp_path, format="PNG")

        status = f"✅ Generated — seed: {seed}, steps: {steps}, CFG: {guidance_scale}"
        return tmp_path, str(seed), enhanced_prompt.strip(), status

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
    theme = _build_theme()

    # Build the backend badge HTML.
    is_gpu = "GPU" in _backend_label or "Stable" in _backend_label
    badge_class = "s2s-badge gpu" if is_gpu else "s2s-badge mock"
    badge_dot = "🟣" if is_gpu else "⬜"
    badge_html = f'<div class="{badge_class}">{badge_dot} {_backend_label}</div>'

    # Header HTML — uses actual logo file path.
    logo_src = str(LOGO_PATH).replace("\\", "/")
    header_html = f"""
    <div class="s2s-header">
        <img src="/gradio_api/file={logo_src}" alt="Say2See logo" />
        <div class="s2s-header-text">
            <h1>Say<span>2</span>See</h1>
            <p class="s2s-tagline">Speak it. Imagine it. See it.</p>
        </div>
    </div>
    {badge_html}
    """

    with gr.Blocks(
        title="Say2See",
    ) as demo:

        gr.HTML(header_html)

        with gr.Row(equal_height=False):

            # ----------------------------------------------------------------
            # Left column — inputs and controls
            # ----------------------------------------------------------------
            with gr.Column(scale=5, min_width=360):

                # ── A. Input ─────────────────────────────────────────────
                gr.HTML('<p class="s2s-section">A · Input</p>')

                prompt_box = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe what you want to see…",
                    lines=3,
                )

                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Record or upload audio",
                    elem_classes=["s2s-audio"],
                )

                with gr.Row():
                    transcribe_btn = gr.Button(
                        "🎙️ Transcribe",
                        variant="secondary",
                        scale=1,
                    )

                transcribe_status = gr.Markdown(
                    "", elem_classes=["s2s-status"]
                )

                # ── B. Prompt Enhancement ─────────────────────────────────
                gr.HTML('<p class="s2s-section">B · Prompt Enhancement</p>')

                style_dropdown = gr.Dropdown(
                    choices=style_names,
                    value=style_names[0],
                    label="Artistic style",
                )

                enhance_btn = gr.Button(
                    "✨ Enhance Prompt",
                    variant="secondary",
                )

                original_prompt_display = gr.Textbox(
                    label="Original prompt",
                    interactive=False,
                    lines=2,
                    elem_classes=["s2s-original-prompt"],
                )

                enhanced_prompt_box = gr.Textbox(
                    label="Enhanced prompt  —  edit before generating",
                    placeholder="Click Enhance Prompt to populate this…",
                    lines=3,
                    elem_classes=["s2s-enhanced-prompt"],
                )

                enhance_status = gr.Markdown(
                    "", elem_classes=["s2s-status"]
                )

                # ── C. Generation Settings ────────────────────────────────
                gr.HTML('<p class="s2s-section">C · Generation Settings</p>')

                negative_prompt_box = gr.Textbox(
                    label="Negative prompt",
                    placeholder="blurry, low quality, watermark…",
                    lines=2,
                )

                with gr.Row():
                    steps_slider = gr.Slider(
                        minimum=1, maximum=150, value=25, step=1,
                        label="Inference steps",
                    )
                    cfg_slider = gr.Slider(
                        minimum=1.0, maximum=20.0, value=7.5, step=0.5,
                        label="Guidance scale (CFG)",
                    )

                with gr.Row():
                    seed_input = gr.Number(
                        label="Seed",
                        value=42,
                        precision=0,
                        minimum=0,
                        scale=2,
                    )
                    random_seed_checkbox = gr.Checkbox(
                        label="Random seed",
                        value=False,
                        scale=1,
                    )

            # ----------------------------------------------------------------
            # Right column — output
            # ----------------------------------------------------------------
            with gr.Column(scale=5, min_width=360):

                gr.HTML('<p class="s2s-section">D · Output</p>')

                generate_btn = gr.Button(
                    "🚀 Generate Image",
                    variant="primary",
                    elem_classes=["s2s-generate-btn"],
                )

                generate_status = gr.Markdown(
                    "", elem_classes=["s2s-status"]
                )

                output_image = gr.Image(
                    label="Generated image",
                    type="filepath",
                    interactive=False,
                    elem_classes=["s2s-output-image"],
                    height=480,
                )

                with gr.Row():
                    seed_display = gr.Textbox(
                        label="Seed used",
                        interactive=False,
                        scale=1,
                        elem_classes=["s2s-meta"],
                    )
                    final_prompt_display = gr.Textbox(
                        label="Final prompt",
                        interactive=False,
                        lines=3,
                        scale=3,
                        elem_classes=["s2s-meta"],
                    )

        # --------------------------------------------------------------------
        # Event wiring — identical to Stage 5 logic, only layout changed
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
    demo = build_ui()
    demo.launch(
        theme=_build_theme(),
        css=CUSTOM_CSS,
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
        server_name="0.0.0.0",
        allowed_paths=[str(ASSETS_DIR)],   # lets Gradio serve the logo
    )
