"""
Rule-based prompt enhancement with artistic style presets.

Confirmed M6 implementation — do not alter preset wording without approval.
"""

# Exact wording confirmed by user. Do not change without approval.
STYLE_PRESETS: dict[str, str] = {
    "Photorealistic": "photorealistic, realistic textures, natural lighting",
    "Anime": "anime art style, detailed illustration, vibrant colors",
    "3D Render": "3D render, realistic materials, cinematic lighting",
    "Watercolor": "watercolor painting, soft brush strokes, artistic",
    "Digital Art": "digital artwork, highly detailed, creative composition",
}


def get_style_names() -> list[str]:
    """Return the list of available style names in definition order."""
    return list(STYLE_PRESETS.keys())


def enhance_prompt(prompt: str, style: str) -> dict[str, str]:
    """
    Enhance a text prompt with a named artistic style.

    Args:
        prompt: The user's original prompt text.
        style:  One of the keys in STYLE_PRESETS.

    Returns:
        A dict with two keys:
            "original": the prompt exactly as received, never modified.
            "enhanced": the rule-based enhancement result.

    Raises:
        ValueError: if prompt is None (wrong type).
    """
    if prompt is None:
        raise ValueError("prompt must be a string, got None.")

    stripped = prompt.strip()

    if not stripped:
        return {"original": prompt, "enhanced": ""}

    style_description = STYLE_PRESETS.get(style, "")

    if style_description:
        enhanced = f"{stripped}, {style_description}, high quality"
    else:
        # Unknown or empty style — return stripped prompt with quality suffix only.
        enhanced = f"{stripped}, high quality"

    return {"original": prompt, "enhanced": enhanced}
