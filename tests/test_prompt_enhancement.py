"""
Unit tests for the prompt enhancement module.

No model downloads required. All tests run purely on Python logic.
"""

import pytest
from src.prompt_enhancement import enhance_prompt, get_style_names, STYLE_PRESETS


# ---------------------------------------------------------------------------
# Style preset integrity
# ---------------------------------------------------------------------------

class TestStylePresets:
    def test_exactly_five_styles(self):
        assert len(STYLE_PRESETS) == 5

    def test_expected_style_names_present(self):
        expected = {"Photorealistic", "Anime", "3D Render", "Watercolor", "Digital Art"}
        assert set(STYLE_PRESETS.keys()) == expected

    def test_no_preset_description_is_empty(self):
        for name, description in STYLE_PRESETS.items():
            assert description.strip(), f"Style '{name}' has an empty description."

    def test_get_style_names_returns_all_five(self):
        names = get_style_names()
        assert len(names) == 5
        assert set(names) == set(STYLE_PRESETS.keys())

    def test_get_style_names_preserves_order(self):
        # Order matters for the Gradio dropdown.
        assert get_style_names() == list(STYLE_PRESETS.keys())


# ---------------------------------------------------------------------------
# Confirmed preset wording (exact strings from M6)
# ---------------------------------------------------------------------------

class TestPresetWording:
    def test_photorealistic_wording(self):
        assert STYLE_PRESETS["Photorealistic"] == (
            "photorealistic, realistic textures, natural lighting"
        )

    def test_anime_wording(self):
        assert STYLE_PRESETS["Anime"] == (
            "anime art style, detailed illustration, vibrant colors"
        )

    def test_3d_render_wording(self):
        assert STYLE_PRESETS["3D Render"] == (
            "3D render, realistic materials, cinematic lighting"
        )

    def test_watercolor_wording(self):
        assert STYLE_PRESETS["Watercolor"] == (
            "watercolor painting, soft brush strokes, artistic"
        )

    def test_digital_art_wording(self):
        assert STYLE_PRESETS["Digital Art"] == (
            "digital artwork, highly detailed, creative composition"
        )


# ---------------------------------------------------------------------------
# enhance_prompt: return type and structure
# ---------------------------------------------------------------------------

class TestEnhancePromptReturnStructure:
    def test_returns_dict(self):
        result = enhance_prompt("a cat", "Anime")
        assert isinstance(result, dict)

    def test_returns_original_key(self):
        result = enhance_prompt("a cat", "Anime")
        assert "original" in result

    def test_returns_enhanced_key(self):
        result = enhance_prompt("a cat", "Anime")
        assert "enhanced" in result

    def test_original_is_never_modified(self):
        prompt = "a cat"
        result = enhance_prompt(prompt, "Anime")
        assert result["original"] == prompt


# ---------------------------------------------------------------------------
# enhance_prompt: all five styles produce correct output
# ---------------------------------------------------------------------------

class TestAllFiveStyles:
    @pytest.mark.parametrize("style", [
        "Photorealistic",
        "Anime",
        "3D Render",
        "Watercolor",
        "Digital Art",
    ])
    def test_enhanced_contains_original_prompt(self, style):
        prompt = "a mountain at sunset"
        result = enhance_prompt(prompt, style)
        assert result["enhanced"].startswith(prompt)

    @pytest.mark.parametrize("style", [
        "Photorealistic",
        "Anime",
        "3D Render",
        "Watercolor",
        "Digital Art",
    ])
    def test_enhanced_contains_style_description(self, style):
        prompt = "a mountain at sunset"
        result = enhance_prompt(prompt, style)
        assert STYLE_PRESETS[style] in result["enhanced"]

    @pytest.mark.parametrize("style", [
        "Photorealistic",
        "Anime",
        "3D Render",
        "Watercolor",
        "Digital Art",
    ])
    def test_enhanced_ends_with_high_quality(self, style):
        result = enhance_prompt("a mountain at sunset", style)
        assert result["enhanced"].endswith("high quality")

    def test_photorealistic_exact_output(self):
        result = enhance_prompt("a dog on a beach", "Photorealistic")
        assert result["enhanced"] == (
            "a dog on a beach, photorealistic, realistic textures, "
            "natural lighting, high quality"
        )

    def test_anime_exact_output(self):
        result = enhance_prompt("a dog on a beach", "Anime")
        assert result["enhanced"] == (
            "a dog on a beach, anime art style, detailed illustration, "
            "vibrant colors, high quality"
        )


# ---------------------------------------------------------------------------
# enhance_prompt: edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_prompt_returns_empty_enhanced(self):
        result = enhance_prompt("", "Anime")
        assert result["original"] == ""
        assert result["enhanced"] == ""

    def test_whitespace_only_prompt_preserves_original_and_empty_enhanced(self):
        # original is kept raw; enhanced is empty because stripped content is empty.
        result = enhance_prompt("   ", "Anime")
        assert result["original"] == "   "
        assert result["enhanced"] == ""

    def test_none_prompt_raises_value_error(self):
        with pytest.raises(ValueError):
            enhance_prompt(None, "Anime")

    def test_unknown_style_returns_prompt_with_quality_suffix(self):
        result = enhance_prompt("a futuristic city", "Impressionist")
        assert result["original"] == "a futuristic city"
        assert result["enhanced"] == "a futuristic city, high quality"

    def test_empty_style_string_treated_as_unknown(self):
        result = enhance_prompt("a futuristic city", "")
        assert result["enhanced"] == "a futuristic city, high quality"

    def test_original_is_preserved_exactly_including_whitespace(self):
        # The raw input must be returned unchanged in "original".
        result = enhance_prompt("  a cat  ", "Anime")
        assert result["original"] == "  a cat  "

    def test_enhanced_is_different_from_original_for_known_style(self):
        result = enhance_prompt("a cat", "Anime")
        assert result["enhanced"] != result["original"]


