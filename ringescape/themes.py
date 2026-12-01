"""Colour themes. Pass --theme <name> or --theme path/to/theme.json.

A JSON theme only needs the keys you want to change; everything else is
taken from the "base" theme named inside it (default: midnight), e.g.

    {"base": "ember", "palette": [[0, 255, 160], [0, 160, 255]], "glow": [0, 255, 200]}
"""

from __future__ import annotations

import json
from pathlib import Path

THEMES: dict[str, dict] = {
    # Blue / lavender look (like video_1): thick pale rings, white glow.
    "midnight": {
        "background": [18, 18, 44],      # colour showing through the gaps
        "vignette": [8, 8, 20],          # colour at the screen corners
        "inner": [6, 6, 12],             # the disc the ball lives in
        "palette": [[150, 150, 218], [118, 118, 190], [168, 162, 232]],
        "band_rings": 140,               # rings per colour band (bands drift inward as rings pop)
        "center_color": [244, 244, 255], # rings near the middle fade towards this
        "center_fade": 0.10,             # ...over this distance (screen widths)
        "outer_dim": 0.45,               # how much darker the outermost rings get (0..1)
        "line_fill": 0.72,               # ring thickness as a fraction of ring spacing
        "glow": [205, 205, 255],
        "glow_base": 0.55,               # resting glow strength
        "glow_flash": 0.45,              # extra glow while rings are breaking
        "rim": [255, 255, 255],
        "spark": [255, 255, 255],
        "text": [255, 255, 255],
        "ball_colors": [[255, 210, 60], [200, 90, 255], [60, 230, 230], [90, 240, 120], [255, 110, 180]],
    },
    # Orange / gold look (like video_2): fine bright lines, gold rim, sparks.
    "ember": {
        "background": [12, 10, 28],
        "vignette": [8, 6, 18],
        "inner": [28, 22, 62],
        "palette": [[255, 205, 40], [245, 150, 35], [225, 90, 35], [250, 175, 45]],
        "band_rings": 110,
        "center_color": [255, 238, 110],
        "center_fade": 0.04,
        "outer_dim": 0.35,
        "line_fill": 0.45,
        "glow": [255, 200, 40],
        "glow_base": 0.30,
        "glow_flash": 0.60,
        "rim": [255, 235, 60],
        "spark": [255, 245, 220],
        "text": [255, 255, 255],
        "ball_colors": [[60, 230, 200], [200, 90, 255], [90, 240, 120], [255, 110, 180], [70, 140, 255], [255, 170, 60]],
    },
    # Pink / cyan synthwave.
    "neon": {
        "background": [10, 6, 24],
        "vignette": [4, 2, 12],
        "inner": [10, 6, 20],
        "palette": [[255, 60, 200], [140, 70, 255], [40, 200, 255]],
        "band_rings": 90,
        "center_color": [255, 230, 255],
        "center_fade": 0.06,
        "outer_dim": 0.4,
        "line_fill": 0.5,
        "glow": [255, 90, 230],
        "glow_base": 0.35,
        "glow_flash": 0.6,
        "rim": [255, 200, 255],
        "spark": [200, 255, 255],
        "text": [255, 255, 255],
        "ball_colors": [[255, 255, 120], [60, 255, 200], [255, 140, 60], [255, 255, 255]],
    },
    # Green / teal.
    "mint": {
        "background": [6, 22, 24],
        "vignette": [2, 10, 12],
        "inner": [4, 14, 16],
        "palette": [[90, 230, 180], [50, 190, 170], [120, 240, 210]],
        "band_rings": 120,
        "center_color": [230, 255, 245],
        "center_fade": 0.08,
        "outer_dim": 0.45,
        "line_fill": 0.65,
        "glow": [160, 255, 220],
        "glow_base": 0.45,
        "glow_flash": 0.5,
        "rim": [230, 255, 245],
        "spark": [255, 255, 255],
        "text": [255, 255, 255],
        "ball_colors": [[255, 210, 60], [255, 110, 180], [120, 150, 255], [255, 255, 255]],
    },
    # Soft pink / peach / butter / mint / sky / lilac, with dusky lavender gaps.
    # The rings are pale, so bloom and glow are kept low to stop it washing out.
    "pastel": {
        "background": [104, 86, 146],
        "vignette": [84, 68, 126],
        "inner": [46, 36, 72],
        "palette": [[255, 173, 190], [255, 205, 168], [250, 234, 160], [168, 228, 190], [160, 208, 248],
                    [204, 178, 246]],
        "band_rings": 55,
        "center_color": [255, 240, 246],
        "center_fade": 0.03,
        "outer_dim": 0.08,
        "line_fill": 0.88,
        "glow": [255, 190, 220],
        "glow_base": 0.10,
        "glow_flash": 0.22,
        "rim": [255, 244, 250],
        "spark": [255, 226, 240],
        "text": [255, 255, 255],
        "ball_colors": [[255, 150, 180], [150, 225, 190], [255, 225, 130], [150, 200, 255], [210, 170, 255]],
        "bloom": 0.12,
        "bloom_threshold": 0.95,
        "vignette_amount": 0.08,
    },
    # Cherry blossom: pink and white petals on deep plum.
    "sakura": {
        "background": [58, 20, 46],
        "vignette": [28, 8, 24],
        "inner": [30, 10, 26],
        "palette": [[255, 158, 190], [255, 218, 228], [226, 104, 150]],
        "band_rings": 80,
        "center_color": [255, 240, 245],
        "center_fade": 0.06,
        "outer_dim": 0.30,
        "line_fill": 0.66,
        "glow": [255, 150, 195],
        "glow_base": 0.30,
        "glow_flash": 0.45,
        "rim": [255, 226, 236],
        "spark": [255, 214, 228],
        "text": [255, 255, 255],
        "ball_colors": [[170, 240, 150], [255, 236, 150], [150, 220, 255], [255, 130, 170]],
        "bloom": 0.26,
        "bloom_threshold": 0.9,
    },
    # Dusk sky: yellow -> orange -> coral -> magenta -> violet.
    "sunset": {
        "background": [38, 14, 52],
        "vignette": [16, 6, 30],
        "inner": [24, 10, 40],
        "palette": [[255, 196, 92], [255, 128, 80], [240, 72, 112], [160, 52, 150], [84, 44, 140]],
        "band_rings": 70,
        "center_color": [255, 232, 160],
        "center_fade": 0.05,
        "outer_dim": 0.30,
        "line_fill": 0.64,
        "glow": [255, 140, 90],
        "glow_base": 0.32,
        "glow_flash": 0.50,
        "rim": [255, 226, 170],
        "spark": [255, 232, 190],
        "text": [255, 255, 255],
        "ball_colors": [[90, 230, 255], [255, 240, 130], [160, 255, 170], [255, 150, 220]],
    },
    # Deep sea: navy -> royal blue -> turquoise.
    "ocean": {
        "background": [2, 12, 40],
        "vignette": [0, 4, 20],
        "inner": [2, 10, 30],
        "palette": [[0, 108, 224], [0, 184, 224], [22, 56, 160], [64, 222, 230]],
        "band_rings": 85,
        "center_color": [200, 250, 255],
        "center_fade": 0.06,
        "outer_dim": 0.45,
        "line_fill": 0.60,
        "glow": [40, 170, 255],
        "glow_base": 0.42,
        "glow_flash": 0.50,
        "rim": [190, 245, 255],
        "spark": [210, 250, 255],
        "text": [255, 255, 255],
        "ball_colors": [[255, 160, 70], [255, 232, 110], [255, 120, 150], [200, 255, 170]],
    },
    # Crimson and dark red on black.
    "inferno": {
        "background": [16, 2, 4],
        "vignette": [6, 0, 2],
        "inner": [14, 4, 6],
        "palette": [[232, 22, 36], [128, 6, 24], [255, 72, 40], [84, 4, 18]],
        "band_rings": 75,
        "center_color": [255, 130, 90],
        "center_fade": 0.05,
        "outer_dim": 0.40,
        "line_fill": 0.58,
        "glow": [255, 40, 24],
        "glow_base": 0.45,
        "glow_flash": 0.65,
        "rim": [255, 150, 110],
        "spark": [255, 190, 120],
        "text": [255, 255, 255],
        "ball_colors": [[255, 226, 90], [255, 255, 255], [90, 220, 255], [255, 150, 50]],
    },
    # Deep space: violet, indigo and a magenta nebula band.
    "galaxy": {
        "background": [8, 4, 26],
        "vignette": [2, 0, 10],
        "inner": [4, 2, 14],
        "palette": [[96, 52, 220], [48, 34, 140], [196, 60, 206], [62, 84, 230]],
        "band_rings": 100,
        "center_color": [226, 204, 255],
        "center_fade": 0.08,
        "outer_dim": 0.50,
        "line_fill": 0.48,
        "glow": [150, 80, 255],
        "glow_base": 0.45,
        "glow_flash": 0.55,
        "rim": [222, 200, 255],
        "spark": [240, 230, 255],
        "text": [255, 255, 255],
        "ball_colors": [[120, 255, 240], [255, 220, 110], [255, 130, 210], [255, 255, 255]],
    },
    # Luxury: champagne and antique gold on black.
    "gold": {
        "background": [8, 7, 5],
        "vignette": [2, 2, 1],
        "inner": [10, 9, 7],
        "palette": [[206, 164, 84], [116, 84, 34], [240, 214, 152], [156, 116, 50]],
        "band_rings": 60,
        "center_color": [255, 240, 204],
        "center_fade": 0.05,
        "outer_dim": 0.40,
        "line_fill": 0.55,
        "glow": [230, 180, 90],
        "glow_base": 0.28,
        "glow_flash": 0.45,
        "rim": [255, 236, 190],
        "spark": [255, 240, 200],
        "text": [255, 255, 255],
        "ball_colors": [[255, 255, 255], [90, 240, 190], [120, 180, 255], [255, 110, 120]],
    },
    # Black and white; the ball is the only colour on screen.
    "mono": {
        "background": [8, 8, 8],
        "vignette": [0, 0, 0],
        "inner": [8, 8, 8],
        "palette": [[222, 222, 222], [110, 110, 110], [170, 170, 170], [62, 62, 62]],
        "band_rings": 80,
        "center_color": [255, 255, 255],
        "center_fade": 0.05,
        "outer_dim": 0.35,
        "line_fill": 0.60,
        "glow": [255, 255, 255],
        "glow_base": 0.22,
        "glow_flash": 0.45,
        "rim": [255, 255, 255],
        "spark": [255, 255, 255],
        "text": [255, 255, 255],
        "ball_colors": [[255, 48, 64], [255, 214, 0], [0, 200, 255], [70, 240, 110]],
        "bloom": 0.28,
    },
    # Full spectrum, saturated.
    "rainbow": {
        "background": [10, 10, 16],
        "vignette": [2, 2, 6],
        "inner": [8, 8, 14],
        "palette": [[255, 58, 70], [255, 146, 36], [255, 226, 50], [62, 214, 92], [36, 190, 245], [84, 92, 245],
                    [206, 74, 235]],
        "band_rings": 45,
        "center_color": [255, 255, 255],
        "center_fade": 0.03,
        "outer_dim": 0.25,
        "line_fill": 0.62,
        "glow": [255, 255, 255],
        "glow_base": 0.18,
        "glow_flash": 0.40,
        "rim": [255, 255, 255],
        "spark": [255, 255, 255],
        "text": [255, 255, 255],
        "ball_colors": [[255, 255, 255], [255, 226, 60], [60, 230, 255], [255, 110, 200], [120, 255, 120]],
        "bloom": 0.30,
    },
    # Acid green / lime with purple bands.
    "toxic": {
        "background": [10, 8, 18],
        "vignette": [3, 2, 8],
        "inner": [8, 8, 12],
        "palette": [[164, 255, 20], [70, 196, 24], [104, 40, 168], [206, 255, 70]],
        "band_rings": 80,
        "center_color": [240, 255, 180],
        "center_fade": 0.05,
        "outer_dim": 0.40,
        "line_fill": 0.50,
        "glow": [150, 255, 40],
        "glow_base": 0.32,
        "glow_flash": 0.55,
        "rim": [230, 255, 160],
        "spark": [230, 255, 190],
        "text": [255, 255, 255],
        "ball_colors": [[220, 110, 255], [255, 255, 255], [255, 120, 60], [70, 230, 255]],
        "bloom": 0.30,
    },
}


# Optional look settings (GPU renderer). Any theme may override them.
LOOK_DEFAULTS = {
    "bloom": 0.38,            # strength of the bloom glow on bright things
    "bloom_threshold": 0.8,   # brightness where bloom starts
    "grain": 0.022,           # film grain amount (also helps TikTok's encoder keep detail)
    "vignette_amount": 0.18,  # extra edge darkening
    "aberration": 0.004,      # peak chromatic aberration on the drop / finale
}


def load_theme(name_or_path: str) -> dict:
    if name_or_path in THEMES:
        return {**LOOK_DEFAULTS, **THEMES[name_or_path]}
    p = Path(name_or_path)
    if not p.is_file():
        raise SystemExit(f"Unknown theme '{name_or_path}'. Built-in themes: {', '.join(THEMES)} "
                         f"(or give a path to a .json theme file)")
    data = json.loads(p.read_text(encoding="utf-8"))
    base = data.pop("base", "midnight")
    if base not in THEMES:
        raise SystemExit(f"Theme file {p} has unknown base '{base}'")
    theme = {**LOOK_DEFAULTS, **THEMES[base]}
    unknown = set(data) - set(theme)
    if unknown:
        raise SystemExit(f"Theme file {p} has unknown keys: {', '.join(sorted(unknown))}")
    theme.update(data)
    return theme
