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
