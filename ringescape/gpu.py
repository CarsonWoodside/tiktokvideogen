"""GPU renderer (moderngl, headless OpenGL 3.3).

* Rings are drawn analytically in a fragment shader: every pixel works out
  which ring it is on and whether its angle is inside that ring's gap, with
  exact anti-aliasing on every edge. No stair-stepping, no moire.
* Everything else (ball, trail, sparks, shattered ring fragments, shockwaves,
  ripples) is instanced SDF sprites.
* Post: multi-scale bloom, chromatic aberration on big moments, vignette,
  soft-knee tone mapping, film grain. Optional 2x supersampling.
* Text (Anton, OFL) is rendered with pygame into cached textures and composited
  last so it stays razor sharp. Layout respects TikTok's on-screen UI.

The simulation is untouched -- this only reads its state -- so seeds still
reproduce exactly and previews match final renders.
"""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import moderngl
import numpy as np
import pygame

from .sim import TAU, Event, Simulation
from .video import layout, outlined, wrap

FONT_DEFAULT = str(Path(__file__).parent / "fonts" / "Anton-Regular.ttf")
MAX_GAPS = 4

# TikTok UI overlays (fractions of a 9:16 frame): keep text out of these.
SAFE_TOP = 0.08          # status bar + Following/For You tabs
SAFE_BOTTOM = 0.17       # caption, sound name
SAFE_RIGHT = 0.12        # like / comment / share column (from ~40% height down)

FULLSCREEN_VS = """
#version 330
in vec2 in_pos;
out vec2 uv;
void main() { uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

SCENE_FS = """
#version 330
#define PI 3.14159265
#define TAU 6.28318531
uniform vec4 u_panel;        // x, y, w, h in framebuffer pixels (y down)
uniform float u_px;          // framebuffer pixels per sim unit
uniform float u_zoom;
uniform vec2 u_shake;
uniform float u_inner, u_spacing, u_shift, u_halfw, u_rin, u_reveal, u_diag;
uniform int u_count, u_gaps, u_has_rings;
uniform sampler2D u_rings;
uniform vec3 u_bg, u_vig, u_inner_col, u_rim_col, u_glow_col;
uniform float u_glow, u_rimw;
out vec4 f;
void main() {
    vec2 pp = gl_FragCoord.xy - (u_panel.xy + u_panel.zw * 0.5);
    vec2 q = (pp - u_shake) / u_zoom;
    vec2 p = q / u_px;
    float r = length(p);
    float th = atan(p.y, p.x);
    float pix = 1.0 / (u_px * u_zoom);
    float dn = length(pp) / u_diag;
    vec3 col = mix(u_bg, u_vig, pow(clamp(dn, 0.0, 1.0), 1.5));
    if (u_has_rings == 1) {
        float kf = (r - u_inner) / u_spacing - u_shift;
        int k = int(floor(kf + 0.5));
        if (k >= 0 && k < u_count) {
            float R = u_inner + (float(k) + u_shift) * u_spacing;
            if (R >= u_reveal) {
                float cov = clamp(0.5 - (abs(r - R) - u_halfw) / pix, 0.0, 1.0);
                if (cov > 0.0) {
                    float solid = 1.0;
                    for (int g = 0; g < u_gaps; g++) {
                        vec4 gp = texelFetch(u_rings, ivec2(k, 1 + g), 0);
                        if (gp.y <= 0.0) continue;
                        float a = abs(mod(th - gp.x + PI, TAU) - PI);
                        solid = min(solid, clamp(0.5 + (a - gp.y) * r / pix, 0.0, 1.0));
                    }
                    vec3 rc = texelFetch(u_rings, ivec2(k, 0), 0).rgb;
                    col = mix(col, rc, cov * solid);
                }
            }
        }
        float hv = pow(exp(-max(r - u_rin, 0.0) / (u_rin * 0.55)), 1.6) * smoothstep(u_rin * 0.85, u_rin, r);
        col += u_glow_col * u_glow * hv;
        col = mix(col, u_inner_col, clamp(0.5 - (r - (u_rin - pix)) / pix, 0.0, 1.0));
        col = mix(col, u_rim_col, clamp(0.5 - (abs(r - u_rin) - u_rimw * 0.5) / pix, 0.0, 1.0));
    }
    f = vec4(col, 1.0);
}
"""

SPRITE_VS = """
#version 330
in vec2 in_corner;
in vec2 i_center;
in vec2 i_ext;
in float i_angle;
in vec4 i_color;
in float i_kind;
in vec2 i_param;
uniform vec2 u_screen;
out vec2 v_q;
out vec4 v_color;
out vec2 v_ext;
out vec2 v_param;
flat out int v_kind;
void main() {
    vec2 ext = i_ext + vec2(1.5);
    vec2 q = in_corner * ext;
    float c = cos(i_angle), s = sin(i_angle);
    vec2 w = vec2(c * q.x - s * q.y, s * q.x + c * q.y) + i_center;
    gl_Position = vec4(w / u_screen * 2.0 - 1.0, 0.0, 1.0);
    v_q = q; v_color = i_color; v_ext = i_ext; v_param = i_param; v_kind = int(i_kind + 0.5);
}
"""

SPRITE_FS = """
#version 330
in vec2 v_q;
in vec4 v_color;
in vec2 v_ext;
in vec2 v_param;
flat in int v_kind;
out vec4 f;
void main() {
    float a;
    if (v_kind == 0) {            // filled ellipse
        float d = (length(v_q / v_ext) - 1.0) * min(v_ext.x, v_ext.y);
        a = clamp(0.5 - d, 0.0, 1.0);
    } else if (v_kind == 1) {     // ring outline: param = (width, radius)
        float d = abs(length(v_q) - v_param.y) - v_param.x * 0.5;
        a = clamp(0.5 - d, 0.0, 1.0);
    } else if (v_kind == 2) {     // capsule: param = (half length, radius)
        float d = length(vec2(max(abs(v_q.x) - v_param.x, 0.0), v_q.y)) - v_param.y;
        a = clamp(0.5 - d, 0.0, 1.0);
    } else {                      // soft glow blob
        a = pow(clamp(1.0 - length(v_q) / v_ext.x, 0.0, 1.0), 2.2);
    }
    a *= v_color.a;
    f = vec4(v_color.rgb * a, a);
}
"""

BRIGHT_FS = """
#version 330
uniform sampler2D t;
uniform vec2 texel;
uniform float th;
in vec2 uv;
out vec4 f;
vec3 pick(vec2 o) {
    vec3 c = texture(t, uv + o).rgb;
    float l = max(c.r, max(c.g, c.b));
    return c * smoothstep(th, th + 0.35, l);
}
void main() {
    vec3 c = pick(vec2(0.0)) * 4.0 + pick(-texel) + pick(texel)
           + pick(vec2(texel.x, -texel.y)) + pick(vec2(-texel.x, texel.y));
    f = vec4(c / 8.0, 1.0);
}
"""

DOWN_FS = """
#version 330
uniform sampler2D t;
uniform vec2 texel;
in vec2 uv;
out vec4 f;
void main() {
    vec3 c = texture(t, uv).rgb * 4.0 + texture(t, uv - texel).rgb + texture(t, uv + texel).rgb
           + texture(t, uv + vec2(texel.x, -texel.y)).rgb + texture(t, uv - vec2(texel.x, -texel.y)).rgb;
    f = vec4(c / 8.0, 1.0);
}
"""

UP_FS = """
#version 330
uniform sampler2D t;       // smaller level being upsampled
uniform sampler2D base;    // same-size downsampled level to add
uniform vec2 texel;
in vec2 uv;
out vec4 f;
void main() {
    vec3 c = texture(t, uv + vec2(-texel.x * 2.0, 0.0)).rgb + texture(t, uv + vec2(texel.x * 2.0, 0.0)).rgb
           + texture(t, uv + vec2(0.0, -texel.y * 2.0)).rgb + texture(t, uv + vec2(0.0, texel.y * 2.0)).rgb
           + (texture(t, uv + texel).rgb + texture(t, uv - texel).rgb
              + texture(t, uv + vec2(texel.x, -texel.y)).rgb + texture(t, uv - vec2(texel.x, -texel.y)).rgb) * 2.0;
    f = vec4(c / 12.0 + texture(base, uv).rgb, 1.0);
}
"""

POST_FS = """
#version 330
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform vec2 u_res;
uniform float u_bloom_k, u_grain, u_frame, u_vig;
uniform vec4 u_panels[4];
uniform vec4 u_fx[4];       // white, dim, aberration, unused
uniform int u_npan;
in vec2 uv;
out vec4 f;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float knee(float x) { return x < 0.8 ? x : 0.8 + 0.2 * (1.0 - exp(-(x - 0.8) / 0.2)); }
void main() {
    vec2 px = uv * u_res;
    vec4 fx = vec4(0.0);
    for (int i = 0; i < u_npan; i++) {
        vec4 r = u_panels[i];
        if (px.x >= r.x && px.x < r.x + r.z && px.y >= r.y && px.y < r.y + r.w) fx = u_fx[i];
    }
    vec3 c;
    if (fx.z > 0.0) {
        vec2 d = (uv - 0.5) * fx.z;
        c = vec3(texture(u_scene, uv + d).r, texture(u_scene, uv).g, texture(u_scene, uv - d).b);
    } else {
        c = texture(u_scene, uv).rgb;
    }
    c += texture(u_bloom, uv).rgb * u_bloom_k;
    c += vec3(fx.x);
    c *= 1.0 - fx.y;
    float v = length(uv - 0.5) * 1.414;
    c *= 1.0 - u_vig * v * v;
    c = vec3(knee(c.r), knee(c.g), knee(c.b));
    c += (hash(px + vec2(u_frame * 7.13, u_frame * 3.71)) - 0.5) * u_grain;
    f = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

TEXT_VS = """
#version 330
in vec2 in_corner;
uniform vec4 u_rect;
uniform vec2 u_screen;
out vec2 v_uv;
void main() {
    vec2 c = in_corner * 0.5 + 0.5;
    v_uv = c;
    gl_Position = vec4((u_rect.xy + c * u_rect.zw) / u_screen * 2.0 - 1.0, 0.0, 1.0);
}
"""

TEXT_FS = """
#version 330
uniform sampler2D u_tex;
uniform float u_alpha;
in vec2 v_uv;
out vec4 f;
void main() { vec4 c = texture(u_tex, v_uv); f = vec4(c.rgb, c.a * u_alpha); }
"""

BOX_FS = """
#version 330
uniform vec4 u_color;
out vec4 f;
void main() { f = u_color; }
"""

DOWNSAMPLE_FS = """
#version 330
uniform sampler2D t;
uniform vec2 texel;
uniform int s;
in vec2 uv;
out vec4 f;
void main() {
    vec3 c = vec3(0.0);
    vec2 o = uv - texel * (float(s) - 1.0) * 0.5;
    for (int y = 0; y < s; y++) for (int x = 0; x < s; x++) c += texture(t, o + texel * vec2(x, y)).rgb;
    f = vec4(c / float(s * s), 1.0);
}
"""


def _c(rgb) -> np.ndarray:
    return np.array(rgb, np.float32) / 255.0


class Panel:
    """Per-ball state for the GPU renderer: effects, particles, camera."""

    def __init__(self, sim: Simulation, theme: dict, rect, ss: int, racer_color=None, finale=True, seed=0):
        self.sim, self.cfg, self.th = sim, sim.cfg, theme
        sim.record_trace = True
        self.x, self.y, self.w, self.h = rect                 # framebuffer pixels
        self.px = float(min(self.w, self.h * 0.9))           # framebuffer px per sim unit
        self.ss = ss
        self.finale = finale
        self.rng = np.random.default_rng(seed)
        self.ball_colors = [list(racer_color)] if racer_color else theme["ball_colors"]
        n = self.cfg.rings
        pal = np.array(theme["palette"], np.float32)
        band = max(1, theme["band_rings"])
        pos = (np.arange(n) / band) % len(pal)
        i0 = np.floor(pos).astype(int)
        f = (pos - i0)[:, None]
        f = f * f * (3 - 2 * f)
        self.ring_rgb = (pal[i0] * (1 - f) + pal[(i0 + 1) % len(pal)] * f) / 255.0
        self.phase = np.array(sim.phase, np.float64)
        self.half = np.array(sim.half_gap, np.float64)
        self.G = min(MAX_GAPS, self.phase.shape[1])
        self.max_r = math.hypot(self.w, self.h) / 2.0 / self.px + self.cfg.ring_spacing * 2
        self.kmax = int(math.ceil((self.max_r - self.cfg.inner_radius) / self.cfg.ring_spacing)) + 4

        self.flash = self.white = self.shake = self.punch = self.ca = self.pulse = 0.0
        self.squash_age, self.squash_ang = 9.0, 0.0
        self.waves: list[list[float]] = []      # [age, dur, r0, r1, width] sim units
        self.ripples: list[list[float]] = []    # [age, x, y, color...]
        self.trail: deque = deque(maxlen=40)
        self.subframes: list = [(sim.x, sim.y)]
        self.cam = (0.0, 0.0)
        # sparks / explosion: pos(2) vel(2) life max size col(3)
        self.sp = np.zeros((0, 10))
        # shattered fragments: pos(2) vel(2) ang angvel life max halflen col(3)
        self.fr = np.zeros((0, 12))

    # ---------------------------------------------------------------- events
    def _ring_color(self, i: int) -> np.ndarray:
        th = self.th
        R = self.sim.ring_radius(0) * self.px
        t = min(1.0, max(0.0, (R - self.cfg.inner_radius * self.px) / max(th["center_fade"] * self.px, 1.0)))
        return _c(th["center_color"]) * (1 - t) + self.ring_rgb[i] * t

    def _shatter(self, pops: list[Event]) -> None:
        sim, c = self.sim, self.cfg
        R = sim.ring_radius(0)
        rows = []
        for e in pops[-6:]:                       # cap per frame
            i = c.rings - e.remaining - 1
            if i < 0 or i >= c.rings:
                continue
            off = sim.ring_offset(i)
            gaps = [(p + off, h) for p, h in zip(self.phase[i], self.half[i])]
            col = self._ring_color(i)
            got, tries = 0, 0
            while got < 7 and tries < 30:
                tries += 1
                a = self.rng.uniform(0, TAU)
                if any(abs((a - g + math.pi) % TAU - math.pi) < h for g, h in gaps):
                    continue
                got += 1
                rad = R + self.rng.normal(0, c.ring_spacing * 0.3)
                speed = self.rng.uniform(0.05, 0.32)
                tang = self.rng.normal(0, 0.12)
                vx = math.cos(a) * speed - math.sin(a) * tang
                vy = math.sin(a) * speed + math.cos(a) * tang
                life = self.rng.uniform(0.35, 0.8)
                rows.append([math.cos(a) * rad, math.sin(a) * rad, vx, vy, a + math.pi / 2,
                             self.rng.normal(0, 9), life, life, self.rng.uniform(0.008, 0.02), *col])
        if rows:
            self.fr = np.vstack([self.fr, np.array(rows)])[-1500:]

    def _sparks(self, pops: list[Event]) -> None:
        R = self.sim.ring_radius(0)
        n_per = 4
        ang = np.repeat([e.angle for e in pops], n_per) + self.rng.normal(0, 0.12, len(pops) * n_per)
        rad = R + self.rng.normal(0, 0.004, len(ang))
        pos = np.column_stack([np.cos(ang) * rad, np.sin(ang) * rad])
        tang = np.column_stack([-np.sin(ang), np.cos(ang)]) * self.rng.normal(0, 0.07, (len(ang), 1))
        inward = -pos / rad[:, None] * self.rng.uniform(0.0, 0.06, (len(ang), 1))
        life = self.rng.uniform(0.3, 1.0, len(ang))
        col = np.broadcast_to(_c(self.th["spark"]), (len(ang), 3))
        rows = np.column_stack([pos, tang + inward, life, life, self.rng.uniform(0.0016, 0.0032, len(ang)), col])
        self.sp = np.vstack([self.sp, rows])[-5000:]

    def _explode(self) -> None:
        n = 500
        a = self.rng.uniform(0, TAU, n)
        sp = self.rng.uniform(0.12, 0.95, n)
        col = np.where(self.rng.random(n)[:, None] < 0.5,
                       _c(self.ball_colors[self.sim.bounces % len(self.ball_colors)]), _c(self.th["spark"]))
        life = self.rng.uniform(0.6, 1.7, n)
        rows = np.column_stack([np.full(n, self.sim.x), np.full(n, self.sim.y), np.cos(a) * sp, np.sin(a) * sp,
                                life, life, self.rng.uniform(0.002, 0.005, n), col])
        self.sp = np.vstack([self.sp, rows])[-5000:]

    def update(self, events: list[Event], dt: float) -> None:
        sim = self.sim
        pops = [e for e in events if e.kind == "pop"]
        self.flash = min(1.0, self.flash * math.exp(-dt * 6.0) + len(pops) * 0.12)
        self.pulse = min(1.0, self.pulse * math.exp(-dt * 9.0) + len(pops) * 0.05)
        self.white *= math.exp(-dt * 5.0)
        self.shake *= math.exp(-dt * 7.0)
        self.punch *= math.exp(-dt * 5.0)
        self.ca *= math.exp(-dt * 4.0)
        self.squash_age += dt
        if pops:
            self._sparks(pops)
            self._shatter(pops)
        R_in = sim.ring_radius(0)
        for e in events:
            if e.kind == "bounce":
                self.squash_age, self.squash_ang = 0.0, e.angle
                self.ripples.append([0.0, sim.x, sim.y])
            elif e.kind == "drop" and self.finale:
                self.white = max(self.white, 0.45)
                self.shake = max(self.shake, 0.006)
                self.punch = max(self.punch, 0.05)
                self.ca = 1.0
                self.waves.append([0.0, 0.6, R_in, R_in * 3.2, 0.012])
            elif e.kind == "finish" and self.finale:
                self.white = 0.65
                self.shake = 0.015
                self.punch = 0.04
                self.ca = 1.0
                self.waves.append([0.0, 0.9, R_in, self.max_r * 1.1, 0.02])
                self._explode()
        for w in self.waves:
            w[0] += dt
        self.waves = [w for w in self.waves if w[0] < w[1]]
        for rp in self.ripples:
            rp[0] += dt
        self.ripples = [rp for rp in self.ripples if rp[0] < 0.28]
        if len(self.sp):
            self.sp[:, 0:2] += self.sp[:, 2:4] * dt
            self.sp[:, 2:4] *= math.exp(-dt * 2.5)
            self.sp[:, 4] -= dt
            self.sp = self.sp[self.sp[:, 4] > 0]
        if len(self.fr):
            self.fr[:, 0:2] += self.fr[:, 2:4] * dt
            self.fr[:, 2:4] *= math.exp(-dt * 1.5)
            self.fr[:, 4] += self.fr[:, 5] * dt
            self.fr[:, 6] -= dt
            self.fr = self.fr[self.fr[:, 6] > 0]
        self.subframes = list(sim.trace) or [(sim.x, sim.y)]
        self.trail.extend(sim.trace)
        sim.trace.clear()
        s = self.shake * self.px
        self.cam = tuple(self.rng.normal(0, s, 2).tolist()) if s > 0.3 else (0.0, 0.0)

    # ------------------------------------------------------------- geometry
    def to_px(self, x, y):
        z = 1.0 + self.punch
        return (self.x + self.w / 2 + x * self.px * z + self.cam[0],
                self.y + self.h / 2 + y * self.px * z + self.cam[1])

    def ring_texture_data(self, reveal: float | None) -> tuple[np.ndarray, int]:
        sim, c, th = self.sim, self.cfg, self.th
        K = max(0, min(c.rings - sim.first, int((self.max_r - c.inner_radius) / c.ring_spacing - sim.shift) + 2))
        data = np.zeros((1 + MAX_GAPS, self.kmax, 4), np.float32)
        data[1:, :, 1] = -1.0
        if K <= 0:
            return data, 0
        K = min(K, self.kmax)
        idx = np.arange(sim.first, sim.first + K)
        R = (c.inner_radius + (np.arange(K) + sim.shift) * c.ring_spacing) * self.px
        t = np.clip((R - c.inner_radius * self.px) / max(th["center_fade"] * self.px, 1.0), 0, 1)[:, None]
        col = _c(th["center_color"]) * (1 - t) + self.ring_rgb[idx] * t
        dim = 1.0 - th["outer_dim"] * np.minimum(1.0, R / (self.max_r * self.px))
        data[0, :K, :3] = col * dim[:, None]
        data[0, :K, 3] = 1.0
        off = sim.spin_dir * c.spin_speed * sim.t
        offs = np.full(K, off)
        if c.swirl_amount:
            offs = offs + c.swirl_amount * np.sin(c.swirl_speed * sim.t + idx * c.swirl_twist + sim.swirl_offset)
        for g in range(self.G):
            data[1 + g, :K, 0] = (self.phase[idx, g] + offs).astype(np.float32)
            data[1 + g, :K, 1] = self.half[idx, g].astype(np.float32)
        return data, K

    def sprites(self, ball_alpha: float = 1.0, show_fx: bool = True) -> tuple[list, list]:
        """Instance rows (center, ext, angle, rgba, kind, param) -> (alpha-blended, additive)."""
        sim, c, th = self.sim, self.cfg, self.th
        z = (1.0 + self.punch) * self.px
        over, add = [], []
        cx, cy = self.to_px(0, 0)
        if show_fx:
            for age, dur, r0, r1, wd in self.waves:
                f = age / dur
                R = (r0 + (r1 - r0) * (1 - (1 - f) ** 2)) * z
                w = max(1.0, wd * z * (1 - f))
                add.append([cx, cy, R + w, R + w, 0, *(_c(th["rim"]) * (1 - f)), 1.0, 1, w, R])
            for age, bx, by in self.ripples:
                f = age / 0.28
                R = c.ball_radius * z * (1 + 3.0 * f)
                w = max(1.0, c.ball_radius * z * 0.35 * (1 - f))
                x, y = self.to_px(bx, by)
                col = _c(self.ball_colors[sim.bounces % len(self.ball_colors)]) * (1 - f) * 0.8
                add.append([x, y, R + w, R + w, 0, *col, 1.0, 1, w, R])
            if len(self.fr):
                fr = self.fr
                frac = np.clip(fr[:, 6] / fr[:, 7], 0, 1)
                for row, a in zip(fr.tolist(), frac.tolist()):
                    x, y = self.to_px(row[0], row[1])
                    hl = row[8] * z
                    rad = max(0.6, c.ring_spacing * th["line_fill"] * 0.5 * z)
                    over.append([x, y, hl + rad, rad, row[4], row[9], row[10], row[11], a * 0.95, 2, hl, rad])
            if len(self.sp):
                sp = self.sp
                frac = np.clip(sp[:, 4] / sp[:, 5], 0, 1)
                for row, a in zip(sp.tolist(), frac.tolist()):
                    x, y = self.to_px(row[0], row[1])
                    r = max(0.8, row[6] * z)
                    add.append([x, y, r, r, 0, row[7] * a, row[8] * a, row[9] * a, 1.0, 0, 0, 0])

        exploded = self.finale and sim.finished_at is not None
        if not exploded and ball_alpha > 0:
            col = _c(self.ball_colors[sim.bounces % len(self.ball_colors)])
            br = c.ball_radius * z
            # Ribbon trail (last ~0.17 s of physics positions).
            pts = list(self.trail)
            n = len(pts)
            for j in range(1, n):
                (ax, ay), (bx, by) = pts[j - 1], pts[j]
                f = j / n
                x0, y0 = self.to_px(ax, ay)
                x1, y1 = self.to_px(bx, by)
                L = math.hypot(x1 - x0, y1 - y0)
                if L < 0.01:
                    continue
                rad = br * (0.15 + 0.6 * f)
                over.append([(x0 + x1) / 2, (y0 + y1) / 2, L / 2 + rad, rad, math.atan2(y1 - y0, x1 - x0),
                             *col, 0.5 * f * f * ball_alpha, 2, L / 2, rad])
            # Squash on impact, stretch in flight.
            age = self.squash_age
            if age < 0.14:
                k = 0.32 * (1 - age / 0.14) ** 2
                ax_n, ax_t, ang = 1 - k, 1 + k * 0.6, self.squash_ang
            else:
                sp = math.hypot(sim.vx, sim.vy) / max(c.ball_speed, 1e-6)
                k = min(0.18, 0.12 * sp) if not sim.grinding else 0.0
                ax_n, ax_t, ang = 1 + k, 1 - k * 0.5, math.atan2(sim.vy, sim.vx)
            # Motion blur: one copy per physics sub-step of this frame.
            subs = self.subframes[-4:]
            alpha = 1.0 if len(subs) == 1 else 0.6
            for (sx, sy) in subs:
                x, y = self.to_px(sx, sy)
                over.append([x, y, br * ax_n, br * ax_t, ang, *col, alpha * ball_alpha, 0, 0, 0])
            x, y = self.to_px(sim.x, sim.y)
            add.append([x, y, br * 3.6, br * 3.6, 0, *(col * 0.85 * ball_alpha), 1.0, 3, 0, 0])
            over.append([x, y, br * 0.5 * ax_n, br * 0.5 * ax_t, ang, 1, 1, 1, ball_alpha, 0, 0, 0])
        return over, add


class GpuCompositor:
    def __init__(self, sims: list[Simulation], theme: dict, W: int, H: int, font_path: str | None,
                 title: str | None, names: list[str], colors: list, finale: bool, ss: int = 1,
                 safe_area: bool = False):
        pygame.init()
        self.ctx = moderngl.create_standalone_context(require=330)
        self.W, self.H, self.ss = W, H, ss
        self.FW, self.FH = W * ss, H * ss
        self.th, self.sims, self.n = theme, sims, len(sims)
        self.names, self.colors, self.finale = names, colors, finale
        self.title_text, self.font_path = title, font_path or FONT_DEFAULT
        self.safe_area = safe_area
        self.rects = layout(self.n, self.FW, self.FH)
        self.panels = [Panel(s, theme, r, ss, colors[i] if self.n > 1 else None, finale, seed=1000 + i)
                       for i, (s, r) in enumerate(zip(sims, self.rects))]
        self.winner: int | None = None
        self.win_t: float | None = None
        self.leader: int | None = None
        self.frame = 0
        self._setup_gl()
        self._tex_cache: dict = {}
        S = ss
        self.f_count = pygame.font.Font(self.font_path, round(min(W, H * 0.9) * 0.11 * S * (1.0 if self.n == 1 else 0.8)))
        self.f_title = pygame.font.Font(self.font_path, round(W * 0.075 * S))
        self.f_label = pygame.font.Font(self.font_path, round(W * (0.05 if self.n <= 2 else 0.042) * S))
        self.f_banner = pygame.font.Font(self.font_path, round(W * 0.14 * S))
        self.title_lines = wrap(title, self.f_title, self.FW * 0.82) if title else []

    # ------------------------------------------------------------------ GL
    def _setup_gl(self):
        ctx = self.ctx
        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.quad = quad
        self.p_scene = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=SCENE_FS)
        self.p_sprite = ctx.program(vertex_shader=SPRITE_VS, fragment_shader=SPRITE_FS)
        self.p_bright = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=BRIGHT_FS)
        self.p_down = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=DOWN_FS)
        self.p_up = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=UP_FS)
        self.p_post = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=POST_FS)
        self.p_text = ctx.program(vertex_shader=TEXT_VS, fragment_shader=TEXT_FS)
        self.p_box = ctx.program(vertex_shader=TEXT_VS, fragment_shader=BOX_FS)
        self.p_ds = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=DOWNSAMPLE_FS)
        self.vao = {name: ctx.vertex_array(p, [(quad, "2f", "in_pos")])
                    for name, p in [("scene", self.p_scene), ("bright", self.p_bright), ("down", self.p_down),
                                    ("up", self.p_up), ("post", self.p_post), ("ds", self.p_ds)]}
        self.vao_text = ctx.vertex_array(self.p_text, [(quad, "2f", "in_corner")])
        self.vao_box = ctx.vertex_array(self.p_box, [(quad, "2f", "in_corner")])
        self.inst = ctx.buffer(reserve=4 * 12 * 20000, dynamic=True)
        self.vao_sprite = ctx.vertex_array(self.p_sprite, [
            (quad, "2f", "in_corner"),
            (self.inst, "2f 2f 1f 4f 1f 2f/i", "i_center", "i_ext", "i_angle", "i_color", "i_kind", "i_param"),
        ])
        FW, FH = self.FW, self.FH
        self.t_scene = ctx.texture((FW, FH), 4, dtype="f2")
        self.t_scene.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.t_scene.repeat_x = self.t_scene.repeat_y = False
        self.fb_scene = ctx.framebuffer([self.t_scene])
        self.levels = []
        w, h = FW, FH
        for _ in range(6):
            w, h = max(1, w // 2), max(1, h // 2)
            d = ctx.texture((w, h), 4, dtype="f2")
            u = ctx.texture((w, h), 4, dtype="f2")
            for t in (d, u):
                t.filter = (moderngl.LINEAR, moderngl.LINEAR)
                t.repeat_x = t.repeat_y = False
            self.levels.append((d, ctx.framebuffer([d]), u, ctx.framebuffer([u]), (w, h)))
        self.t_final = ctx.texture((FW, FH), 4)
        self.t_final.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fb_final = ctx.framebuffer([self.t_final])
        if self.ss > 1:
            self.t_out = ctx.texture((self.W, self.H), 4)
            self.fb_out = ctx.framebuffer([self.t_out])
        kmax = max(p.kmax for p in self.panels)
        for p in self.panels:
            p.kmax = kmax
        self.kmax = kmax
        self.t_rings = ctx.texture((kmax, 1 + MAX_GAPS), 4, dtype="f4")
        self.t_rings.filter = (moderngl.NEAREST, moderngl.NEAREST)

    def _text_tex(self, key, make):
        if key not in self._tex_cache:
            if len(self._tex_cache) > 400:
                for k in list(self._tex_cache)[:200]:
                    self._tex_cache.pop(k)[0].release()
            surf = make()
            data = pygame.image.tobytes(surf, "RGBA")
            tex = self.ctx.texture(surf.get_size(), 4, data)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._tex_cache[key] = (tex, surf.get_width(), surf.get_height())
        return self._tex_cache[key]

    def _draw_tex(self, tex_info, x, y, scale=1.0, alpha=1.0, anchor="center"):
        tex, w, h = tex_info
        w, h = w * scale, h * scale
        if anchor == "center":
            x, y = x - w / 2, y - h / 2
        elif anchor == "midtop":
            x = x - w / 2
        tex.use(0)
        self.p_text["u_tex"] = 0
        self.p_text["u_rect"] = (x, y, w, h)
        self.p_text["u_screen"] = (self.FW, self.FH)
        self.p_text["u_alpha"] = alpha
        self.vao_text.render(moderngl.TRIANGLE_STRIP)

    def _box(self, x, y, w, h, rgba):
        self.p_box["u_rect"] = (x, y, w, h)
        self.p_box["u_screen"] = (self.FW, self.FH)
        self.p_box["u_color"] = rgba
        self.vao_box.render(moderngl.TRIANGLE_STRIP)

    # --------------------------------------------------------------- state
    def update(self, all_events: list[list], dt: float, t: float) -> None:
        for p, ev in zip(self.panels, all_events):
            p.update(ev, dt)
        if self.winner is None:
            done = [(s.finished_at, i) for i, s in enumerate(self.sims) if s.finished_at is not None]
            if done:
                self.winner = min(done)[1]
                self.win_t = t
        rem = sorted((s.remaining, i) for i, s in enumerate(self.sims))
        self.leader = rem[0][1] if len(rem) > 1 and rem[0][0] + 3 <= rem[1][0] else None

    # ---------------------------------------------------------------- draw
    def _scene(self, panel: Panel, reveal: float | None, glow_k: float, ball_alpha: float, fx: bool):
        ctx, th, sim, c = self.ctx, self.th, panel.sim, panel.cfg
        x, y, w, h = panel.x, panel.y, panel.w, panel.h
        ctx.viewport = (x, y, w, h)
        data, K = panel.ring_texture_data(reveal)
        self.t_rings.write(data.tobytes())
        self.t_rings.use(0)
        P = self.p_scene
        P["u_rings"] = 0
        P["u_panel"] = (x, y, w, h)
        P["u_px"] = panel.px
        P["u_zoom"] = 1.0 + panel.punch
        P["u_shake"] = panel.cam
        P["u_inner"] = c.inner_radius
        P["u_spacing"] = c.ring_spacing
        P["u_shift"] = sim.shift
        P["u_halfw"] = c.ring_spacing * th["line_fill"] * 0.5
        R_in = sim.ring_radius(0)
        P["u_rin"] = R_in
        rev = -1.0
        if reveal is not None:
            e = 1 - (1 - reveal) ** 3
            rev = R_in + (panel.max_r - R_in) * (1 - e) - 1e-4
        P["u_reveal"] = rev
        P["u_diag"] = math.hypot(w, h) / 2
        P["u_count"] = K
        P["u_gaps"] = panel.G
        P["u_has_rings"] = 1 if sim.first < c.rings else 0
        P["u_bg"] = tuple(_c(th["background"]))
        P["u_vig"] = tuple(_c(th["vignette"]))
        P["u_inner_col"] = tuple(_c(th["inner"]))
        rim = _c(th["rim"]) * (0.5 + 0.5 * panel.flash) * glow_k
        P["u_rim_col"] = tuple(rim)
        P["u_glow_col"] = tuple(_c(th["glow"]))
        P["u_glow"] = (th["glow_base"] + th["glow_flash"] * panel.flash) * glow_k
        P["u_rimw"] = max(1.0, panel.px * 0.003) / panel.px
        self.vao["scene"].render(moderngl.TRIANGLE_STRIP)

        over, add = panel.sprites(ball_alpha, show_fx=fx)
        self.p_sprite["u_screen"] = (self.FW, self.FH)
        ctx.viewport = (0, 0, self.FW, self.FH)
        ctx.scissor = (x, y, w, h)                 # sprites stay inside their panel
        ctx.enable(moderngl.BLEND)
        for rows, func in ((over, (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)),
                           (add, (moderngl.ONE, moderngl.ONE))):
            if not rows:
                continue
            arr = np.asarray(rows, np.float32)[:20000]
            self.inst.write(arr.tobytes())
            ctx.blend_func = func
            self.vao_sprite.render(moderngl.TRIANGLE_STRIP, instances=len(arr))
        ctx.disable(moderngl.BLEND)
        ctx.scissor = None

    def _bloom(self):
        ctx = self.ctx
        th = self.th
        src = self.t_scene
        sw, sh = self.FW, self.FH
        for li, (d, fbd, u, fbu, (w, h)) in enumerate(self.levels):
            fbd.use()
            ctx.viewport = (0, 0, w, h)
            src.use(0)
            if li == 0:
                self.p_bright["t"] = 0
                self.p_bright["texel"] = (1 / sw, 1 / sh)
                self.p_bright["th"] = th["bloom_threshold"]
                self.vao["bright"].render(moderngl.TRIANGLE_STRIP)
            else:
                self.p_down["t"] = 0
                self.p_down["texel"] = (1 / sw, 1 / sh)
                self.vao["down"].render(moderngl.TRIANGLE_STRIP)
            src, sw, sh = d, w, h
        # Upsample: up[i] = tent(up[i+1]) + down[i]; smallest level starts as its own down.
        last = self.levels[-1][0]
        for li in range(len(self.levels) - 2, -1, -1):
            d, fbd, u, fbu, (w, h) = self.levels[li]
            lw, lh = self.levels[li + 1][4]
            fbu.use()
            ctx.viewport = (0, 0, w, h)
            last.use(0)
            d.use(1)
            self.p_up["t"] = 0
            self.p_up["base"] = 1
            self.p_up["texel"] = (0.5 / lw, 0.5 / lh)
            self.vao["up"].render(moderngl.TRIANGLE_STRIP)
            last = u
        return last

    def _post(self, bloom_tex, panels: list[Panel], outro: bool):
        ctx, th = self.ctx, self.th
        self.fb_final.use()
        ctx.viewport = (0, 0, self.FW, self.FH)
        self.t_scene.use(0)
        bloom_tex.use(1)
        P = self.p_post
        P["u_scene"] = 0
        P["u_bloom"] = 1
        P["u_res"] = (self.FW, self.FH)
        P["u_bloom_k"] = th["bloom"]
        P["u_grain"] = th["grain"]
        P["u_frame"] = float(self.frame % 1000)
        P["u_vig"] = th["vignette_amount"]
        rects = [(p.x, p.y, p.w, p.h) for p in panels] + [(0, 0, 0, 0)] * (4 - self.n)
        fx = []
        for i, p in enumerate(panels):
            dim = 0.55 if (not outro and self.n > 1 and self.winner is not None and i != self.winner) else 0.0
            fx.append((p.white, dim, th["aberration"] * p.ca, 0.0))
        fx += [(0, 0, 0, 0)] * (4 - self.n)
        P["u_panels"].write(np.array(rects, "f4").tobytes())
        P["u_fx"].write(np.array(fx, "f4").tobytes())
        P["u_npan"] = self.n
        self.vao["post"].render(moderngl.TRIANGLE_STRIP)

    def _counter(self, panel: Panel, value: int):
        S = self.ss
        def digit(d):
            return self._text_tex(("d", d), lambda: self.f_count.render(d, True, (255, 255, 255)))
        if not hasattr(self, "_cell_w"):
            self._cell_w = max(digit(d)[1] for d in "0123456789")
        cw = self._cell_w
        s = str(value)
        scale = 1.0 + 0.12 * panel.pulse
        total = cw * len(s) * scale
        cx = panel.x + panel.w / 2
        cy = panel.y + panel.h / 2
        x0 = cx - total / 2
        off = max(1, round(2 * S))
        for j, ch in enumerate(s):
            dx = x0 + (j + 0.5) * cw * scale
            sh = self._text_tex(("ds", ch), lambda ch=ch: self.f_count.render(ch, True, (0, 0, 0)))
            self._draw_tex(sh, dx + off, cy + off, scale, 0.55)
            self._draw_tex(digit(ch), dx, cy, scale)

    def _overlays(self, t: float, outro: float | None, panels: list[Panel], counts: list[int]):
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        ctx.viewport = (0, 0, self.FW, self.FH)
        S = self.ss
        if self.n > 1:
            lw = max(3, (self.W // 270)) * S
            for (x, y, w, h) in self.rects[1:]:
                if x == 0:
                    self._box(0, y - lw / 2, self.FW, lw, (0, 0, 0, 1))
            if self.n == 4:
                self._box(self.FW / 2 - lw / 2, 0, lw, self.FH, (0, 0, 0, 1))
        for p, cnt in zip(panels, counts):
            self._counter(p, cnt)
        if self.n > 1:
            for i, p in enumerate(panels):
                leading = outro is None and i == self.leader and self.winner is None
                lab = self._text_tex(("lab", i, leading), lambda i=i, leading=leading: outlined(
                    self.f_label, self.names[i] + ("  LEADING" if leading else ""), self.colors[i], w=max(2, 3 * S)))
                ly = min(p.y + p.h / 2 + p.h * 0.30, self.FH * (1 - SAFE_BOTTOM) - lab[2])
                self._draw_tex(lab, p.x + p.w * 0.05, ly, anchor="topleft")
        if self.title_lines:
            y = self.FH * (0.15 if self.n == 1 else 0.085)
            for ln in self.title_lines:
                tex = self._text_tex(("title", ln), lambda ln=ln: outlined(self.f_title, ln, (255, 255, 255),
                                                                         w=max(3, 4 * S)))
                self._draw_tex(tex, self.FW / 2, y, anchor="midtop")
                y += tex[2] * 0.92
        if self.finale and self.winner is not None and self.win_t is not None and outro is None:
            age = t - self.win_t
            text = "ESCAPED!" if self.n == 1 else f"{self.names[self.winner]} WINS!"
            color = (255, 255, 255) if self.n == 1 else self.colors[self.winner]
            tex = self._text_tex(("banner", text), lambda: outlined(self.f_banner, text, color, w=max(4, 6 * S)))
            k = min(1.0, age / 0.25)
            scale = 0.4 + 0.6 * (1 - (1 - k) ** 3) + 0.06 * math.sin(min(age, 1.2) * 9) * max(0.0, 1 - age)
            scale = min(scale, self.FW * (1 - 2 * SAFE_RIGHT) / tex[1])
            cy = self.FH * (0.66 if self.n == 1 else 0.5)
            self._draw_tex(tex, self.FW / 2, cy, scale, min(1.0, age / 0.08))
        if self.safe_area:
            self._box(0, 0, self.FW, self.FH * SAFE_TOP, (1, 0, 0, 0.25))
            self._box(0, self.FH * (1 - SAFE_BOTTOM), self.FW, self.FH * SAFE_BOTTOM, (1, 0, 0, 0.25))
            self._box(self.FW * (1 - SAFE_RIGHT), self.FH * 0.4, self.FW * SAFE_RIGHT, self.FH * 0.6 - self.FH * SAFE_BOTTOM,
                      (1, 0, 0, 0.25))
        ctx.disable(moderngl.BLEND)

    def _render(self, t, panels, outro=None):
        self.fb_scene.use()
        self.fb_scene.clear(0, 0, 0, 1)
        for p in panels:
            if outro is None:
                self._scene(p, None, 1.0, 1.0, True)
            else:
                e = 1 - (1 - outro) ** 3
                self._scene(p, outro, e, outro, False)
        bloom = self._bloom()
        self._post(bloom, panels, outro is not None)
        counts = ([p.sim.remaining for p in panels] if outro is None
                  else [int(round(p.cfg.rings * min(1.0, outro / 0.8))) for p in panels])
        self._overlays(t, outro, panels, counts)
        if self.ss > 1:
            self.fb_out.use()
            self.ctx.viewport = (0, 0, self.W, self.H)
            self.t_final.use(0)
            self.p_ds["t"] = 0
            self.p_ds["texel"] = (1 / self.FW, 1 / self.FH)
            self.p_ds["s"] = self.ss
            self.vao["ds"].render(moderngl.TRIANGLE_STRIP)
        self.frame += 1

    def draw(self, t: float) -> None:
        self._render(t, self.panels)

    def draw_outro(self, p: float, fresh_sims: list[Simulation]) -> None:
        if not hasattr(self, "_fresh"):
            self._fresh = [Panel(s, self.th, r, self.ss, self.colors[i] if self.n > 1 else None, self.finale,
                                 seed=1000 + i) for i, (s, r) in enumerate(zip(fresh_sims, self.rects))]
            for fp in self._fresh:
                fp.kmax = self.kmax
        self._render(0.0, self._fresh, outro=p)

    def frame_bytes(self) -> bytes:
        fb = self.fb_out if self.ss > 1 else self.fb_final
        return fb.read(components=3, alignment=1)
