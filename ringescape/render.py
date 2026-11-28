"""Draws one simulation (one "panel") with pygame-ce, offscreen.

video.py composes one or more panels into the final frame and adds the
title, race labels, banners and the loop outro.
"""

from __future__ import annotations

import math
import os
from collections import deque

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from .sim import TAU, Event, Simulation


def _lerp(a, b, t):
    return a + (b - a) * t


def load_font(font_path: str | None, size: int) -> pygame.font.Font:
    if font_path:
        return pygame.font.Font(font_path, size)
    f = pygame.font.Font(None, round(size * 1.35))
    f.set_bold(True)
    return f


class Renderer:
    def __init__(self, sim: Simulation, theme: dict, width: int, height: int,
                 font_path: str | None = None, racer_color=None, finale: bool = True):
        pygame.init()
        self.sim = sim
        self.cfg = sim.cfg
        self.th = theme
        self.W, self.H = width, height
        self.cx, self.cy = width / 2.0, height / 2.0
        # Sim units -> pixels. Short, wide panels (races) scale down to fit.
        self.px = float(min(width, height * 0.9))
        self.surf = pygame.Surface((width, height))
        self.rng = np.random.default_rng(sim.cfg.seed * 31 + (sim.cfg.ball_seed or 0))
        self.finale = finale

        self.ball_colors = [list(racer_color)] if racer_color else theme["ball_colors"]
        self.bg = self._make_background()
        self.r0 = self.cfg.inner_radius * self.px
        self.glow_levels = [self._make_glow(k / 15.0) for k in range(16)]
        self.ball_glows = [self._make_ball_glow(c) for c in self.ball_colors]
        self.ring_colors = self._make_ring_colors()
        self.max_visible_r = math.hypot(width, height) / 2.0 + 4
        spacing_px = self.cfg.ring_spacing * self.px
        self.line_w = max(1, round(spacing_px * theme["line_fill"]))

        # Particles: position, velocity, life, max life, colour.
        self.p_pos = np.zeros((0, 2))
        self.p_vel = np.zeros((0, 2))
        self.p_life = np.zeros(0)
        self.p_max = np.zeros(0)
        self.p_col = np.zeros((0, 3))

        self.trail: deque[tuple[float, float]] = deque(maxlen=10)
        self.flash = 0.0          # glow boost while breaking rings
        self.white = 0.0          # full-panel white flash (drop / finale)
        self.shake = 0.0          # screen-shake amplitude in pixels (read by the compositor)
        self.waves: list[list[float]] = []   # shockwaves: [age, duration, r_start, r_end, thickness]

        self.font = load_font(font_path, max(12, round(self.px * 0.085)))
        self._text_cache: dict[int, tuple[pygame.Surface, pygame.Surface]] = {}

    # ------------------------------------------------------------ pre-baking
    def _make_background(self) -> pygame.Surface:
        w, h = self.W, self.H
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.hypot(x - w / 2, y - h / 2) / (math.hypot(w, h) / 2)
        t = np.clip(d, 0, 1)[..., None] ** 1.5
        a = np.array(self.th["background"], np.float32)
        b = np.array(self.th["vignette"], np.float32)
        img = (a * (1 - t) + b * t).astype(np.uint8)
        return pygame.surfarray.make_surface(img.transpose(1, 0, 2))

    def _make_glow(self, strength: float) -> pygame.Surface:
        R = self.r0
        size = int(R * 4.2)
        c = size / 2
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        r = np.hypot(x - c, y - c)
        fall = R * 0.55
        v = np.exp(-np.maximum(r - R, 0) / fall) ** 1.6
        v *= np.clip((r - R * 0.85) / (R * 0.15), 0, 1)
        v *= np.clip((size / 2 - r) / (R * 0.4), 0, 1)
        col = np.array(self.th["glow"], np.float32)
        img = np.clip(v[..., None] * col * strength, 0, 255).astype(np.uint8)
        return pygame.surfarray.make_surface(img.transpose(1, 0, 2))

    def _make_ball_glow(self, color) -> pygame.Surface:
        br = self.cfg.ball_radius * self.px
        size = max(4, int(br * 7))
        c = size / 2
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        r = np.hypot(x - c, y - c) / (size / 2)
        v = np.clip(1 - r, 0, 1) ** 2.2 * 0.9
        img = np.clip(v[..., None] * np.array(color, np.float32), 0, 255).astype(np.uint8)
        return pygame.surfarray.make_surface(img.transpose(1, 0, 2))

    def _make_ring_colors(self) -> np.ndarray:
        pal = np.array(self.th["palette"], np.float32)
        n = self.cfg.rings
        band = max(1, self.th["band_rings"])
        pos = (np.arange(n) / band) % len(pal)
        i0 = np.floor(pos).astype(int)
        i1 = (i0 + 1) % len(pal)
        f = (pos - i0)[:, None]
        f = f * f * (3 - 2 * f)
        return pal[i0] * (1 - f) + pal[i1] * f

    # ---------------------------------------------------------------- update
    def _add_particles(self, pos, vel, life, col) -> None:
        self.p_pos = np.vstack([self.p_pos, pos])
        self.p_vel = np.vstack([self.p_vel, vel])
        self.p_life = np.concatenate([self.p_life, life])
        self.p_max = np.concatenate([self.p_max, life])
        self.p_col = np.vstack([self.p_col, np.broadcast_to(np.array(col, float), (len(life), 3))])
        if len(self.p_life) > 5000:
            keep = slice(-5000, None)
            self.p_pos, self.p_vel = self.p_pos[keep], self.p_vel[keep]
            self.p_life, self.p_max, self.p_col = self.p_life[keep], self.p_max[keep], self.p_col[keep]

    def _spawn_sparks(self, pops: list[Event]) -> None:
        R = self.sim.ring_radius(0)
        n_per = 5
        angles = np.repeat([e.angle for e in pops], n_per) + self.rng.normal(0, 0.12, len(pops) * n_per)
        rad = R + self.rng.normal(0, 0.004, len(angles))
        pos = np.column_stack([np.cos(angles) * rad, np.sin(angles) * rad])
        tang = np.column_stack([-np.sin(angles), np.cos(angles)]) * self.rng.normal(0, 0.06, (len(angles), 1))
        inward = -pos / np.maximum(rad, 1e-6)[:, None] * self.rng.uniform(0.0, 0.05, (len(angles), 1))
        self._add_particles(pos, tang + inward, self.rng.uniform(0.35, 1.1, len(angles)), self.th["spark"])

    def _explode(self) -> None:
        n = 420
        a = self.rng.uniform(0, TAU, n)
        sp = self.rng.uniform(0.15, 0.9, n)
        pos = np.column_stack([np.full(n, self.sim.x), np.full(n, self.sim.y)])
        vel = np.column_stack([np.cos(a) * sp, np.sin(a) * sp])
        half = n // 2
        col = self.ball_colors[self.sim.bounces % len(self.ball_colors)]
        self._add_particles(pos[:half], vel[:half], self.rng.uniform(0.6, 1.6, half), col)
        self._add_particles(pos[half:], vel[half:], self.rng.uniform(0.6, 1.6, n - half), self.th["spark"])

    def update(self, events: list[Event], dt: float) -> None:
        pops = [e for e in events if e.kind == "pop"]
        self.flash = min(1.0, self.flash * math.exp(-dt * 6.0) + len(pops) * 0.12)
        self.white *= math.exp(-dt * 5.0)
        self.shake *= math.exp(-dt * 7.0)
        if pops:
            self._spawn_sparks(pops)
        R_in = self.sim.ring_radius(0) * self.px
        for e in events:
            if e.kind == "drop" and self.finale:
                self.white = max(self.white, 0.55)
                self.shake = max(self.shake, self.px * 0.008)
                self.waves.append([0.0, 0.6, R_in, R_in * 3.2, self.px * 0.012])
            elif e.kind == "finish" and self.finale:
                self.white = 0.7
                self.shake = self.px * 0.018
                self.waves.append([0.0, 0.9, R_in, self.max_visible_r * 1.1, self.px * 0.02])
                self._explode()
        for w in self.waves:
            w[0] += dt
        self.waves = [w for w in self.waves if w[0] < w[1]]
        if len(self.p_life):
            self.p_pos += self.p_vel * dt
            self.p_vel *= math.exp(-dt * 2.5)
            self.p_life -= dt
            keep = self.p_life > 0
            self.p_pos, self.p_vel = self.p_pos[keep], self.p_vel[keep]
            self.p_life, self.p_max, self.p_col = self.p_life[keep], self.p_max[keep], self.p_col[keep]
        self.trail.append((self.sim.x, self.sim.y))

    # ------------------------------------------------------------------ draw
    @staticmethod
    def _solid_arcs(gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not gaps:
            return [(0.0, TAU)]
        base = gaps[0][0] - gaps[0][1]
        iv = sorted((((c - h - base) % TAU), ((c - h - base) % TAU) + 2 * h) for c, h in gaps)
        merged = [list(iv[0])]
        for a, b in iv[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        arcs = []
        for j, (a, b) in enumerate(merged):
            nxt = merged[j + 1][0] if j + 1 < len(merged) else merged[0][0] + TAU
            if nxt > b:
                arcs.append((base + b, base + nxt))
        return arcs

    def _draw_rings(self, reveal_r: float = 0.0) -> None:
        sim, th, s = self.sim, self.th, self.surf
        cx, cy, px = self.cx, self.cy, self.px
        center_col = np.array(th["center_color"], np.float32)
        fade = max(th["center_fade"] * px, 1.0)
        k = 0
        while True:
            i = sim.first + k
            if i >= self.cfg.rings:
                break
            R = sim.ring_radius(k) * px
            if R > self.max_visible_r:
                break
            k += 1
            if R < reveal_r:
                continue
            t = min(1.0, max(0.0, (R - self.r0) / fade))
            col = center_col * (1 - t) + self.ring_colors[i] * t
            dim = 1.0 - th["outer_dim"] * min(1.0, R / self.max_visible_r)
            col = tuple(int(c * dim) for c in col)
            for start, end in self._solid_arcs(sim.gaps(i)):
                n = max(8, int((end - start) * R / 4))
                ang = np.linspace(start, end, n)
                pts = np.column_stack([cx + R * np.cos(ang), cy + R * np.sin(ang)]).tolist()
                if self.line_w == 1:
                    pygame.draw.aalines(s, col, False, pts)
                else:
                    pygame.draw.lines(s, col, False, pts, self.line_w)

    def _blit_center(self, sprite: pygame.Surface, x: float, y: float) -> None:
        r = sprite.get_rect(center=(round(x), round(y)))
        self.surf.blit(sprite, r, special_flags=pygame.BLEND_ADD)

    def draw(self, reveal: float | None = None, count_override: int | None = None,
             ball_alpha: float = 1.0, dim: float = 0.0) -> pygame.Surface:
        """reveal (0..1): loop outro, rings sweep back in from the outside.
        dim (0..1): darken the panel (race losers)."""
        sim, th, s = self.sim, self.th, self.surf
        cx, cy, px = self.cx, self.cy, self.px
        s.blit(self.bg, (0, 0))

        rings_left = sim.first < self.cfg.rings
        R_in = sim.ring_radius(0) * px
        if rings_left:
            reveal_r = 0.0
            glow_k = 1.0
            if reveal is not None:
                e = 1 - (1 - reveal) ** 3
                reveal_r = R_in + (self.max_visible_r - R_in) * (1 - e) - 1
                glow_k = e
            self._draw_rings(reveal_r)
            strength = (th["glow_base"] + th["glow_flash"] * self.flash) * glow_k
            level = self.glow_levels[min(15, max(0, int(strength * 15)))]
            scale = R_in / self.r0
            if abs(scale - 1) > 0.01:
                level = pygame.transform.smoothscale(
                    level, (int(level.get_width() * scale), int(level.get_height() * scale)))
            self._blit_center(level, cx, cy)
            pygame.draw.circle(s, th["inner"], (cx, cy), R_in - 1)
            rim = tuple(int(_lerp(c * 0.5, c, self.flash) * (glow_k if reveal is not None else 1)) for c in th["rim"])
            pygame.draw.circle(s, rim, (cx, cy), R_in, max(1, round(px * 0.003)))

        # Shockwaves.
        for age, dur, r0, r1, thick in self.waves:
            f = age / dur
            r = r0 + (r1 - r0) * (1 - (1 - f) ** 2)
            c = tuple(int(v * (1 - f)) for v in th["rim"])
            w = max(1, int(thick * (1 - f)))
            pygame.draw.circle(s, c, (cx, cy), r, w)

        # Particles.
        if len(self.p_life):
            inner = np.array(th["inner"], np.float32)
            frac = np.clip(self.p_life / self.p_max, 0, 1)[:, None]
            sz = max(1, round(px * 0.0022))
            xs = cx + self.p_pos[:, 0] * px
            ys = cy + self.p_pos[:, 1] * px
            cols = np.clip(inner + (self.p_col - inner) * frac, 0, 255).astype(int)
            for x, y, c in zip(xs.tolist(), ys.tolist(), cols.tolist()):
                s.fill(c, (x, y, sz, sz))

        # Ball + trail (hidden once it has flown off after a finale explosion).
        exploded = self.finale and sim.finished_at is not None
        if not exploded and ball_alpha > 0:
            col = self.ball_colors[sim.bounces % len(self.ball_colors)]
            ci = sim.bounces % len(self.ball_colors)
            br = self.cfg.ball_radius * px
            bg_in = th["inner"]
            col_a = tuple(int(_lerp(b, a, ball_alpha)) for a, b in zip(col, bg_in))
            pts = list(self.trail)
            n = len(pts)
            for j in range(1, n):
                (ax, ay), (bx_, by_) = pts[j - 1], pts[j]
                for sub in range(3):
                    u = sub / 3
                    f = (j - 1 + u) / n
                    c = tuple(int(_lerp(b, a, f * 0.6)) for a, b in zip(col_a, bg_in))
                    x, y = _lerp(ax, bx_, u), _lerp(ay, by_, u)
                    pygame.draw.circle(s, c, (cx + x * px, cy + y * px), max(1.0, br * (0.25 + 0.7 * f)))
            bx, by = cx + sim.x * px, cy + sim.y * px
            if ball_alpha >= 0.999:
                self._blit_center(self.ball_glows[ci], bx, by)
            pygame.draw.circle(s, col_a, (bx, by), br)
            white = tuple(int(_lerp(b, 255, ball_alpha)) for b in bg_in)
            pygame.draw.circle(s, white, (bx, by), br * 0.5)

        # Counter.
        count = sim.remaining if count_override is None else count_override
        if count not in self._text_cache:
            if len(self._text_cache) > 64:
                self._text_cache.clear()
            txt = self.font.render(str(count), True, th["text"])
            shadow = self.font.render(str(count), True, (0, 0, 0))
            shadow.set_alpha(140)
            self._text_cache[count] = (txt, shadow)
        txt, shadow = self._text_cache[count]
        off = max(1, round(px * 0.003))
        s.blit(shadow, shadow.get_rect(center=(cx + off, cy + off)))
        s.blit(txt, txt.get_rect(center=(cx, cy)))

        if self.white > 0.01:
            v = int(255 * min(1.0, self.white))
            s.fill((v, v, v), special_flags=pygame.BLEND_RGB_ADD)
        if dim > 0:
            v = int(255 * (1 - dim))
            s.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        return s
