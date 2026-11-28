"""Composes one or more simulation panels into the final video frame.

1 ball  -> full screen.
2 balls -> stacked top / bottom.
3 balls -> three stacked rows.
4 balls -> 2 x 2 grid.

Adds the hook title, race labels (name + who's leading), the
"ESCAPED!" / "RED WINS!" banner, screen shake and the loop outro.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from .render import Renderer, load_font
from .sim import Simulation

RACERS = [
    ("RED", (255, 70, 80)),
    ("BLUE", (70, 150, 255)),
    ("GREEN", (70, 235, 120)),
    ("YELLOW", (255, 215, 50)),
]


def layout(n: int, W: int, H: int) -> list[tuple[int, int, int, int]]:
    if n == 1:
        return [(0, 0, W, H)]
    if n == 2:
        return [(0, 0, W, H // 2), (0, H // 2, W, H - H // 2)]
    if n == 3:
        h = H // 3
        return [(0, 0, W, h), (0, h, W, h), (0, 2 * h, W, H - 2 * h)]
    w, h = W // 2, H // 2
    return [(0, 0, w, h), (w, 0, W - w, h), (0, h, w, H - h), (w, h, W - w, H - h)]


def wrap(text: str, font: pygame.font.Font, max_w: float) -> list[str]:
    lines: list[str] = []
    for para in text.replace("\\n", "\n").split("\n"):
        cur = ""
        for word in para.split():
            test = (cur + " " + word).strip()
            if font.size(test)[0] <= max_w or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def outlined(font: pygame.font.Font, text: str, color, outline=(0, 0, 0), w: int = 3) -> pygame.Surface:
    t = font.render(text, True, color)
    o = font.render(text, True, outline)
    surf = pygame.Surface((t.get_width() + 2 * w, t.get_height() + 2 * w), pygame.SRCALPHA)
    for dx in (-w, 0, w):
        for dy in (-w, 0, w):
            if dx or dy:
                surf.blit(o, (w + dx, w + dy))
    surf.blit(t, (w, w))
    return surf


class Compositor:
    def __init__(self, sims: list[Simulation], theme: dict, W: int, H: int, font_path: str | None,
                 title: str | None, names: list[str], colors: list[tuple], finale: bool):
        pygame.init()
        self.sims, self.th, self.W, self.H = sims, theme, W, H
        self.n = len(sims)
        self.rects = layout(self.n, W, H)
        self.names, self.colors = names, colors
        self.finale = finale
        self.renderers = [
            Renderer(sim, theme, w, h, font_path, racer_color=colors[i] if self.n > 1 else None, finale=finale)
            for i, (sim, (x, y, w, h)) in enumerate(zip(sims, self.rects))]
        self.surf = pygame.Surface((W, H))
        self.rng = np.random.default_rng(7)
        self.title_font = load_font(font_path, round(W * 0.062))
        self.title = [outlined(self.title_font, ln, (255, 255, 255), w=max(2, W // 270))
                      for ln in wrap(title, self.title_font, W * 0.9)] if title else []
        self.label_font = load_font(font_path, round(W * (0.045 if self.n <= 3 else 0.04)))
        self.banner_font = load_font(font_path, round(W * 0.11))
        self.winner: int | None = None
        self.win_t: float | None = None
        self.leader: int | None = None
        self._labels: dict = {}

    # ---------------------------------------------------------------- state
    def update(self, all_events: list[list], dt: float, t: float) -> None:
        for r, ev in zip(self.renderers, all_events):
            r.update(ev, dt)
        if self.winner is None:
            done = [(s.finished_at, i) for i, s in enumerate(self.sims) if s.finished_at is not None]
            if done:
                self.winner = min(done)[1]
                self.win_t = t
        # Leader with a little hysteresis so the label doesn't flicker.
        rem = sorted((s.remaining, i) for i, s in enumerate(self.sims))
        # Only call a leader when someone is clearly ahead (3+ rings).
        self.leader = rem[0][1] if len(rem) > 1 and rem[0][0] + 3 <= rem[1][0] else None

    def _label(self, i: int, leading: bool) -> pygame.Surface:
        key = (i, leading)
        if key not in self._labels:
            text = self.names[i] + ("  LEADING" if leading else "")
            self._labels[key] = outlined(self.label_font, text, self.colors[i], w=max(2, self.W // 360))
        return self._labels[key]

    # ----------------------------------------------------------------- draw
    def draw(self, t: float, outro: float | None = None, fresh: list[Renderer] | None = None) -> pygame.Surface:
        s = self.surf
        s.fill((0, 0, 0))
        for i, (r, (x, y, w, h)) in enumerate(zip(self.renderers, self.rects)):
            if outro is not None and fresh is not None:
                f = fresh[i]
                cnt = int(round(f.cfg.rings * min(1.0, outro / 0.8)))   # full count before the seam
                panel = f.draw(reveal=outro, count_override=cnt, ball_alpha=outro)
                s.blit(panel, (x, y))
                continue
            dim = 0.55 if (self.n > 1 and self.winner is not None and i != self.winner) else 0.0
            panel = r.draw(dim=dim)
            dx = dy = 0
            if r.shake > 0.5:
                dx, dy = (self.rng.normal(0, r.shake, 2)).tolist()
            s.blit(panel, (x + round(dx), y + round(dy)))

        if self.n > 1:
            for (x, y, w, h) in self.rects[1:]:
                if x == 0:
                    pygame.draw.line(s, (0, 0, 0), (0, y), (self.W, y), max(3, self.W // 270))
            if self.n == 4:
                pygame.draw.line(s, (0, 0, 0), (self.W // 2, 0), (self.W // 2, self.H), max(3, self.W // 270))
            for i, (x, y, w, h) in enumerate(self.rects):
                lab = self._label(i, outro is None and i == self.leader and self.winner is None)
                s.blit(lab, (x + w * 0.04, y + h - lab.get_height() - h * 0.03))

        # Title.
        if self.title:      # also during the outro so the loop's last frame matches the first
            y = self.H * (0.15 if self.n == 1 else 0.07)
            for ln in self.title:
                s.blit(ln, ln.get_rect(midtop=(self.W / 2, y)))
                y += ln.get_height() * 0.95

        # Winner / escape banner.
        if self.finale and self.winner is not None and self.win_t is not None and outro is None:
            age = t - self.win_t
            text = "ESCAPED!" if self.n == 1 else f"{self.names[self.winner]} WINS!"
            color = (255, 255, 255) if self.n == 1 else self.colors[self.winner]
            k = min(1.0, age / 0.25)
            scale = 0.4 + 0.6 * (1 - (1 - k) ** 3) + 0.06 * math.sin(min(age, 1.2) * 9) * max(0.0, 1 - age)
            b = outlined(self.banner_font, text, color, w=max(3, self.W // 200))
            b = pygame.transform.smoothscale(b, (max(1, int(b.get_width() * scale)), max(1, int(b.get_height() * scale))))
            cy = self.H * (0.68 if self.n == 1 else 0.5)
            s.blit(b, b.get_rect(center=(self.W / 2, cy)))
        return s

    def draw_outro(self, p: float, fresh_sims: list[Simulation]) -> None:
        if not hasattr(self, "_fresh"):
            self._fresh = [Renderer(fs, self.th, r.W, r.H, None,
                                    racer_color=self.colors[i] if self.n > 1 else None, finale=self.finale)
                           for i, (fs, r) in enumerate(zip(fresh_sims, self.renderers))]
        self.draw(0.0, outro=p, fresh=self._fresh)

    def frame_bytes(self) -> bytes:
        return pygame.image.tobytes(self.surf, "RGB")
