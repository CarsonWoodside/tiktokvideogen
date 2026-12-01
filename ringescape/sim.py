"""Physics simulation: a ball bouncing inside a stack of rotating, gapped rings.

All distances are in units of the panel *width* (so 0.5 == half the width),
which keeps the simulation identical at any output resolution. Physics runs at
a fixed rate (PHYSICS_HZ) regardless of the output fps, so a given seed always
plays out the same way -- a low-res preview matches the final render.

The "director" (see _decide) steers the ball's bounces so every run obeys the
hard rules (max idle, first break, deadline) and, when a song is given, so the
breakthroughs start on the beat and the biggest one lands on the drop.
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass

import numpy as np

TAU = math.tau
PHYSICS_HZ = 240
BEAT_TOL = 0.03          # a landing this close to a beat counts as "on the beat"


@dataclass
class SimConfig:
    rings: int = 1500
    inner_radius: float = 0.17       # radius of the innermost ring
    ring_spacing: float = 0.0045     # distance between neighbouring rings
    ball_radius: float = 0.011
    ball_speed: float = 0.9          # widths per second
    gravity: float = 0.0             # widths per second^2 (downwards); 0 = constant speed
    gap_width_deg: float = 35.0      # average size of the hole in each ring
    gap_width_jitter_deg: float = 15.0
    gap_edge_jitter_deg: float = 3.0
    segment_min: int = 10            # gaps come in spiral "strands" of this many rings...
    segment_max: int = 260           # ...up to this many (a strand = one burst of breaking)
    twist_min_deg: float = 0.3
    twist_max_deg: float = 2.0
    gaps_per_ring: int = 2           # independent strand layouts stacked on top of each other
    track_speed: float = 3.0         # rad/s the ball can slide along the wall to follow a strand
    spin_speed: float = 0.35         # rotation of all rings, rad/s
    swirl_amount: float = 0.0
    swirl_speed: float = 0.25
    swirl_twist: float = 0.01
    pop_rate: float = 90.0           # rings destroyed per second while breaking through
    collapse_rate: float = 25.0      # how fast the rings slide inward after a pop (1/s)
    bounce_jitter_deg: float = 6.0
    end_hold: float = 2.5            # seconds to keep going after the last ring breaks
    max_seconds: float = 180.0       # hard stop
    seed: int = 1                    # ring layout
    ball_seed: int | None = None     # ball launch / bounce randomness (None = derived from seed)

    # Director: hard rules.
    director: bool = True
    max_idle: float = 3.0            # never go longer than this without breaking a ring
    first_break_by: float = 1.0      # the first ring must break within this many seconds
    deadline: float | None = None    # the last ring must break by this time

    # Beat sync (only active when beats are given).
    beats: tuple = ()                # beat times in video seconds
    beat_max_wait: float = 0.6       # beats further apart than this get half-beats added
    drop_time: float | None = None   # video time of the drop
    drop_hold: float = 1.8           # quiet build-up before the drop (no new breakthroughs)
    drop_boost: float = 1.7          # pop-rate multiplier during the drop burst
    drop_power: float = 1.2          # seconds after the drop the ball smashes through anything
    drop_length: float | None = None # keep breaking through for exactly this long after the drop, then trap

    # Tension.
    near_miss: bool = False          # aim some bounces to clip the very edge of a gap
    near_miss_chance: float = 0.45
    stall_at: int = 0                # >0: the ball gets stuck at this many rings left for a moment
    hot_start: bool = False          # frame 1 already mid-breakthrough


@dataclass
class Event:
    t: float
    kind: str        # "pop", "bounce", "drop", "finish"
    angle: float     # angle of the ball (rad) when it happened
    remaining: int   # rings remaining after the event


class Simulation:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        lay = random.Random(cfg.seed)
        bseed = cfg.ball_seed if cfg.ball_seed is not None else cfg.seed
        self.rng = random.Random(bseed * 1_000_003 + 17)

        # Ring layout: strands of gaps that curl a little ring to ring, so the
        # ball can chew along them. Between strands the gap jumps elsewhere.
        g = max(1, cfg.gaps_per_ring)
        n = cfg.rings
        cut = n - cfg.stall_at if 0 < cfg.stall_at < n else None
        self.phase: list[list[float]] = [[] for _ in range(n)]
        self.half_gap: list[list[float]] = [[] for _ in range(n)]
        for _layer in range(g):
            i = 0
            while i < n:
                length = lay.randint(cfg.segment_min, max(cfg.segment_min, cfg.segment_max))
                if cut is not None:
                    # Force a strand boundary at the stall point, and make the
                    # last few rings one strand so the finale is a single burst.
                    length = min(length, cut - i) if i < cut else n - i
                ang = lay.uniform(0.0, TAU)
                twist = math.radians(lay.uniform(cfg.twist_min_deg, cfg.twist_max_deg)) * lay.choice((-1, 1))
                width = cfg.gap_width_deg + lay.uniform(-1.0, 1.0) * cfg.gap_width_jitter_deg
                for _ in range(length):
                    if i >= n:
                        break
                    jitter = math.radians(lay.uniform(-1.0, 1.0) * cfg.gap_edge_jitter_deg)
                    self.phase[i].append(ang + jitter)
                    w = width + lay.uniform(-1.0, 1.0) * cfg.gap_edge_jitter_deg
                    self.half_gap[i].append(math.radians(max(w, 4.0)) / 2.0)
                    ang += twist
                    i += 1
        if cut is not None and cut > 0:
            # The stall: rotate each layer's final strand so it starts well away
            # from where every strand before it ends (and from each other), so
            # the ball can't sail straight through -- it has to bounce and wait.
            avoid = list(self.phase[cut - 1])
            for L in range(g):
                cur = self.phase[cut][L]
                best = max((k * TAU / 72 for k in range(72)),
                           key=lambda a: min(abs(self._ang_diff(a, b)) for b in avoid))
                delta = best - cur
                for i in range(cut, n):
                    self.phase[i][L] += delta
                avoid.append(best)
        self.spin_dir = lay.choice((-1.0, 1.0))
        self.swirl_offset = lay.uniform(0.0, TAU)

        # Beat grid (adds half-beats for slow songs so waits stay short).
        grid = sorted(float(b) for b in cfg.beats)
        if len(grid) > 1:
            extra = [(a + b) / 2 for a, b in zip(grid, grid[1:]) if b - a > cfg.beat_max_wait]
            grid = sorted(grid + extra)
        self.grid = grid
        dl = cfg.deadline if cfg.deadline is not None else cfg.max_seconds
        self.drop_time = cfg.drop_time if (cfg.drop_time is not None and 0.5 < cfg.drop_time < dl - 1.0) else None

        self.t = 0.0
        self.first = 0
        self.shift = 0.0
        a = self.rng.uniform(0.0, TAU)
        self.x = 0.0
        self.y = 0.0
        self.vx = math.cos(a) * cfg.ball_speed
        self.vy = math.sin(a) * cfg.ball_speed
        self.budget = 0.0
        self.bounces = 0
        self.grinding = False
        self.grind_angle = 0.0
        self.drop_armed = False                    # drop has arrived; next wall contact smashes
        self.boosting = False                      # drop burst in progress
        self.drop_done = self.drop_time is None
        self.power_until = -1.0                    # drop "power" window end time
        self.drop_started: float | None = None
        self.drop_ended: float | None = None       # first bounce (or the finish) after the drop
        self.drop_reserve = 0                      # rings a held drop must leave behind
        self.last_near_t = -10.0
        self.near_misses = 0
        self.finished_at: float | None = None
        self.done = False
        self.events: list[Event] = []
        self.overdrive = False
        self.energy = 0.5 * cfg.ball_speed ** 2
        self.last_pop_t = 0.0
        self.has_popped = False
        self.record_trace = False                  # renderer turns this on: ball position every step
        self.trace: list[tuple[float, float]] = []

        if cfg.hot_start:
            self._hot_start()
        else:
            self._decide()

    # ------------------------------------------------------------------ rings
    @property
    def remaining(self) -> int:
        return self.cfg.rings - self.first

    def ring_offset(self, i: int, t: float | None = None) -> float:
        c = self.cfg
        t = self.t if t is None else t
        off = self.spin_dir * c.spin_speed * t
        if c.swirl_amount:
            off += c.swirl_amount * math.sin(c.swirl_speed * t + i * c.swirl_twist + self.swirl_offset)
        return off

    def gaps(self, i: int) -> list[tuple[float, float]]:
        off = self.ring_offset(i)
        return [(p + off, h) for p, h in zip(self.phase[i], self.half_gap[i])]

    def ring_radius(self, k: int) -> float:
        return self.cfg.inner_radius + (k + self.shift) * self.cfg.ring_spacing

    @staticmethod
    def _ang_diff(a: float, b: float) -> float:
        return (a - b + math.pi) % TAU - math.pi

    def _ball_half(self, r: float) -> float:
        return math.asin(min(1.0, self.cfg.ball_radius / max(r, 1e-6)))

    def _nearest_gap(self, i: int, theta: float) -> tuple[float, float]:
        best = None
        for centre, half in self.gaps(i):
            d = self._ang_diff(centre, theta)
            if best is None or abs(d) < abs(best[0]):
                best = (d, half)
        return best

    def _in_gap(self, i: int, theta: float, r: float) -> bool:
        d, half = self._nearest_gap(i, theta)
        return abs(d) < half - self._ball_half(r)

    def _edge_dist(self, i: int, theta: float, r: float, t: float) -> float:
        """How far (rad) the ball is from fitting inside ring i's nearest gap at time t.
        Negative = it fits (would break through); small positive = clips the edge."""
        bh = self._ball_half(r)
        off = self.ring_offset(i, t)
        return min(abs(self._ang_diff(p + off, theta)) - (h - bh)
                   for p, h in zip(self.phase[i], self.half_gap[i]))

    # ------------------------------------------------------------- beat grid
    def _next_beat(self, t: float) -> float | None:
        if not self.grid:
            return None
        k = bisect.bisect_left(self.grid, t - BEAT_TOL)
        return self.grid[k] if k < len(self.grid) else None

    def _beat_offset(self, t: float) -> float:
        """Distance (s) from t to the nearest beat (inf without beats)."""
        if not self.grid:
            return math.inf
        k = bisect.bisect_left(self.grid, t)
        best = math.inf
        for j in (k - 1, k):
            if 0 <= j < len(self.grid):
                best = min(best, abs(self.grid[j] - t))
        return best

    # ---------------------------------------------------------------- physics
    def _idle_limit(self) -> float:
        # A hair under the user's limit so float rounding can never tip it over.
        return (self.cfg.max_idle if self.has_popped else self.cfg.first_break_by) - 0.03

    def step(self) -> None:
        c = self.cfg
        dt = 1.0 / PHYSICS_HZ
        rate = c.pop_rate * (c.drop_boost if (self.boosting or self.t < self.power_until) else 1.0)
        if c.deadline is not None and self.first < c.rings:
            dl, rem = self._schedule()
            if c.stall_at > 0 and self.remaining == c.stall_at and self.overdrive and self.t < c.deadline - 1.0:
                self.overdrive = False          # made it to the stall in time: let it breathe
            if not self.overdrive and dl - self.t <= rem / (c.pop_rate * 3.0):
                self.overdrive = True
            need = rem / max(dl - self.t, 0.2) * 1.4
            if self._holding_drop():
                rate = self._drop_rate(rate)
            else:
                rate = max(rate, need)
        elif self._holding_drop():
            rate = self._drop_rate(rate)
        self.budget = min(self.budget + rate * dt, max(1.0, rate * dt))
        self.shift *= math.exp(-c.collapse_rate * dt)

        # The drop: if the ball is mid-burst, power up right now; if it's in the
        # air, the very next wall contact smashes through (never a pause).
        if not self.drop_done and self.t >= self.drop_time:
            if self.grinding:
                self._trigger_drop()
            elif self.t > self.drop_time + 0.6:
                self.drop_done = True
                self.drop_armed = False
            else:
                self.drop_armed = True

        if self.first >= c.rings:
            self.grinding = False
            self.vy += c.gravity * dt
            self.x += self.vx * dt
            self.y += self.vy * dt
        elif self.grinding:
            self._grind()
        else:
            self.vy += c.gravity * dt
            self.x += self.vx * dt
            self.y += self.vy * dt
            d = math.hypot(self.x, self.y)
            if d + c.ball_radius > self.ring_radius(0):
                self.grind_angle = math.atan2(self.y, self.x)
                if (self.drop_armed or self._smashing()
                        or self._in_gap(self.first, self.grind_angle, self.ring_radius(0))):
                    self.grinding = True
                    self._on_enter_gap()
                    self._grind()
                else:
                    self._bounce(self.grind_angle)

        self.t += dt
        if self.record_trace:
            self.trace.append((self.x, self.y))
        if self.finished_at is not None and self.t >= self.finished_at + c.end_hold:
            self.done = True
        if self.t >= c.max_seconds:
            self.done = True

    STALL_RESERVE = 2.6     # seconds kept free before the deadline for the stall moment

    def _schedule(self) -> tuple[float, int]:
        """(deadline, rings) the pacing should aim for right now. With a stall
        planned, the target is to reach the stall point early enough to hold it."""
        c = self.cfg
        if c.stall_at > 0 and self.remaining > c.stall_at:
            return c.deadline - self.STALL_RESERVE, self.remaining - c.stall_at
        return c.deadline, self.remaining

    def _smashing(self) -> bool:
        """Overdrive, or the drop's power window: break rings whatever the gaps say."""
        return self.overdrive or self.t < self.power_until

    DROP_STEER = 0.4        # seconds before the end of a held drop to start sliding off the gap
    DROP_TRAP = 1.2         # seconds the ball is kept trapped after a held drop
    DROP_STEER_MAX = 0.4    # longest the ball may slide past the end to find solid ring

    def _holding_drop(self) -> bool:
        """Inside a drop_length window (overdrive wins: the deadline is a hard rule)."""
        return (self.cfg.drop_length is not None and self.drop_started is not None
                and self.t < self.power_until and not self.overdrive)

    def _trapping(self) -> bool:
        """Around the end of a drop_length window: get the ball onto solid ring."""
        return (self.cfg.drop_length is not None and self.drop_started is not None
                and self.drop_ended is None and not self.overdrive
                and -min(self.DROP_STEER, self.cfg.drop_length / 2) <= self.t - self.power_until < self.DROP_STEER_MAX)

    def _drop_rate(self, rate: float) -> float:
        """Rings/s during a held drop: the usual big hit first, then a steady pace
        that leaves rings over for the rest of the video."""
        c = self.cfg
        if self.t - self.drop_started > c.drop_power:
            # Aim to have few enough rings left that the trap afterwards isn't rushed.
            end, rem = self._schedule() if c.deadline is not None else (c.max_seconds, self.remaining)
            room = end - self.power_until - self.DROP_TRAP - 1.5
            spare = rem - max(0.0, room) * c.pop_rate / 1.6
            rate = max(rem / max(end - self.t, 0.2), spare / max(self.power_until - self.t, 0.2))
            rate = max(25.0, min(rate, c.pop_rate))
        left = max(self.power_until - self.t, 1.0 / PHYSICS_HZ)
        return min(rate, max(8.0, (self.remaining - self.drop_reserve) / left))

    def _solid_offset(self, theta: float) -> float:
        """How far to slide to be on solid ring when the held drop ends."""
        left = max(0.0, self.power_until - self.t)
        ahead = int(self._drop_rate(self.cfg.pop_rate) * left) if left else 0
        i = min(self.cfg.rings - 1, self.first + ahead)
        r, t = self.ring_radius(0), self.t + left
        clear = math.radians(3)
        if self._edge_dist(i, theta, r, t) > clear:
            return 0.0
        off = self.ring_offset(i, t)
        edges = [p + off + s * (h - self._ball_half(r) + clear + 0.01)
                 for p, h in zip(self.phase[i], self.half_gap[i]) for s in (-1, 1)]
        ok = [a for a in edges if self._edge_dist(i, a, r, t) > clear]
        return min((self._ang_diff(a, theta) for a in ok), key=abs, default=0.0)

    def _end_drop(self) -> None:
        if self.drop_started is not None and self.drop_ended is None:
            self.drop_ended = self.t

    def _trigger_drop(self) -> None:
        self.drop_done = True
        self.boosting = True
        c = self.cfg
        self.drop_started = self.t
        self.power_until = self.t + (c.drop_power if c.drop_length is None else c.drop_length)
        self.drop_reserve = max(c.stall_at + 30, int(self.remaining * 0.15))
        self.events.append(Event(self.t, "drop", self.grind_angle, self.remaining))

    def _on_enter_gap(self) -> None:
        """The ball just hit a gap (no waiting -- beat timing is done by aiming)."""
        if not self.drop_done and (self.drop_armed or 0 <= self.drop_time - self.t <= BEAT_TOL):
            self.drop_armed = False
            self._trigger_drop()

    def _place_on_wall(self, theta: float) -> None:
        r = self.ring_radius(0) - self.cfg.ball_radius
        self.x = math.cos(theta) * r
        self.y = math.sin(theta) * r

    def _grind(self) -> None:
        c = self.cfg
        trapping = self._trapping()
        if trapping:
            d = self._solid_offset(self.grind_angle)
        else:
            d, _ = self._nearest_gap(self.first, self.grind_angle)
        max_move = c.track_speed / PHYSICS_HZ
        self.grind_angle += max(-max_move, min(max_move, d))
        theta = self.grind_angle

        stopped = trapping and self.t >= self.power_until      # held drop is over: no more breaking
        while not stopped and self.budget >= 1.0 and self.first < c.rings and (
                self._smashing() or self._in_gap(self.first, theta, self.ring_radius(0))):
            self.first += 1
            self.shift += 1.0
            self.budget -= 1.0
            self.last_pop_t = self.t
            self.has_popped = True
            self.events.append(Event(self.t, "pop", theta, self.remaining))
        if self.first >= c.rings:
            self.finished_at = self.t
            self._end_drop()
            self.grinding = False
            self.boosting = False
            self.events.append(Event(self.t, "finish", theta, 0))
            return
        self._place_on_wall(theta)
        if not self._smashing() and not self._in_gap(self.first, theta, self.ring_radius(0)):
            self.grinding = False
            self._bounce(theta)

    def _bounce(self, theta: float) -> None:
        c = self.cfg
        self.boosting = False
        self._end_drop()
        nx, ny = math.cos(theta), math.sin(theta)
        dot = self.vx * nx + self.vy * ny
        if dot > 0:
            self.vx -= 2 * dot * nx
            self.vy -= 2 * dot * ny
            j = math.radians(self.rng.uniform(-1, 1) * c.bounce_jitter_deg)
            cj, sj = math.cos(j), math.sin(j)
            self.vx, self.vy = self.vx * cj - self.vy * sj, self.vx * sj + self.vy * cj
            s = math.hypot(self.vx, self.vy) or 1.0
            if c.gravity == 0:
                want = c.ball_speed
            else:
                want = math.sqrt(max((0.25 * c.ball_speed) ** 2,
                                     2 * (self.energy + c.gravity * (math.sin(theta) * self.ring_radius(0)))))
            self.vx *= want / s
            self.vy *= want / s
            self.bounces += 1
            self.events.append(Event(self.t, "bounce", theta, self.remaining))
            self._place_on_wall(theta)
            self._decide()
        else:
            self._place_on_wall(theta)
            if c.drop_length is not None and self.drop_ended == self.t:
                self._decide()          # held drop just ended: aim this flight too

    def _hot_start(self) -> None:
        """Start with the ball already in the deepest gap, breaking rings at t=0."""
        best, best_depth = 0.0, -1
        for k in range(360):
            th = k * TAU / 360
            dep = self._gap_depth(th, 0.0, cap=300)
            if dep > best_depth:
                best, best_depth = th, dep
        self.grind_angle = best
        self._place_on_wall(best)
        out = best + math.radians(self.rng.uniform(-40, 40))
        self.vx = math.cos(out) * self.cfg.ball_speed
        self.vy = math.sin(out) * self.cfg.ball_speed
        self.grinding = True
        self.budget = 1.0

    # --------------------------------------------------------------- director
    def _landings(self, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        speed = math.hypot(self.vx, self.vy) or c.ball_speed
        r = self.ring_radius(0) - c.ball_radius
        ux, uy = np.cos(dirs), np.sin(dirs)
        if c.gravity == 0:
            b = self.x * ux + self.y * uy
            for _ in range(2):      # 2nd pass: the wall will have slid inward a bit by then
                cc = self.x * self.x + self.y * self.y - r * r
                s = -b + np.sqrt(np.maximum(b * b - cc, 0.0))
                T = s / speed
                r = (c.inner_radius + self.shift * np.exp(-c.collapse_rate * T) * c.ring_spacing
                     - c.ball_radius)
            return np.arctan2(self.y + s * uy, self.x + s * ux), T
        dt = 1.0 / 120
        px = np.full(len(dirs), self.x)
        py = np.full(len(dirs), self.y)
        vx, vy = ux * speed, uy * speed
        T = np.full(len(dirs), np.inf)
        ang = np.zeros(len(dirs))
        for k in range(1, int(4.0 / dt)):
            vy = vy + c.gravity * dt
            px = px + vx * dt
            py = py + vy * dt
            hit = np.isinf(T) & (px * px + py * py >= r * r)
            if hit.any():
                T[hit] = k * dt
                ang[hit] = np.arctan2(py[hit], px[hit])
            if not np.isinf(T).any():
                break
        return ang, T

    def _gap_depth(self, theta: float, t: float, cap: int = 25) -> int:
        """How many rings in a row the ball would break landing at theta at time t."""
        r = self.ring_radius(0)
        margin = math.radians(2.0)
        depth = 0
        for i in range(self.first, min(self.cfg.rings, self.first + cap)):
            if self._edge_dist(i, theta, r, t) > -margin:
                break
            depth += 1
        return depth

    SPEED_MIN, SPEED_MAX = 0.85, 1.2       # how much the director may nudge the ball's speed

    def _decide(self) -> None:
        """Called at launch and after every bounce. Picks the next flight's
        direction AND (slightly) its speed, so the ball never pauses:
        1. hit the wall exactly on the drop (it then smashes through),
        2. break through when the idle limit / deadline demands it, on a beat if possible,
        3. otherwise: on-beat breakthroughs that barely bend the bounce, steer away
           from off-beat gaps, keep quiet before the drop / during the stall,
           and set up near misses."""
        c = self.cfg
        if not c.director or self.first >= c.rings:
            return
        base = math.hypot(self.vx, self.vy) or c.ball_speed
        nat = math.atan2(self.vy, self.vx)
        dirs = nat + np.linspace(-math.pi, math.pi, 180, endpoint=False)
        phis, Ts = self._landings(dirs)
        k_nat = 90                                    # dirs[90] == nat
        r = self.ring_radius(0)
        limit = self._idle_limit()
        margin = 0.45 if c.gravity == 0 else 0.8
        T_nat = float(Ts[k_nat])
        since = self.t - self.last_pop_t
        # "critical": must break through on this bounce (any timing).
        # "soon": want to break through, but only if it can be on the beat.
        critical = since + T_nat + margin > limit
        soon = since + T_nat + margin + 1.6 > limit
        stalling = (c.stall_at > 0 and self.remaining <= c.stall_at and self.has_popped)
        if c.deadline is not None:
            if stalling:
                critical = critical or c.deadline - self.t < 1.0
            else:
                dl, rem = self._schedule()
                need = rem / c.pop_rate
                critical = critical or dl - self.t < need * 1.25 + 1.0
                soon = soon or dl - self.t < need * 1.6 + 2.0
        retime = c.gravity == 0 and bool(self.grid)
        # Just after a held drop: stay trapped, unless the idle limit or deadline can't afford it.
        trap_end = -1.0
        if c.drop_length is not None and self.drop_ended is not None and not self.overdrive:
            afford = c.deadline is None or c.deadline - self.t > self.remaining / (c.pop_rate * 2.0) + 1.5
            if afford and since + T_nat + margin <= limit:
                trap_end = self.drop_ended + self.DROP_TRAP

        # Candidates: (k, direction, speed, landing time, edge distance, deviation, angle, on_beat)
        cands = []
        for k, (d, phi, T) in enumerate(zip(dirs.tolist(), phis.tolist(), Ts.tolist())):
            if not math.isfinite(T) or T < 0.04:
                continue
            dev = abs(self._ang_diff(d, nat))
            opts = [(base, T)]
            if retime:
                # Speed up / slow down a touch so the ball lands exactly on a beat.
                lo_t, hi_t = self.t + T / self.SPEED_MAX, self.t + T / self.SPEED_MIN
                j = bisect.bisect_left(self.grid, lo_t)
                best_b = None
                while j < len(self.grid) and self.grid[j] <= hi_t:
                    b = self.grid[j]
                    if best_b is None or abs(b - self.t - T) < abs(best_b - self.t - T):
                        best_b = b
                    j += 1
                if best_b is not None and abs(best_b - self.t - T) > 1e-4:
                    Tb = best_b - self.t
                    opts.append((base * T / Tb, Tb))
            for v, Tv in opts:
                tl = self.t + Tv
                e = self._edge_dist(self.first, phi, r, tl)
                cands.append((k, d, v, tl, e, dev, phi, self._beat_offset(tl) <= BEAT_TOL))
        if not cands:
            return
        gap_m = math.radians(2)

        def take(cand):
            _, d, v, *_ = cand
            self.vx, self.vy = math.cos(d) * v, math.sin(d) * v
            self.plan = (cand[3], cand[7])          # (predicted landing time, on beat?)

        def speed_pen(cand):
            return abs(cand[2] / base - 1.0) * 30.0     # 10% speed change ~ 3 rings of score

        # 0. Trapped after a held drop: land on solid ring, with a proper flight across.
        if self.t < trap_end:
            solid = [x for x in cands if x[4] > math.radians(3) and x[2] == base
                     and x[3] - self.t >= 0.2 and x[3] - self.last_pop_t <= limit - margin]
            if solid:
                take(min(solid, key=lambda x: x[5]))
                return

        # 1. The drop: touch the wall right on it (the armed drop smashes through).
        if not self.drop_done and self.drop_time - self.t < 0.6:
            hits = [x for x in cands if self.drop_time <= x[3] <= self.drop_time + BEAT_TOL
                    and self.drop_time - self.last_pop_t <= limit]
            if hits:
                def drop_score(x):
                    dep = self._gap_depth(x[6], x[3], cap=400) if x[4] < -gap_m else 0
                    return dep - x[5] * 15.0 - speed_pen(x)
                take(max(hits, key=drop_score))
                return

        def in_hold(tl):
            return (not self.drop_done) and self.drop_time - c.drop_hold <= tl < self.drop_time

        # 2. Break through now (critical: any timing; soon: on the beat only).
        stall_quiet = stalling and not critical
        if critical or (soon and not stall_quiet):
            best, best_s = None, -1e9
            for x in cands:
                k, d, v, tl, e, dev, phi, on_beat = x
                if e >= -gap_m or tl - self.last_pop_t > limit:
                    continue
                if not critical and (not on_beat or in_hold(tl)):
                    continue
                dep = self._gap_depth(phi, tl)
                if dep == 0:
                    continue
                # On-beat options always beat off-beat ones; then deep, natural-looking.
                sc = min(dep, 25) - dev * 8.0 - speed_pen(x) + (1000.0 if on_beat else 0.0)
                if sc > best_s:
                    best, best_s = x, sc
            if best is not None:
                take(best)
                return
            if critical:
                return

        natural = [x for x in cands if x[0] == k_nat and x[2] == base]
        nat_c = natural[0] if natural else None
        nat_enters = nat_c is not None and nat_c[4] < 0
        nat_tl = nat_c[3] if nat_c else self.t + T_nat

        # 3a. Keep quiet before the drop / during the stall: steer away from gaps.
        if stalling or in_hold(nat_tl):
            if nat_enters:
                solid = [x for x in cands if x[4] > math.radians(4) and x[2] == base
                         and (stalling or in_hold(x[3]))]
                if c.near_miss:
                    near = [x for x in solid if x[4] < self._ball_half(r) * 1.1 + math.radians(1.5)]
                    if near:
                        solid = near
                if solid:
                    take(min(solid, key=lambda x: x[5]))
            elif c.near_miss and self.t - self.last_near_t > 0.8:
                self._near_miss(cands, take)
            return

        # 3b. On-beat breakthrough that barely bends the bounce.
        if self.grid:
            ok = [x for x in cands if x[7] and x[4] < -gap_m and x[5] <= math.radians(20)
                  and not in_hold(x[3]) and self._gap_depth(x[6], x[3]) >= 8]
            if ok:
                take(min(ok, key=lambda x: x[5] * 15.0 + speed_pen(x)))
                return
            # 3c. The natural bounce would break through OFF the beat: steer onto solid
            # ring instead (a later bounce gets lined up on a beat).
            nat_risky = nat_c is not None and nat_c[4] < math.radians(3)   # in, or within a hair of it
            if nat_risky and not nat_c[7]:
                solid = [x for x in cands if x[4] > math.radians(4) and x[2] == base]
                if solid:
                    take(min(solid, key=lambda x: x[5]))
                    return

        # 3d. Near miss: clip the very lip of a gap.
        if c.near_miss and not nat_enters and self.t - self.last_near_t > 1.2 \
                and self.rng.random() < c.near_miss_chance:
            self._near_miss(cands, take)

    def _near_miss(self, cands, take) -> None:
        r = self.ring_radius(0)
        bh = self._ball_half(r)
        lo, hi = math.radians(2.5), bh * 1.1 + math.radians(1.5)
        base = math.hypot(self.vx, self.vy)
        near = [x for x in cands if lo < x[4] < hi and x[5] < math.radians(35) and abs(x[2] - base) < 1e-9]
        if near:
            take(min(near, key=lambda x: x[5]))
            self.last_near_t = self.t
            self.near_misses += 1

    # ------------------------------------------------------------------- run
    def advance(self, seconds: float) -> list[Event]:
        start = len(self.events)
        steps = max(1, round(seconds * PHYSICS_HZ))
        for _ in range(steps):
            if self.done:
                break
            self.step()
        evs = self.events[start:]
        return evs

    def run_to_end(self, stop_at: float | None = None) -> float:
        while not self.done and (stop_at is None or self.t < stop_at):
            self.step()
        return self.finished_at if self.finished_at is not None else self.t
