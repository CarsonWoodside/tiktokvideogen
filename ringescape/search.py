"""Seed search: simulate many runs headlessly and pick the most engaging one.

The hard rules (max length, max idle, first break) are enforced inside the
simulation by the director, so every candidate already obeys them. The search
picks, within the wanted length range:

* 1 ball:  the least boring run -- short waits, quick first break, the drop
           burst actually landing on the drop, no last-second overdrive.
* N balls: the most exciting race -- every racer shares the same ring layout
           (fair), and the search picks the ball starts that give the most lead
           changes and the closest finish (runner-up only a few rings short).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np

from .sim import SimConfig, Simulation


@dataclass
class RunStats:
    seed: int
    ball_seed: int | None
    finished: bool
    finish: float          # time the last ring broke (inf if never)
    length: float          # video length (finish + tail)
    max_idle: float
    mean_idle: float
    first_pop: float
    bursts: int
    biggest_burst: int
    overdrive: bool
    drop_planned: bool
    drop_hit: bool
    drop_error: float      # how far (s) a held drop was from --drop-length
    near_misses: int
    pops: np.ndarray       # pop times, for race timelines

    def violation(self, cfg: SimConfig, lo: float, hi: float) -> float:
        if not self.finished:
            return 1e6
        v = max(0.0, lo - self.length) + max(0.0, self.length - hi)
        v += 10 * max(0.0, self.max_idle - cfg.max_idle)
        v += 10 * max(0.0, self.first_pop - cfg.first_break_by)
        return v

    def boredom(self, lo: float, hi: float) -> float:
        mid = (lo + hi) / 2
        b = self.max_idle + self.first_pop + self.mean_idle + 0.1 * abs(self.length - mid)
        b += 1.5 if self.overdrive else 0.0
        b += 2.0 if (self.drop_planned and not self.drop_hit) else 0.0
        b += 4.0 * self.drop_error
        return b


def _drop_error(sim: Simulation) -> float:
    if sim.cfg.drop_length is None or sim.drop_started is None:
        return 0.0
    end = sim.drop_ended if sim.drop_ended is not None else sim.t
    return abs(end - sim.drop_started - sim.cfg.drop_length)


def analyse(sim: Simulation, tail: float) -> RunStats:
    pops = np.array([e.t for e in sim.events if e.kind == "pop"])
    finished = sim.finished_at is not None
    end = sim.finished_at if finished else sim.t
    common = dict(seed=sim.cfg.seed, ball_seed=sim.cfg.ball_seed, finished=finished,
                  finish=end if finished else float("inf"), length=end + tail,
                  overdrive=sim.overdrive, drop_planned=sim.drop_time is not None,
                  drop_hit=any(e.kind == "drop" for e in sim.events),
                  drop_error=_drop_error(sim), near_misses=sim.near_misses, pops=pops)
    if not len(pops):
        return RunStats(max_idle=end, mean_idle=end, first_pop=end, bursts=0, biggest_burst=0, **common)
    idles = np.diff(np.concatenate([[0.0], pops])).tolist()
    if not finished:
        idles.append(sim.t - pops[-1])
    bursts, cur, biggest, gaps = 0, 0, 0, []
    for gap in idles:
        if gap > 0.25:
            if cur:
                bursts += 1
                biggest = max(biggest, cur)
                gaps.append(gap)
            cur = 1
        else:
            cur += 1
    if cur:
        bursts += 1
        biggest = max(biggest, cur)
    return RunStats(max_idle=max(idles), mean_idle=(sum(gaps) / len(gaps) if gaps else 0.0),
                    first_pop=float(pops[0]), bursts=bursts, biggest_burst=biggest, **common)


def _run(cfg: SimConfig, tail: float) -> RunStats:
    sim = Simulation(cfg)
    sim.run_to_end()
    return analyse(sim, tail)


# --------------------------------------------------------------------- 1 ball
def best_single(cfg: SimConfig, lo: float, hi: float, tries: int, tail: float,
                start_seed: int = 1, log=print) -> tuple[list[SimConfig], dict]:
    results = [_run(replace(cfg, seed=s), tail) for s in range(start_seed, start_seed + tries)]
    results.sort(key=lambda r: (r.violation(cfg, lo, hi), r.boredom(lo, hi)))
    valid = [r for r in results if r.violation(cfg, lo, hi) == 0]
    log(f"  {len(valid)} of {tries} seeds give a {lo:.0f}-{hi:.0f}s video "
        f"(first break <= {cfg.first_break_by:g}s, never idle > {cfg.max_idle:g}s).")
    log("   seed  length  first break  longest idle  avg idle  bursts  biggest  notes")
    for r in results[:5]:
        notes = []
        if r.drop_planned:
            notes.append("hits drop" if r.drop_hit else "misses drop")
        if r.overdrive:
            notes.append("overdrive finish")
        if r.violation(cfg, lo, hi):
            notes.append("OUT OF RANGE")
        log(f"  {r.seed:>5}  {r.length:5.1f}s  {r.first_pop:10.1f}s  {r.max_idle:11.1f}s  "
            f"{r.mean_idle:7.1f}s  {r.bursts:>6}  {r.biggest_burst:>7}  {', '.join(notes)}")
    best = results[0]
    if not valid:
        log("  WARNING: no seed landed in the length range; using the closest. Widen --length, "
            "or change --rings (more rings = longer).")
    log(f"-> using seed {best.seed}")
    return [replace(cfg, seed=best.seed)], {"seed": best.seed, "length": best.length,
                                            "first_break": best.first_pop, "max_idle": best.max_idle,
                                            "drop_hit": best.drop_hit}


# --------------------------------------------------------------------- race
def _remaining(r: RunStats, rings: int, ts: np.ndarray) -> np.ndarray:
    return rings - np.searchsorted(r.pops, ts, side="right")


def _race_score(rs: list[RunStats], cfg: SimConfig, lo: float, hi: float, tail: float):
    fin = [r.finish for r in rs]
    w = int(np.argmin(fin))
    tw = fin[w]
    if not np.isfinite(tw):
        return None
    srt = sorted(fin)
    tie = len(srt) > 1 and srt[1] - srt[0] < 0.15
    ts = np.arange(0.0, tw, 0.1)
    R = np.array([_remaining(r, cfg.rings, ts) for r in rs])
    leader, changes = None, 0
    for col in R.T:
        b = int(np.argmin(col))
        if leader is None:
            leader = b
        elif b != leader and col[b] + 3 < col[leader]:
            leader = b
            changes += 1
    at_end = sorted(int(_remaining(r, cfg.rings, np.array([tw]))[0]) for r in rs)
    margin = at_end[1] if len(at_end) > 1 else 0
    length = tw + tail
    win = rs[w]
    win_rules = win.violation(replace(cfg), lo, hi)
    others = float(np.mean([r.boredom(lo, hi) for i, r in enumerate(rs) if i != w]))
    score = (win.boredom(lo, hi) + 0.3 * others - 0.8 * min(changes, 6)
             + 0.03 * abs(margin - 25) + (6.0 if tie else 0.0))
    return (win_rules, score, w, changes, margin, length, tie)


def best_race(cfg: SimConfig, n: int, lo: float, hi: float, tries: int, tail: float,
              start_seed: int = 1, log=print) -> tuple[list[SimConfig], dict]:
    per_layout = 8
    layouts = max(6, tries // per_layout)
    best = None
    for s in range(start_seed, start_seed + layouts):
        runs = [_run(replace(cfg, seed=s, ball_seed=b), tail) for b in range(1, per_layout + 1)]
        for combo in itertools.combinations(range(per_layout), n):
            rs = [runs[i] for i in combo]
            sc = _race_score(rs, cfg, lo, hi, tail)
            if sc is None:
                continue
            key = (sc[0], sc[1])
            if best is None or key < best[0]:
                best = (key, s, [rs[i].ball_seed for i in range(n)], sc)
    if best is None:
        raise SystemExit("No race finished -- try fewer --rings or a longer --max-length.")
    (_, _), s, balls, (rules, score, w, changes, margin, length, tie) = best
    log(f"  searched {layouts} ring layouts x {per_layout} ball starts "
        f"({layouts * per_layout} runs).")
    log(f"-> layout seed {s}, ball seeds {balls}: {length:.1f}s video, {changes} lead change(s), "
        f"runner-up {margin} ring(s) short" + ("  (tie!)" if tie else "")
        + ("" if rules == 0 else "  WARNING: outside the length range"))
    cfgs = [replace(cfg, seed=s, ball_seed=b) for b in balls]
    return cfgs, {"seed": s, "ball_seeds": balls, "length": length, "lead_changes": changes,
                  "margin": margin, "winner_index": w}
