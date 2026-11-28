"""Builds the soundtrack.

The trick from the original videos: the song plays clearly only while rings
are breaking. The rest of the time it is low-pass filtered so it sounds
muffled, as if heard through a wall. We make two copies of the song (dry and
muffled) and crossfade between them with an envelope driven by the
simulation's pop events. Optional pop / bounce sound effects go on top.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from .sim import Event

SR = 44100


def _ffmpeg(args: list[str], data: bytes | None = None) -> bytes:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
                          input=data, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + proc.stderr.decode(errors="replace"))
    return proc.stdout


def load_audio(path: str | Path, start: float = 0.0, duration: float | None = None,
               sr: int = SR, channels: int = 2) -> np.ndarray:
    """Decode any audio/video file ffmpeg understands to float32 (n, channels)."""
    args = ["-ss", f"{start:.3f}", "-i", str(path)]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    args += ["-vn", "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    raw = _ffmpeg(args)
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def ffmpeg_filter(audio: np.ndarray, af: str) -> np.ndarray:
    """Run an ffmpeg audio filter chain over a numpy buffer."""
    raw = _ffmpeg(["-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                   "-af", af, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                  audio.astype(np.float32).tobytes())
    out = np.frombuffer(raw, np.float32).reshape(-1, 2)
    return _fit(out, len(audio))


def _fit(a: np.ndarray, n: int) -> np.ndarray:
    if len(a) >= n:
        return a[:n].copy()
    return np.vstack([a, np.zeros((n - len(a), 2), np.float32)])


def open_envelope(events: list[Event], length_s: float, hold: float,
                  attack: float, release: float) -> np.ndarray:
    """0..1 per audio sample: 1 while rings are breaking (song unmuffled)."""
    step = 0.001  # build at 1 ms resolution, then interpolate to samples
    n = int(length_s / step) + 2
    target = np.zeros(n, np.float32)
    for e in events:
        if e.kind == "pop":
            a = int(e.t / step)
            target[a:a + int(hold / step) + 1] = 1.0
    env = np.empty(n, np.float32)
    v = 0.0
    ka = 1 - np.exp(-step / max(attack, 1e-4))
    kr = 1 - np.exp(-step / max(release, 1e-4))
    for i in range(n):  # one-pole smoothing with separate attack / release
        tgt = target[i]
        v += (tgt - v) * (ka if tgt > v else kr)
        env[i] = v
    samples = int(length_s * SR)
    return np.interp(np.arange(samples) / SR, np.arange(n) * step, env).astype(np.float32)


def _synth_pop(freq: float, dur: float = 0.045) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    tone = np.sin(2 * np.pi * freq * t) * 0.7 + np.sin(2 * np.pi * freq * 2.01 * t) * 0.3
    return (tone * np.exp(-t * 90)).astype(np.float32)


def _synth_bounce(dur: float = 0.12) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    f = 180 * np.exp(-t * 18) + 60                      # quick pitch drop -> soft "thud"
    phase = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(phase) * np.exp(-t * 35)).astype(np.float32)


def _place(out: np.ndarray, clip: np.ndarray, t: float, gain: float) -> None:
    a = int(t * SR)
    if a >= len(out):
        return
    b = min(len(out), a + len(clip))
    seg = clip[: b - a]
    if seg.ndim == 1:
        seg = seg[:, None]
    out[a:b] += seg * gain


def _synth_boom(dur: float = 1.2) -> np.ndarray:
    """Deep sub drop + noise burst for the drop / finale."""
    t = np.arange(int(dur * SR)) / SR
    f = 30 + 90 * np.exp(-t * 6)
    phase = 2 * np.pi * np.cumsum(f) / SR
    sub = np.sin(phase) * np.exp(-t * 2.5)
    noise = np.random.default_rng(3).normal(0, 1, len(t)) * np.exp(-t * 14) * 0.35
    return (sub + noise).astype(np.float32) * 0.9


def _pan(clip: np.ndarray, pan: float) -> np.ndarray:
    """Mono/stereo clip -> stereo with constant-power pan (-1 left .. 1 right)."""
    if clip.ndim == 2:
        clip = clip.mean(axis=1)
    a = (pan + 1) * np.pi / 4
    return np.column_stack([clip * np.cos(a), clip * np.sin(a)]).astype(np.float32) * 1.414


def build_sfx(events: list[Event], length_s: float, total_rings: int, pop_volume: float,
              bounce_volume: float, pop_sample: np.ndarray | None = None,
              bounce_sample: np.ndarray | None = None, fps_bucket: float = 1 / 60,
              pan: float = 0.0) -> np.ndarray:
    out = np.zeros((int(length_s * SR), 2), np.float32)
    rng = np.random.default_rng(0)
    last_pop_bucket = -1
    cache: dict = {}
    bounce = _pan(bounce_sample if bounce_sample is not None else _synth_bounce(), pan)
    pop_s = _pan(pop_sample, pan) if pop_sample is not None else None
    for e in events:
        if e.kind == "pop" and pop_volume > 0:
            bucket = int(e.t / fps_bucket)      # at most one pop sound per ~frame
            if bucket == last_pop_bucket:
                continue
            last_pop_bucket = bucket
            if pop_s is not None:
                clip = pop_s
            else:
                progress = 1 - e.remaining / max(1, total_rings)      # pitch rises as rings run out
                semis = round(progress * 24 + rng.integers(0, 3))
                if semis not in cache:
                    cache[semis] = _pan(_synth_pop(440 * 2 ** (semis / 12)), pan)
                clip = cache[semis]
            _place(out, clip, e.t, pop_volume)
        elif e.kind == "bounce" and bounce_volume > 0:
            _place(out, bounce, e.t, bounce_volume)
    return out


def build_soundtrack(event_lists: list[list[Event]], length_s: float, total_rings: int, song: str | None,
                     song_start: float, song_volume: float, muffle_cutoff: float,
                     muffle_volume: float, hold: float, attack: float, release: float,
                     always_open_after: float | None, pop_volume: float, bounce_volume: float,
                     pop_sound: str | None, bounce_sound: str | None, fx_volume: float = 0.6,
                     finale_at: float | None = None, log=print) -> np.ndarray:
    """event_lists: one list of events per ball (a race pans the balls apart)."""
    n = int(length_s * SR)
    mix = np.zeros((n, 2), np.float32)
    all_events = sorted((e for evs in event_lists for e in evs), key=lambda e: e.t)

    if song:
        log(f"Loading song: {song} (from {song_start:.2f}s)")
        dry = _fit(load_audio(song, song_start, length_s + 0.5), n)
        if len(dry) and np.abs(dry).max() == 0:
            log("  warning: song decoded as silence")
        c = muffle_cutoff
        muffled = ffmpeg_filter(dry, f"lowpass=f={c}:p=2,lowpass=f={c}:p=2") * muffle_volume
        env = open_envelope(all_events, length_s, hold, attack, release)
        if always_open_after is not None and always_open_after < length_s:
            a = int(always_open_after * SR)
            ramp = np.clip((np.arange(n - a) / SR) / max(release, 0.05), 0, 1)
            env[a:] = np.maximum(env[a:], ramp)
        env = env[:, None]
        mix += (dry * env + muffled * (1 - env)) * song_volume

    pop = load_audio(pop_sound, duration=2.0) if pop_sound else None
    bnc = load_audio(bounce_sound, duration=2.0) if bounce_sound else None
    k = len(event_lists)
    for i, evs in enumerate(event_lists):
        pan = 0.0 if k == 1 else -0.6 + 1.2 * i / (k - 1)
        vol = 1.0 if k == 1 else 0.75
        mix += build_sfx(evs, length_s, total_rings, pop_volume * vol, bounce_volume * vol, pop, bnc, pan=pan)

    if fx_volume > 0:
        boom = _pan(_synth_boom(), 0.0)
        drops = sorted({round(e.t, 1) for e in all_events if e.kind == "drop"})
        for t in drops[:1]:
            _place(mix, boom, t, fx_volume * 0.8)
        if finale_at is not None:
            _place(mix, boom, finale_at, fx_volume)

    fade = min(n, int(0.4 * SR))
    if fade:
        mix[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    peak = float(np.abs(mix).max()) if len(mix) else 0.0
    if peak > 0.98:
        log(f"Soft-limiting (peak was {peak:.2f})")
        mix = np.tanh(mix / peak * 1.2) / np.tanh(1.2) * 0.97
    return mix


def write_wav(path: str | Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
