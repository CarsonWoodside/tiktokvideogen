"""Builds the soundtrack.

The trick from the original videos: the song plays clearly only while rings
are breaking, and sounds muffled ("through a wall") the rest of the time.

Signal chain:
1. Song -> a REAL low-pass filter sweep: the cutoff glides from ~700 Hz to
   20 kHz as breakthroughs start and back down after (ffmpeg biquads driven by
   per-5ms commands) -- no phase-smeared blending of two copies.
2. Sound effects in the song's key: ring-break plucks climb the song's scale
   as the rings run out; bounce thuds duck under the song's kick drum.
   Drop / finale booms.
3. Mastering: two-pass EBU R128 loudness normalisation to -14 LUFS integrated,
   -1 dBTP true peak (what TikTok / Reels / Shorts normalise to).
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .sim import Event

SR = 44100
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}


def _ffmpeg(args: list[str], data: bytes | None = None, cwd: str | None = None,
            want_stderr: bool = False):
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info" if want_stderr else "error",
                           *args], input=data, capture_output=True, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + proc.stderr.decode(errors="replace")[-2000:])
    return (proc.stdout, proc.stderr.decode(errors="replace")) if want_stderr else proc.stdout


def load_audio(path: str | Path, start: float = 0.0, duration: float | None = None,
               sr: int = SR, channels: int = 2) -> np.ndarray:
    """Decode any audio/video file ffmpeg understands to float32 (n, channels)."""
    args = ["-ss", f"{start:.3f}", "-i", str(path)]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    args += ["-vn", "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    raw = _ffmpeg(args)
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def ffmpeg_filter(audio: np.ndarray, af: str, cwd: str | None = None) -> np.ndarray:
    """Run an ffmpeg audio filter chain over a stereo numpy buffer."""
    raw = _ffmpeg(["-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                   "-af", af, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                  audio.astype(np.float32).tobytes(), cwd=cwd)
    out = np.frombuffer(raw, np.float32).reshape(-1, 2)
    return _fit(out, len(audio))


def _fit(a: np.ndarray, n: int) -> np.ndarray:
    if len(a) >= n:
        return a[:n].copy()
    return np.vstack([a, np.zeros((n - len(a), 2), np.float32)])


def open_envelope(events: list[Event], length_s: float, hold: float,
                  attack: float, release: float, step: float = 0.001) -> np.ndarray:
    """0..1 at `step` resolution: 1 while rings are breaking (song unmuffled)."""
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
    for i in range(n):
        tgt = target[i]
        v += (tgt - v) * (ka if tgt > v else kr)
        env[i] = v
    return env


def _to_samples(env: np.ndarray, length_s: float, step: float = 0.001) -> np.ndarray:
    samples = int(length_s * SR)
    return np.interp(np.arange(samples) / SR, np.arange(len(env)) * step, env).astype(np.float32)


# ------------------------------------------------------------------- filter
def sweep_filter(dry: np.ndarray, env_ms: np.ndarray, f_low: float, f_high: float = 20000.0,
                 log=print) -> np.ndarray:
    """Low-pass the song with a cutoff that follows the envelope (log-scale glide).
    Two cascaded 2-pole biquads (24 dB/oct), retuned every 5 ms."""
    step = 0.005
    env = env_ms[:: int(step / 0.001)]
    cut = np.exp(np.log(f_low) + env * (np.log(f_high) - np.log(f_low)))
    lines, last = [], None
    for i, f in enumerate(cut.tolist()):
        if last is None or abs(f - last) / last > 0.004:
            lines.append(f"{i * step:.3f} lowpass@a frequency {f:.1f}, lowpass@b frequency {f:.1f};")
            last = f
    with tempfile.TemporaryDirectory() as td:
        Path(td, "cmds.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
        f0 = cut[0]
        af = (f"asetnsamples=n=220:p=0,asendcmd=f=cmds.txt,"
              f"lowpass@a=f={f0:.1f}:p=2,lowpass@b=f={f0:.1f}:p=2")
        return ffmpeg_filter(dry, af, cwd=td)


# ------------------------------------------------------------------- synths
def _synth_pluck(freq: float, dur: float = 0.11) -> np.ndarray:
    """Short bright pluck: fundamental + soft harmonics, fast attack, quick decay."""
    t = np.arange(int(dur * SR)) / SR
    tone = (np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * freq * 2 * t)
            + 0.12 * np.sin(2 * np.pi * freq * 3 * t))
    env = np.minimum(1.0, t / 0.002) * np.exp(-t * 38)
    return (tone * env * 0.6).astype(np.float32)


def _synth_bounce(dur: float = 0.12) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    f = 170 * np.exp(-t * 20) + 55
    phase = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(phase) * np.exp(-t * 38)).astype(np.float32)


def _synth_boom(dur: float = 1.2) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    f = 30 + 90 * np.exp(-t * 6)
    phase = 2 * np.pi * np.cumsum(f) / SR
    sub = np.sin(phase) * np.exp(-t * 2.5)
    noise = np.random.default_rng(3).normal(0, 1, len(t)) * np.exp(-t * 14) * 0.35
    return (sub + noise).astype(np.float32) * 0.9


def _pan(clip: np.ndarray, pan: float) -> np.ndarray:
    if clip.ndim == 2:
        clip = clip.mean(axis=1)
    a = (pan + 1) * np.pi / 4
    return np.column_stack([clip * np.cos(a), clip * np.sin(a)]).astype(np.float32) * 1.414


def _place(out: np.ndarray, clip: np.ndarray, t: float, gain: float) -> None:
    a = int(t * SR)
    if a >= len(out) or a < 0:
        return
    b = min(len(out), a + len(clip))
    seg = clip[: b - a]
    if seg.ndim == 1:
        seg = seg[:, None]
    out[a:b] += seg * gain


def _scale_freq(root: int, mode: str, step_idx: int) -> float:
    sc = SCALES.get(mode, SCALES["minor"])
    midi = 72 + root - (12 if root > 6 else 0) + 12 * (step_idx // 7) + sc[step_idx % 7]
    return 440.0 * 2 ** ((midi - 69) / 12)


def build_sfx(events: list[Event], length_s: float, total_rings: int, pop_volume: float,
              bounce_volume: float, key: tuple[int, str], pop_sample: np.ndarray | None = None,
              bounce_sample: np.ndarray | None = None, fps_bucket: float = 1 / 60,
              pan: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Returns (pops, bounces) as separate stereo tracks so bounces can be ducked."""
    n = int(length_s * SR)
    pops_out = np.zeros((n, 2), np.float32)
    bnc_out = np.zeros((n, 2), np.float32)
    rng = np.random.default_rng(0)
    last_bucket = -1
    cache: dict = {}
    bounce = _pan(bounce_sample if bounce_sample is not None else _synth_bounce(), pan)
    pop_s = _pan(pop_sample, pan) if pop_sample is not None else None
    root, mode = key
    for e in events:
        if e.kind == "pop" and pop_volume > 0:
            bucket = int(e.t / fps_bucket)
            if bucket == last_bucket:
                continue
            last_bucket = bucket
            if pop_s is not None:
                clip = pop_s
            else:
                # Climb two octaves of the song's scale as the rings run out.
                progress = 1 - e.remaining / max(1, total_rings)
                idx = int(progress * 14) + int(rng.integers(-1, 2))
                idx = max(0, min(15, idx))
                if idx not in cache:
                    cache[idx] = _pan(_synth_pluck(_scale_freq(root, mode, idx)), pan)
                clip = cache[idx]
            _place(pops_out, clip, e.t, pop_volume)
        elif e.kind == "bounce" and bounce_volume > 0:
            _place(bnc_out, bounce, e.t, bounce_volume)
    return pops_out, bnc_out


def kick_duck(dry: np.ndarray, depth: float = 0.6) -> np.ndarray:
    """Gain curve (per sample) that dips when the song's kick/bass hits."""
    low = ffmpeg_filter(dry, "lowpass=f=140:p=2,lowpass=f=140:p=2").mean(axis=1)
    win = int(0.02 * SR)
    pw = np.convolve(low * low, np.ones(win) / win, mode="same")
    env = np.sqrt(pw)
    ref = np.percentile(env, 95) or 1.0
    return (1.0 - depth * np.clip(env / ref, 0, 1)).astype(np.float32)


# ---------------------------------------------------------------- mastering
def _loudnorm_measure(audio: np.ndarray, I: float, TP: float, extra: str = "") -> dict:
    _, err = _ffmpeg(["-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                      "-af", f"loudnorm=I={I}:TP={TP}:LRA=11{extra}:print_format=json", "-f", "null", "-"],
                     audio.astype(np.float32).tobytes(), want_stderr=True)
    m = re.findall(r"\{[^{}]*\}", err, re.S)
    if not m:
        raise RuntimeError("loudnorm measurement failed")
    return json.loads(m[-1])


def master(audio: np.ndarray, target_lufs: float = -14.0, true_peak: float = -1.0, log=print) -> np.ndarray:
    """Two-pass EBU R128 loudness normalisation (linear gain when possible)."""
    if not len(audio) or np.abs(audio).max() < 1e-6:
        return audio
    m = _loudnorm_measure(audio, target_lufs, true_peak)
    af = (f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11:measured_I={m['input_i']}:"
          f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true")
    out = ffmpeg_filter(audio, af)
    chk = _loudnorm_measure(out, target_lufs, true_peak)
    log(f"Mastered: {float(chk['input_i']):.1f} LUFS integrated, {float(chk['input_tp']):.1f} dBTP true peak "
        f"(target {target_lufs:g} LUFS / {true_peak:g} dBTP)")
    return out


# --------------------------------------------------------------- soundtrack
def build_soundtrack(event_lists: list[list[Event]], length_s: float, total_rings: int, song: str | None,
                     song_start: float, song_volume: float, muffle_cutoff: float,
                     muffle_volume: float, hold: float, attack: float, release: float,
                     always_open_after: float | None, pop_volume: float, bounce_volume: float,
                     pop_sound: str | None, bounce_sound: str | None, fx_volume: float = 0.6,
                     finale_at: float | None = None, key: tuple[int, str] = (9, "minor"),
                     loudness: float | None = -14.0, log=print) -> np.ndarray:
    """event_lists: one list of events per ball (a race pans the balls apart)."""
    n = int(length_s * SR)
    mix = np.zeros((n, 2), np.float32)
    all_events = sorted((e for evs in event_lists for e in evs), key=lambda e: e.t)
    duck = np.ones(n, np.float32)

    if song:
        log(f"Loading song: {song} (from {song_start:.2f}s)")
        dry = _fit(load_audio(song, song_start, length_s + 0.5), n)
        if len(dry) and np.abs(dry).max() == 0:
            log("  warning: song decoded as silence")
        env = open_envelope(all_events, length_s, hold, attack, release)
        if always_open_after is not None and always_open_after < length_s:
            a = int(always_open_after / 0.001)
            ramp = np.clip((np.arange(len(env) - a) * 0.001) / max(release, 0.05), 0, 1)
            env[a:] = np.maximum(env[a:], ramp)
        log(f"Filter sweep: {muffle_cutoff:.0f} Hz (muffled) <-> 20 kHz (clear)")
        swept = sweep_filter(dry, env, muffle_cutoff)
        gain = _to_samples(muffle_volume + (1.0 - muffle_volume) * env, length_s)
        mix += swept * gain[:, None] * song_volume
        duck = kick_duck(dry)

    pop = load_audio(pop_sound, duration=2.0) if pop_sound else None
    bnc = load_audio(bounce_sound, duration=2.0) if bounce_sound else None
    k = len(event_lists)
    for i, evs in enumerate(event_lists):
        pan = 0.0 if k == 1 else -0.6 + 1.2 * i / (k - 1)
        vol = 1.0 if k == 1 else 0.75
        pops_t, bnc_t = build_sfx(evs, length_s, total_rings, pop_volume * vol, bounce_volume * vol, key,
                                  pop, bnc, pan=pan)
        mix += pops_t * (0.5 + 0.5 * duck)[:, None] + bnc_t * duck[:, None]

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
    if loudness is not None:
        mix = master(mix, loudness, -1.0, log=log)
    peak = float(np.abs(mix).max()) if len(mix) else 0.0
    if peak > 0.99:                       # safety only; mastering already limits true peak
        mix *= 0.99 / peak
    return mix


def write_wav(path: str | Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
