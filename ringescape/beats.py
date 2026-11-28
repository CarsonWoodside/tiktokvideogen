"""Beat tracking and drop detection, using only numpy.

* Onset envelope: spectral flux of a log-magnitude spectrogram.
* Tempo: autocorrelation of the onset envelope with a preference around 120 BPM.
* Beats: dynamic-programming beat tracker (Ellis, 2007), the same idea librosa uses.
* Drops: points where the loudness jumps up sharply compared with the seconds before.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audio import load_audio

BSR = 22050          # analysis sample rate
HOP = 256            # ~11.6 ms per onset frame
NFFT = 1024
ONSET_LAG = 0.032    # spectral flux fires ~this much before the audible hit (measured)


@dataclass
class SongInfo:
    start: float                       # song time (s) that video time 0 maps to
    bpm: float
    beats: list[float] = field(default_factory=list)       # video times
    drop: float | None = None          # video time
    song_beats: list[float] = field(default_factory=list)  # song times (whole track)
    drops: list[tuple[float, float]] = field(default_factory=list)  # (song time, strength dB)
    key_root: int = 9                  # pitch class 0=C .. 11=B (default A)
    key_mode: str = "minor"
    key_conf: float = 0.0


KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def detect_key(mono: np.ndarray) -> tuple[int, str, float]:
    """Estimate the song's key from a long-window chroma profile."""
    n, hop = 8192, 5512
    if len(mono) < n * 2:
        return 9, "minor", 0.0
    frames = np.lib.stride_tricks.sliding_window_view(mono, n)[::hop]
    win = np.hanning(n).astype(np.float32)
    mag = np.zeros(n // 2 + 1)
    for a in range(0, len(frames), 64):
        mag += np.abs(np.fft.rfft(frames[a:a + 64] * win, axis=1)).sum(axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / BSR)
    m = (freqs > 80) & (freqs < 2000)
    pc = np.round(69 + 12 * np.log2(freqs[m] / 440.0)).astype(int) % 12
    chroma = np.bincount(pc, weights=np.sqrt(mag[m]), minlength=12)
    best = (-2.0, 9, "minor")
    for root in range(12):
        for mode, prof in (("major", _MAJOR), ("minor", _MINOR)):
            r = float(np.corrcoef(chroma, np.roll(prof, root))[0, 1])
            if r > best[0]:
                best = (r, root, mode)
    return best[1], best[2], best[0]


def _spectrogram(mono: np.ndarray) -> np.ndarray:
    win = np.hanning(NFFT).astype(np.float32)
    n = 1 + (len(mono) - NFFT) // HOP
    if n <= 4:
        return np.zeros((0, NFFT // 2 + 1), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(mono, NFFT)[::HOP][:n]
    out = np.empty((n, NFFT // 2 + 1), np.float32)
    for a in range(0, n, 2048):                         # chunked to keep memory low
        out[a:a + 2048] = np.abs(np.fft.rfft(frames[a:a + 2048] * win, axis=1))
    return out


def _moving_avg(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    k = np.ones(n, np.float32) / n
    return np.convolve(x, k, mode="same")


def _bands(S: np.ndarray, n_bands: int = 40) -> np.ndarray:
    """Group FFT bins into log-spaced bands (like a mel spectrogram), so a kick
    drum counts as much as broadband hiss does."""
    freqs = np.fft.rfftfreq(NFFT, 1.0 / BSR)
    edges = np.geomspace(30.0, BSR / 2, n_bands + 1)
    idx = np.clip(np.searchsorted(edges, freqs) - 1, 0, n_bands - 1)
    P = S.astype(np.float64) ** 2
    out = np.zeros((len(S), n_bands))
    for bnd in range(n_bands):
        m = idx == bnd
        if m.any():
            out[:, bnd] = P[:, m].mean(axis=1)
    return np.sqrt(out)


def onset_envelope(S: np.ndarray) -> np.ndarray:
    B = _bands(S)
    logS = np.log1p(100.0 * B / (B.max() + 1e-9) * 100.0)
    flux = np.maximum(0.0, np.diff(logS, axis=0)).mean(axis=1)
    flux = np.concatenate([[0.0], flux])
    flux = flux - _moving_avg(flux, 0.4 * BSR / HOP)
    flux = np.maximum(flux, 0.0)
    sd = flux.std() or 1.0
    return (flux / sd).astype(np.float32)


def estimate_tempo(env: np.ndarray) -> float:
    fps = BSR / HOP
    n = len(env)
    f = np.fft.rfft(env - env.mean(), 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    bpms = np.arange(60.0, 200.0, 0.05)
    lags = fps * 60.0 / bpms
    vals = np.interp(lags, np.arange(n), ac)
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.9) ** 2)
    coarse = float(bpms[np.argmax(vals * prior)])
    # Refine to sub-frame precision: the true period also peaks at its
    # multiples, so score each candidate lag over several of them.
    lag0 = fps * 60.0 / coarse
    cands = np.arange(lag0 - 1.0, lag0 + 1.0, 0.005)
    ks = np.arange(1, 9)
    pts = cands[:, None] * ks[None, :]
    ok = pts < n - 1
    score = np.where(ok, np.interp(pts, np.arange(n), ac), 0).sum(axis=1)
    return float(fps * 60.0 / cands[np.argmax(score)])


def track_beats(env: np.ndarray, bpm: float, tightness: float = 400.0) -> np.ndarray:
    fps = BSR / HOP
    period = fps * 60.0 / bpm
    n = len(env)
    # Local score: onset envelope smoothed by a small window around each frame.
    w = max(1, int(period / 16))
    local = np.convolve(env, np.hanning(2 * w + 1), mode="same")
    score = local.copy()
    back = np.full(n, -1)
    lo_off, hi_off = int(round(2 * period)), int(round(period / 2))
    for t in range(n):
        lo, hi = max(0, t - lo_off), t - hi_off
        if hi <= lo:
            continue
        prev = np.arange(lo, hi)
        cand = score[prev] - tightness * np.log((t - prev) / period) ** 2
        k = int(np.argmax(cand))
        score[t] = local[t] + cand[k]
        back[t] = prev[k]
    # Backtrack from the best frame in the last period.
    tail = max(0, n - int(period))
    t = tail + int(np.argmax(score[tail:])) if n else 0
    beats = []
    while t >= 0 and n:
        beats.append(t)
        t = back[t]
    beats = np.array(beats[::-1], float)
    # Drop weak beats at the very start/end (silence).
    if len(beats):
        thr = 0.15 * np.median(local[beats.astype(int)]) if len(beats) else 0
        keep = local[beats.astype(int)] > thr
        idx = np.nonzero(keep)[0]
        if len(idx):
            beats = beats[idx[0]: idx[-1] + 1]
    return beats / fps + ONSET_LAG


def find_drops(S: np.ndarray) -> list[tuple[float, float]]:
    """(song time, strength in dB) of likely drops, strongest first."""
    fps = BSR / HOP
    energy = (S ** 2).sum(axis=1) + 1e-9
    step = int(fps * 0.1)                       # ~0.1 s blocks
    block_dt = step / fps
    nb = len(energy) // step
    if nb < 120:
        return []
    blocks = 10 * np.log10(energy[: nb * step].reshape(nb, step).mean(axis=1))
    blocks = _moving_avg(blocks, 5)
    before, after = int(6 / block_dt), int(3 / block_dt)   # 6 s before vs 3 s after
    nov = np.full(nb, -np.inf)
    for i in range(before, nb - after):
        nov[i] = blocks[i:i + after].mean() - blocks[i - before:i].mean()
    out = []
    order = np.argsort(nov)[::-1]
    taken = []
    for i in order:
        if not np.isfinite(nov[i]) or nov[i] < 3.0:
            break
        if all(abs(i - j) * block_dt > 8 for j in taken):  # at least 8 s apart
            taken.append(i)
            out.append((i * block_dt, float(nov[i])))
        if len(out) >= 8:
            break
    return out


def analyse_song(path: str, song_start: float | str, video_max: float, drop: str,
                 drop_at: float, log=print) -> SongInfo:
    """Work out where the song starts, the beat grid and the drop, in video time.

    song_start: seconds, or "auto" (start so the strongest drop lands at `drop_at`).
    drop: "auto", "none", or a song time in seconds.
    """
    mono = load_audio(path, sr=BSR, channels=1)[:, 0]
    S = _spectrogram(mono)
    if len(S) < 50:
        raise SystemExit(f"Song {path} is too short to analyse")
    env = onset_envelope(S)
    bpm = estimate_tempo(env)
    song_beats = track_beats(env, bpm)
    drops = find_drops(S)
    key_root, key_mode, key_conf = detect_key(mono)
    log(f"  key ~{KEY_NAMES[key_root]} {key_mode} (confidence {key_conf:.2f})")
    log(f"  tempo ~{bpm:.0f} BPM, {len(song_beats)} beats, "
        f"{len(drops)} drop(s) found" + (f" (strongest at {drops[0][0]:.1f}s)" if drops else ""))

    if song_start == "auto":
        if drop not in ("auto", "none"):
            target = float(drop)
        else:
            usable = [d for d in drops if d[0] >= drop_at]
            target = max(usable, key=lambda d: d[1])[0] if usable else (drops[0][0] if drops else drop_at)
        start = max(0.0, target - drop_at)
    else:
        start = float(song_start)

    # Snap the start onto a beat so video time 0 is a beat.
    if len(song_beats):
        k = int(np.argmin(np.abs(song_beats - start)))
        if abs(song_beats[k] - start) < 0.6:
            start = float(song_beats[k])

    beats = [float(b - start) for b in song_beats if 0 <= b - start <= video_max + 1]
    info = SongInfo(start=start, bpm=bpm, beats=beats, song_beats=song_beats.tolist(), drops=drops,
                    key_root=key_root, key_mode=key_mode, key_conf=key_conf)

    if drop == "none":
        return info
    if drop == "auto":
        cands = [(t - start, s) for t, s in drops if 3.0 <= t - start <= video_max - 7.0]
        if cands:
            info.drop = max(cands, key=lambda c: c[1])[0]
    else:
        info.drop = float(drop) - start
    if info.drop is not None and beats:
        info.drop = min(beats, key=lambda b: abs(b - info.drop))
    return info
