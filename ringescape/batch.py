"""Batch mode: render many variations in one go and log them to a manifest.

Each video gets a random (but reproducible) mix of song, theme, ball count,
ring count, title and optional features, so you can post them and see which
variations perform best. Everything goes in one folder with a manifest.csv
describing exactly what each file is.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

from . import cli
from .themes import THEMES

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".mp4", ".mov", ".webm", ".opus"}
FEATURES = {"near-miss": "--near-miss", "loop": "--loop", "hot-start": "--hot-start"}


def _list(s: str | None, cast=str) -> list:
    return [cast(x.strip()) for x in s.split(",") if x.strip()] if s else []


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="batch.py",
        description="Render many variations for testing what performs best. Anything after `--` is "
                    "passed to every generate.py run (e.g. -- --max-idle 2.5).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--songs", nargs="+", required=True, help="song files and/or folders of songs")
    p.add_argument("--count", type=int, default=10, help="how many videos to make")
    p.add_argument("--themes", default="all", help=f"comma list or 'all' ({', '.join(THEMES)}, or .json paths)")
    p.add_argument("--balls", default="1", help="comma list to pick from, e.g. 1,2,4")
    p.add_argument("--rings", default="1500", help="comma list to pick from, e.g. 1200,1500,1800")
    p.add_argument("--titles", default="auto",
                   help="'auto', 'none', or a .txt file with one title per line ({rings}/{balls} allowed)")
    p.add_argument("--always", default="", help=f"features on for every video: {', '.join(FEATURES)}")
    p.add_argument("--mix", default="near-miss,hot-start",
                   help="features switched on at random (50%%) per video, so you can compare")
    p.add_argument("--length", default="30-35", help="length range for every video")
    p.add_argument("--out-dir", default="batch_output", help="where to put the videos + manifest.csv")
    p.add_argument("--seed", type=int, default=1, help="change to get a completely different batch")
    p.add_argument("--preview", action="store_true", help="low-res quick renders")
    return p


def main(argv: list[str] | None = None) -> None:
    import sys
    argv = sys.argv[1:] if argv is None else argv
    extra: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    args = build_parser().parse_args(argv)

    songs: list[Path] = []
    for s in args.songs:
        p = Path(s)
        if p.is_dir():
            songs += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT)
        elif p.is_file():
            songs.append(p)
        else:
            raise SystemExit(f"Not found: {s}")
    if not songs:
        raise SystemExit("No songs found.")
    themes = list(THEMES) if args.themes == "all" else _list(args.themes)
    balls = _list(args.balls, int)
    rings = _list(args.rings, int)
    always = _list(args.always)
    mix = _list(args.mix)
    for f in always + mix:
        if f not in FEATURES:
            raise SystemExit(f"Unknown feature '{f}'. Choose from: {', '.join(FEATURES)}")
    titles: list[str] = []
    if args.titles not in ("auto", "none"):
        titles = [ln.strip() for ln in Path(args.titles).read_text(encoding="utf-8").splitlines() if ln.strip()]

    out_dir = Path(args.out_dir) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    fields = ["file", "status", "song", "song_start", "theme", "balls", "rings", "features", "title",
              "seed", "ball_seeds", "length", "first_break", "max_idle", "drop_time", "drop_hit",
              "lead_changes", "margin", "winner", "error"]
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fields).writeheader()

    # Spread songs evenly, then shuffle, so every song gets used.
    order = [songs[i % len(songs)] for i in range(args.count)]
    random.Random(args.seed).shuffle(order)
    t0 = time.time()
    ok = 0
    for i in range(args.count):
        rng = random.Random(args.seed * 100_003 + i)
        song = order[i]
        theme = rng.choice(themes)
        nb = rng.choice(balls)
        nr = rng.choice(rings)
        feats = list(always) + [f for f in mix if f not in always and rng.random() < 0.5]
        title = rng.choice(titles) if titles else args.titles
        name = f"{i + 1:02d}_{Path(theme).stem}_{nb}ball_{nr}r_{song.stem[:24]}"
        name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) + ".mp4"
        run = ["--song", str(song), "--theme", theme, "--balls", str(nb), "--rings", str(nr),
               "--length", args.length, "--seed", str(1 + i * 1000 + args.seed * 7),
               "-o", str(out_dir / name)]
        if "--song-start" not in extra:
            run += ["--song-start", "auto"]
        if title != "none":
            run += ["--title", title]
        run += [FEATURES[f] for f in feats]
        if args.preview:
            run.append("--preview")
        run += extra
        print(f"\n=== [{i + 1}/{args.count}] {name}")
        row = {"file": name, "song": song.name, "theme": theme, "balls": nb, "rings": nr,
               "features": "+".join(feats) or "-", "title": title}
        try:
            res = cli.main(run)
            ok += 1
            row.update(status="ok", song_start=res.get("song_start"), title=res.get("title", title),
                       seed=res.get("seed"), ball_seeds=" ".join(map(str, res.get("ball_seeds", []))),
                       length=res.get("length"), first_break=res.get("first_break", ""),
                       max_idle=res.get("max_idle", ""), drop_time=res.get("drop_time"),
                       drop_hit=res.get("drop_hit", ""), lead_changes=res.get("lead_changes", ""),
                       margin=res.get("margin", ""), winner=res.get("winner", ""))
        except SystemExit as e:
            row.update(status="failed", error=str(e))
            print(f"  FAILED: {e}")
        except Exception as e:  # keep the batch going; the error is logged in the manifest
            row.update(status="failed", error=f"{type(e).__name__}: {e}")
            print(f"  FAILED: {type(e).__name__}: {e}")
        with manifest.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fields).writerow(row)

    print(f"\nBatch done: {ok}/{args.count} videos in {time.time() - t0:.0f}s -> {out_dir.resolve()}")
    print(f"Manifest: {manifest.resolve()}")
