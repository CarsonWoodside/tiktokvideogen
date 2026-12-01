"""Command-line entry point: analyse song -> pick seed(s) -> render -> audio -> mux."""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from .search import analyse, best_race, best_single
from .sim import PHYSICS_HZ, SimConfig, Simulation
from .themes import THEMES, load_theme

AUTO_TITLES_1 = [
    "Can it escape {rings} rings?",
    "1 ball vs {rings} rings",
    "Will it break all {rings}?",
    "Wait for the drop...",
    "{rings} rings. One ball. Go.",
    "This ball will NOT give up",
]
AUTO_TITLES_N = [
    "Which color escapes first?",
    "Pick a color before it starts",
    "{balls} balls, {rings} rings, 1 winner",
    "Comment your color",
    "Who breaks out first?",
]


def build_parser() -> argparse.ArgumentParser:
    d = SimConfig()
    p = argparse.ArgumentParser(
        prog="generate.py",
        description="Render a 'ball breaks out of thousands of rings' video with any song.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("basics")
    g.add_argument("-s", "--song", help="audio or video file to use as the soundtrack (mp3, wav, m4a, mp4, ...)")
    g.add_argument("-o", "--output", help="output .mp4 path (default: output/ringescape_<theme>_<seed>.mp4)")
    g.add_argument("-t", "--theme", default="midnight",
                   help=f"built-in theme ({', '.join(THEMES)}) or path to a theme .json")
    g.add_argument("--title", help="hook text at the top; 'auto' picks one; {rings}/{balls} are filled in; "
                                   "\\n = line break")
    g.add_argument("--font", help="path to a .ttf/.otf font for all text")
    g.add_argument("--preview", action="store_true", help="quick low-res render (540x960 @ 30fps)")

    g = p.add_argument_group("race")
    g.add_argument("--balls", type=int, default=1, choices=[1, 2, 3, 4],
                   help="number of balls racing (each gets its own panel; same rings for fairness)")
    g.add_argument("--names", help="comma-separated racer names (default RED,BLUE,GREEN,YELLOW)")

    g = p.add_argument_group("tension / hook / ending")
    g.add_argument("--near-miss", action="store_true",
                   help="ball sometimes clips the very edge of a gap, and stalls for a moment near the end")
    g.add_argument("--near-miss-chance", type=float, default=d.near_miss_chance,
                   help="how often a quiet bounce is turned into a near miss (0-1)")
    g.add_argument("--stall-at", type=int, default=7,
                   help="with --near-miss: rings left when the ball gets stuck for a tense moment (0 = off)")
    g.add_argument("--hot-start", action="store_true", help="first frame is already mid-breakthrough")
    g.add_argument("--loop", action="store_true",
                   help="end by rebuilding the rings so the last frame flows into the first (seamless loop)")
    g.add_argument("--loop-seconds", type=float, default=1.0, help="length of the loop rebuild")
    g.add_argument("--no-finale", action="store_true",
                   help="no flash / shockwave / explosion / 'ESCAPED!' banner at the end")

    g = p.add_argument_group("length / randomness")
    g.add_argument("--rings", type=int, default=d.rings, help="number of rings (the starting count)")
    g.add_argument("--seed", type=int, help="render exactly this seed (skips the search unless "
                                            "--length/--fit-song/--target-seconds is given)")
    g.add_argument("--length", help="wanted video length range in seconds for the seed search (default 30-35)")
    g.add_argument("--target-seconds", type=float, help="shortcut for --length S-1 to S+1")
    g.add_argument("--fit-song", action="store_true", help="end the video just before the song runs out")
    g.add_argument("--max-length", type=float, default=35.0, help="HARD cap on video length (seconds)")
    g.add_argument("--max-idle", type=float, default=d.max_idle,
                   help="HARD rule: never go longer than this without breaking a ring")
    g.add_argument("--first-break", type=float, default=d.first_break_by,
                   help="HARD rule: the first ring breaks within this many seconds")
    g.add_argument("--no-director", action="store_true",
                   help="turn off the rules, beat sync and tension (pure random physics)")
    g.add_argument("--search-tries", type=int, default=300, help="how many runs the search simulates")
    g.add_argument("--end-hold", type=float, default=d.end_hold, help="seconds to keep going after the last ring")

    g = p.add_argument_group("music sync")
    g.add_argument("--song-start", default="0",
                   help="seconds into the song to start, or 'auto' = start so the song's drop lands at --drop-at")
    g.add_argument("--drop", default="auto",
                   help="'auto' (detect), 'none', or the drop's time in the SONG (seconds)")
    g.add_argument("--drop-at", type=float,
                   help="with --song-start auto: where in the VIDEO the drop should land (default ~55%% in)")
    g.add_argument("--drop-length", type=float,
                   help="seconds the ball keeps breaking through (song at normal sound) after the drop "
                        "before it gets trapped again (default: about 1.2, plus however far the gap goes)")
    g.add_argument("--no-beat-sync", action="store_true", help="don't line breakthroughs up with the beat")
    g.add_argument("--fx-volume", type=float, default=0.6, help="volume of the drop / finale booms (0 = off)")

    g = p.add_argument_group("physics")
    g.add_argument("--ball-speed", type=float, default=d.ball_speed, help="screen widths per second")
    g.add_argument("--ball-size", type=float, default=d.ball_radius, help="ball radius in screen widths")
    g.add_argument("--gravity", type=float, default=d.gravity, help="downward pull; 0 = none")
    g.add_argument("--pop-rate", type=float, default=d.pop_rate, help="rings broken per second while breaking")
    g.add_argument("--gap-width", type=float, default=d.gap_width_deg, help="gap size in each ring, degrees")
    g.add_argument("--gaps-per-ring", type=int, default=d.gaps_per_ring)
    g.add_argument("--strand-max", type=int, default=d.segment_max, help="longest spiral strand in rings")
    g.add_argument("--twist", type=float, default=d.twist_max_deg, help="max curl of each strand, deg/ring")
    g.add_argument("--spin-speed", type=float, default=d.spin_speed, help="ring rotation speed, rad/s")
    g.add_argument("--swirl", type=float, default=d.swirl_amount, help="strength of the spiral twisting")
    g.add_argument("--inner-radius", type=float, default=d.inner_radius, help="inner circle radius")
    g.add_argument("--ring-spacing", type=float, default=d.ring_spacing, help="gap between rings")

    g = p.add_argument_group("audio")
    g.add_argument("--song-volume", type=float, default=1.0)
    g.add_argument("--muffle-cutoff", type=float, default=750.0,
                   help="filter cutoff (Hz) while the ball is just bouncing; lower = more muffled")
    g.add_argument("--loudness", default="-14",
                   help="master to this many LUFS (TikTok/Reels/Shorts use -14), or 'off'")
    g.add_argument("--muffle-volume", type=float, default=0.9)
    g.add_argument("--open-hold", type=float, default=0.15, help="seconds the song stays clear after a break")
    g.add_argument("--attack", type=float, default=0.02)
    g.add_argument("--release", type=float, default=0.15)
    g.add_argument("--pop-volume", type=float, default=0.10, help="ring-break blips (0 = off)")
    g.add_argument("--bounce-volume", type=float, default=0.30, help="bounce thuds (0 = off)")
    g.add_argument("--pop-sound", help="audio file to use as the ring-break sound")
    g.add_argument("--bounce-sound", help="audio file to use as the bounce sound")
    g.add_argument("--no-sfx", action="store_true", help="music only (no pops, thuds or booms)")

    g = p.add_argument_group("video")
    g.add_argument("--width", type=int, default=1080)
    g.add_argument("--height", type=int, default=1920)
    g.add_argument("--fps", type=int, default=60, help=f"must divide {PHYSICS_HZ}")
    g.add_argument("--crf", type=int, default=16, help="x264 quality (lower = better)")
    g.add_argument("--renderer", choices=["gpu", "cpu"], default="gpu",
                   help="gpu = shader renderer (sharp, fast); cpu = original pygame renderer")
    g.add_argument("--hq", action="store_true", help="2x supersampling (GPU): even smoother edges and sparks")
    g.add_argument("--sharpen", action="store_true", help="gentle sharpen before encoding (helps after upload)")
    g.add_argument("--safe-area", action="store_true",
                   help="debug: shade TikTok's UI areas (top tabs, right buttons, bottom caption)")
    g.add_argument("--keep-temp", action="store_true")
    return p


def probe_duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise SystemExit(f"Could not read the duration of {path!r}: {out.stderr.strip()}")


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"'{tool}' was not found on PATH. Install FFmpeg first (see README).")
    if args.song and not Path(args.song).is_file():
        raise SystemExit(f"Song not found: {args.song}")
    if args.preview:
        args.width, args.height, args.fps = 540, 960, 30
    if PHYSICS_HZ % args.fps:
        raise SystemExit(f"--fps must divide {PHYSICS_HZ} (try 24, 30, 40, 48, 60, 80 or 120)")
    args.width -= args.width % 2
    args.height -= args.height % 2
    if args.song_start != "auto":
        try:
            float(args.song_start)
        except ValueError:
            raise SystemExit("--song-start must be a number of seconds or 'auto'")

    if args.drop_length is not None and not 0.3 <= args.drop_length <= args.max_length:
        raise SystemExit(f"--drop-length must be between 0.3 and {args.max_length:g} seconds")

    from . import audio

    theme = load_theme(args.theme)
    d = SimConfig()
    cfg = SimConfig(
        rings=args.rings, seed=args.seed or 1, end_hold=args.end_hold,
        ball_speed=args.ball_speed, ball_radius=args.ball_size, gravity=args.gravity,
        pop_rate=args.pop_rate, gap_width_deg=args.gap_width, gaps_per_ring=max(1, args.gaps_per_ring),
        spin_speed=args.spin_speed, swirl_amount=args.swirl,
        segment_max=max(d.segment_min, args.strand_max), twist_max_deg=args.twist,
        twist_min_deg=min(d.twist_min_deg, args.twist), inner_radius=args.inner_radius,
        ring_spacing=args.ring_spacing)

    max_len = args.max_length
    tail = args.end_hold + (args.loop_seconds if args.loop else 0.0)

    # ------------------------------------------------------------ song sync
    song_start = 0.0 if args.song_start == "auto" else float(args.song_start)
    beats, drop_time = (), None
    key = (9, "minor")
    if args.song:
        from .beats import analyse_song
        print("Analysing song (tempo, beats, drop)...")
        drop_at = args.drop_at if args.drop_at is not None else round(max_len * 0.55, 1)
        if args.drop_at is None and args.drop_length is not None:
            # Make room for a long drop, plus a few trapped seconds and the finish after it.
            drop_at = max(4.0, min(drop_at, max_len - tail - 0.6 - args.drop_length - 5.0))
        info = analyse_song(args.song, args.song_start, max_len, args.drop, drop_at)
        song_start = info.start
        key = (info.key_root, info.key_mode)
        if args.song_start == "auto":
            print(f"  starting the song at {song_start:.2f}s")
        if not args.no_beat_sync:
            beats = tuple(info.beats)
            drop_time = info.drop
            if drop_time is not None:
                print(f"  drop lands at {drop_time:.2f}s into the video "
                      f"({drop_time + song_start:.2f}s in the song)")
            else:
                print("  no drop inside the video window (use --drop SECONDS or --song-start auto)")

    # ---------------------------------------------------------- length rules
    explicit_range = args.fit_song or args.target_seconds is not None or args.length is not None
    if args.fit_song:
        if not args.song:
            raise SystemExit("--fit-song needs --song")
        avail = probe_duration(args.song) - song_start
        if avail <= tail + 1:
            raise SystemExit("The song is too short after the start point")
        print(f"Song has {avail:.1f}s available after the start point.")
        max_len = min(max_len, avail)
        lo, hi = max(1.0, max_len - 5.0), max_len
    elif args.target_seconds is not None:
        lo, hi = args.target_seconds - 1.0, args.target_seconds + 1.0
    else:
        try:
            lo, hi = sorted(float(x) for x in (args.length or "30-35").split("-"))
        except ValueError:
            raise SystemExit(f"--length should look like 30-35, not {args.length!r}")
    if hi > max_len:
        print(f"Note: capping the length range at --max-length {max_len:g}s.")
        hi = max_len
        lo = min(lo, hi - 5.0)

    fastest = args.rings / args.pop_rate
    deadline = max_len - tail - 0.6
    if args.drop_length is not None:
        if drop_time is None or args.no_director:
            print("Note: --drop-length does nothing without a drop (set one with --drop SECONDS).")
        elif drop_time + args.drop_length > deadline - 2.0:
            print("Note: that --drop-length runs into the end of the video, so the drop may be cut short. "
                  "Use a shorter one, or an earlier --drop-at with --song-start auto.")
    if deadline < fastest * 0.5:
        raise SystemExit(f"{args.rings} rings can't break in a {max_len:g}s video; lower --rings "
                         f"or raise --max-length / --pop-rate.")
    if deadline < fastest:
        print(f"Note: {args.rings} rings need ~{fastest:.0f}s at {args.pop_rate:g}/s; they'll break faster "
              f"than normal to fit. Fewer --rings would look more natural.")
    director = not args.no_director
    cfg = replace(cfg, director=director, max_idle=args.max_idle, first_break_by=args.first_break,
                  deadline=deadline if director else None, max_seconds=max_len - (tail - args.end_hold),
                  beats=beats if director else (), drop_time=drop_time if director else None,
                  drop_length=args.drop_length,
                  near_miss=args.near_miss and director,
                  stall_at=args.stall_at if (args.near_miss and director) else 0,
                  hot_start=args.hot_start)
    if not director:
        print("Director off: length/idle/first-break rules, beat sync and tension are NOT applied.")

    # ----------------------------------------------------------------- seeds
    n = args.balls
    names = [x.strip().upper() for x in args.names.split(",")] if args.names else []
    from .video import RACERS
    names = (names + [nm for nm, _ in RACERS])[:n] if n > 1 else ["BALL"]
    colors = [c for _, c in RACERS][:n]
    if args.seed is None or explicit_range:
        what = "race" if n > 1 else "video"
        print(f"Searching for the most engaging {lo:.0f}-{hi:.0f}s {what}...")
        if n == 1:
            cfgs, found = best_single(cfg, lo, hi, args.search_tries, tail, start_seed=args.seed or 1)
        else:
            cfgs, found = best_race(cfg, n, lo, hi, args.search_tries, tail, start_seed=args.seed or 1)
    else:
        cfgs = [cfg] if n == 1 else [replace(cfg, ball_seed=b) for b in range(1, n + 1)]
        found = {"seed": cfg.seed}

    title = args.title
    if title == "auto":
        pool = AUTO_TITLES_1 if n == 1 else AUTO_TITLES_N
        if drop_time is None:
            pool = [x for x in pool if "drop" not in x.lower()]
        title = random.Random(cfgs[0].seed).choice(pool)
    if title:
        title = title.replace("{rings}", str(args.rings)).replace("{balls}", str(n))

    stem = f"ringescape_{Path(args.theme).stem}_{cfgs[0].seed}" + (f"_{n}balls" if n > 1 else "")
    out = Path(args.output) if args.output else Path("output") / f"{stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".tmp_{out.stem}"
    tmp.mkdir(exist_ok=True)
    video_tmp, wav_tmp = tmp / "video.mp4", tmp / "audio.wav"

    # ---------------------------------------------------------------- render
    sims = [Simulation(c) for c in cfgs]
    finale = not args.no_finale
    comp = None
    if args.renderer == "gpu":
        try:
            from .gpu import GpuCompositor
            comp = GpuCompositor(sims, theme, args.width, args.height, args.font, title, names, colors, finale,
                                 ss=2 if args.hq else 1, safe_area=args.safe_area)
        except Exception as e:      # no usable GPU / driver: fall back rather than fail
            print(f"GPU renderer unavailable ({type(e).__name__}: {e}); using the CPU renderer.")
            sims = [Simulation(c) for c in cfgs]
    if comp is None:
        from .video import Compositor
        comp = Compositor(sims, theme, args.width, args.height, args.font, title, names, colors, finale)
    kind = "GPU" + (" 2x supersampled" if args.hq and args.renderer == "gpu" else "")         if type(comp).__name__ == "GpuCompositor" else "CPU"
    print(f"Rendering {args.width}x{args.height} @ {args.fps}fps ({kind}), {n} ball(s), {args.rings} rings -> {out}")
    # Encoding tuned to survive TikTok's re-encode: slow preset, animation tune,
    # adaptive quant that protects flat gradients, explicit BT.709 colour.
    vf = "scale=out_color_matrix=bt709:out_range=tv"
    if args.sharpen:
        vf = "unsharp=5:5:0.5:5:5:0.0," + vf
    enc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{args.width}x{args.height}", "-r", str(args.fps),
         "-i", "-", "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-tune", "animation",
         "-crf", str(args.crf), "-x264-params", "aq-mode=3:aq-strength=0.9",
         "-maxrate", "30M", "-bufsize", "60M", "-pix_fmt", "yuv420p",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         str(video_tmp)],
        stdin=subprocess.PIPE)
    dt = 1.0 / args.fps
    frames = 0
    t0 = time.time()
    hard_stop = cfgs[0].max_seconds
    try:
        while True:
            t = frames * dt
            comp.draw(t)
            enc.stdin.write(comp.frame_bytes())
            frames += 1
            if frames % args.fps == 0:
                el = time.time() - t0
                left = " / ".join(str(s.remaining) for s in sims)
                print(f"\r  {frames / args.fps:5.0f}s rendered | rings left {left:>12} | "
                      f"{frames / el:4.1f} frames/s", end="", flush=True)
            w = comp.winner
            if w is not None and (t + dt) >= sims[w].finished_at + args.end_hold - 1e-9:
                break
            if t + dt >= hard_stop:
                break
            evs = [s.advance(dt) for s in sims]
            comp.update(evs, dt, (frames) * dt)
        if args.loop:
            # Rebuild: fresh copies of the starting state sweep back in, so the
            # final frame matches frame 1 and the video loops seamlessly.
            fresh_sims = [Simulation(c) for c in cfgs]
            k = max(2, round(args.loop_seconds * args.fps))
            for j in range(1, k):
                comp.draw_outro(j / k, fresh_sims)
                enc.stdin.write(comp.frame_bytes())
                frames += 1
    finally:
        enc.stdin.close()
        enc.wait()
    print()
    if enc.returncode != 0:
        raise SystemExit("ffmpeg video encoding failed")
    length = frames / args.fps

    w = comp.winner
    found = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in found.items()}
    result = {"output": str(out.resolve()), "balls": n,
              "rings": args.rings, "theme": args.theme, "title": title or "", "song": args.song or "",
              "song_start": round(song_start, 2),
              "drop_time": round(drop_time, 2) if drop_time is not None else None, **found,
              "length": round(length, 2)}
    if w is None:
        print(f"Warning: nobody finished before the {hard_stop:g}s cap.")
    else:
        fin = sims[w].finished_at
        print(f"{'Winner ' + names[w] + ' ' if n > 1 else ''}broke the last ring at {fin:.1f}s; "
              f"video is {length:.1f}s long.")
        result["winner"] = names[w] if n > 1 else ""
    for i, sim in enumerate(sims):
        st = analyse(sim, tail)
        pops_in = [e.t for e in sim.events if e.kind == "pop" and e.t <= length]
        idles = [b - a for a, b in zip([0.0] + pops_in, pops_in)] or [length]
        end_t = sim.finished_at if sim.finished_at is not None else length - tail
        if pops_in and sim.finished_at is None:
            idles.append(max(0.0, end_t - pops_in[-1]))
        worst = max(idles)
        tag = f"{names[i]}: " if n > 1 else ""
        print(f"Check {tag}first break {st.first_pop:.2f}s (limit {cfgs[i].first_break_by:g}s), "
              f"longest idle {worst:.2f}s (limit {cfgs[i].max_idle:g}s), "
              f"near misses {sim.near_misses}, drop {'HIT' if st.drop_hit else ('missed' if st.drop_planned else '-')}"
              + (f", held {sim.drop_ended - sim.drop_started:.2f}s (asked {args.drop_length:g}s)"
                 if args.drop_length is not None and sim.drop_ended is not None else ""))
        if director and (st.first_pop > cfgs[i].first_break_by or worst > cfgs[i].max_idle):
            print("WARNING: a rule above was broken -- please report the seed and settings.")
    print(f"Check length {length:.1f}s (limit {args.max_length if not args.fit_song else max_len:.1f}s)")

    # ----------------------------------------------------------------- audio
    if args.song:
        avail = probe_duration(args.song) - song_start
        if avail < length:
            print(f"Warning: only {avail:.1f}s of song after the start point; the end will be quiet.")
    fin = sims[w].finished_at if w is not None else None
    soundtrack = audio.build_soundtrack(
        [s.events for s in sims], length, args.rings, song=args.song, song_start=song_start,
        song_volume=args.song_volume, muffle_cutoff=args.muffle_cutoff, muffle_volume=args.muffle_volume,
        hold=args.open_hold, attack=args.attack, release=args.release, always_open_after=fin,
        pop_volume=0 if args.no_sfx else args.pop_volume,
        bounce_volume=0 if args.no_sfx else args.bounce_volume,
        pop_sound=args.pop_sound, bounce_sound=args.bounce_sound,
        fx_volume=0 if args.no_sfx else args.fx_volume, finale_at=fin if finale else None,
        key=key, loudness=None if str(args.loudness).lower() == "off" else float(args.loudness))
    audio.write_wav(wav_tmp, soundtrack)

    print("Muxing...")
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_tmp),
                        "-i", str(wav_tmp), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-shortest", "-movflags", "+faststart", str(out)])
    if r.returncode != 0:
        raise SystemExit("ffmpeg mux failed")
    if not args.keep_temp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"Done in {time.time() - t0:.0f}s: {out.resolve()}")
    return result


if __name__ == "__main__":
    main()
    sys.exit(0)
