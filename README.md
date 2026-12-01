# Ring Escape (GeneratorNew): beat-synced, races, batch

This is the upgraded version of `..\Generator`. It makes the same "ball breaks out of thousands of rings" videos, with these additions:

| Feature | How to use it | Default |
|---|---|---|
| **Beat sync:** breakthroughs start on the beat of the song | automatic when you give `--song` | on (`--no-beat-sync` to turn off) |
| **Drop moment:** a quiet build-up, then the biggest burst lands exactly on the drop, with a boom and a flash | automatic; `--drop SECONDS` to set it by hand | on, if a drop is found |
| **Auto song start:** starts the song so its drop lands about halfway through the video | `--song-start auto` | off (starts at 0) |
| **Races:** 2–4 balls on the same rings, with "LEADING" labels and a "RED WINS!" banner | `--balls 2` (or 3, 4) | 1 ball |
| **Near misses and a stall:** the ball clips the very edge of gaps, and gets stuck at 7 rings left for about 2.5s | `--near-miss` (`--stall-at N`) | off |
| **Hot start:** the first frame is already mid-breakthrough | `--hot-start` | off |
| **Seamless loop:** the rings rebuild at the end so the last frame flows into the first | `--loop` | off |
| **Finale:** flash, shockwave, explosion and an "ESCAPED!" banner | automatic | on (`--no-finale` to turn off) |
| **Auto hook titles** | `--title auto` | none |
| **Batch mode:** many variations at once, with a manifest | `batch.py` | |

**Rendering and sound (new):**
- **GPU renderer** (default): every ring and gap edge is computed exactly in a shader, so it's perfectly smooth with no jagged edges or shimmer, and about 2× faster. It adds:
  - real bloom, film grain, and chromatic aberration on the drop and finale
  - motion blur and a ribbon trail on the ball
  - squash and stretch on bounce, plus impact ripples
  - rings that shatter into fragments
  - a camera shake and zoom punch
  - the bundled **Anton** font (OFL licence)

  `--hq` adds 2× supersampling. `--renderer cpu` falls back to the original pygame renderer, and that happens automatically if no GPU is available.
- **TikTok-safe layout:** text stays clear of the top tabs, the right-hand button column and the bottom caption. `--safe-area` shades those areas so you can check.
- **Upload-proof encoding:**
  - x264 `slow` preset with `animation` tune, CRF 16 and adaptive quantisation
  - BT.709 colour tags
  - optional `--sharpen`
- **Real filter sweep:** the song's cutoff glides from about 750Hz up to 20kHz as breakthroughs start, and back down after. It's two cascaded biquads retuned every 5ms, rather than a blend of two copies.
- **Sound effects in the song's key:** the key is detected (5 of 5 correct on test songs). Ring-break plucks climb that key's scale as the rings run out, and bounce thuds duck under the song's kick drum.
- **Mastered loudness:** a two-pass EBU R128 pass to **−14 LUFS / −1 dBTP**, the level TikTok, Reels and Shorts normalise to. Change it with `--loudness`, or turn it off with `--loudness off`.

The **hard rules** from before still apply to every video and every ball:
- never longer than `--max-length` (35s)
- the first ring breaks within `--first-break` (1s)
- never more than `--max-idle` (3s) without breaking a ring

Every render ends with `Check:` lines that prove this for each ball.

---

## 1. Setup (one time)

```powershell
cd C:\Users\carsonlocal\documents\TikTok\GeneratorNew
python -m venv .venv                                     # already done here
.venv\Scripts\python -m pip install -r requirements.txt
```

FFmpeg must be on PATH (`winget install Gyan.FFmpeg`); it's already installed on this PC. The GPU renderer needs an OpenGL 3.3 graphics driver, which any recent NVIDIA, AMD or Intel GPU has; without one it falls back to the CPU renderer.

## 2. Single videos

```powershell
# Simplest: beat sync and drop detection happen automatically
.venv\Scripts\python generate.py --song song.mp3

# The works: song starts so the drop hits mid-video, near misses, hot start, seamless loop
.venv\Scripts\python generate.py --song song.mp3 --song-start auto --near-miss --hot-start --loop --title auto -t ember

# Race: 2 balls, viewers pick a colour
.venv\Scripts\python generate.py --song song.mp3 --balls 2 --title "Pick a color before it starts" --near-miss

# 4-ball race, custom names
.venv\Scripts\python generate.py --song song.mp3 --balls 4 --names "RED,BLUE,GREEN,GOLD" -t neon
```

**Preview first** with `--preview` (540×960, 30fps, about 4× faster). The search is deterministic, so running the same command without `--preview` gives the same video at full quality.

The output goes to `output\`, or wherever `-o` points. A full-quality 30–35s video takes about 1 minute for 1 ball and about 2 minutes for a race.

### What it prints
```
Analysing song (tempo, beats, drop)...
  tempo ~128 BPM, 128 beats, 1 drop(s) found (strongest at 38.1s)
  starting the song at 19.00s
  drop lands at 19.21s into the video (38.22s in the song)
Searching for the most engaging 30-35s race...
-> layout seed 3, ball seeds [1, 2]: 30.7s video, 6 lead change(s), runner-up 14 ring(s) short
...
Check RED: first break 0.47s (limit 1s), longest idle 1.50s (limit 3s), near misses 3, drop HIT
Check BLUE: first break 0.47s (limit 1s), longest idle 1.60s (limit 3s), near misses 6, drop HIT
Check length 30.7s (limit 35.0s)
```

## 3. Batch mode (find out what works)

```powershell
# 10 videos from a folder of songs, random themes, solo videos and 2-ball races mixed
.venv\Scripts\python batch.py --songs C:\path\to\songs --count 10 --balls 1,2

# Try different ring counts, always use near misses, randomly mix loop and hot start
.venv\Scripts\python batch.py --songs songs --count 20 --rings 1200,1500,1800 --always near-miss --mix loop,hot-start

# Your own titles (one per line in a .txt; {rings} and {balls} are filled in)
.venv\Scripts\python batch.py --songs songs --count 10 --titles my_titles.txt

# Pass any generate.py option to every video after `--`
.venv\Scripts\python batch.py --songs songs --count 5 -- --max-idle 2.5 --fx-volume 0.8
```

Each batch goes in `batch_output\<date_time>\` with a **`manifest.csv`**. For every video it records:
- the file name, song and song start
- theme, number of balls, rings, features and title
- seed(s), length, first break and longest idle
- drop time and whether the drop was hit
- for races: lead changes, the winning margin and the winner

After posting, add your views and retention numbers to that sheet to see which variations win.

| Batch option | Default | |
|---|---|---|
| `--songs` | (required) | song files and/or folders |
| `--count` | 10 | number of videos |
| `--themes` | all | comma list of themes (see [Themes](#themes)) |
| `--balls` | 1 | picks from this list, e.g. `1,2,4` |
| `--rings` | 1500 | picks from this list |
| `--titles` | auto | `auto`, `none`, or a `.txt` file |
| `--always` | | features on for every video: `near-miss`, `loop`, `hot-start` |
| `--mix` | near-miss,hot-start | features switched on at random for half the videos, so you can compare |
| `--length` | 30-35 | |
| `--seed` | 1 | change it for a completely different batch |
| `--preview` | | quick low-res batch |

## 4. How the music sync works

1. **Analysis** (`ringescape/beats.py`, numpy only):
   - **Tempo:** from the autocorrelation of an onset envelope (spectral flux on log-spaced bands), refined to a fraction of a beat.
   - **Beats:** a dynamic-programming beat tracker; on a 128 BPM test track every beat was within 8ms.
   - **Drops:** found where the loudness jumps sharply compared with the 6 seconds before.
2. **Start point:** the song's start is snapped to a beat, so video time 0 is a beat. With `--song-start auto`, it's chosen so the strongest drop lands at `--drop-at` (default about 55% of `--max-length`).
3. **The director** (`ringescape/sim.py`) plans every bounce. It never pauses the ball:
   - On each bounce it picks the angle **and** nudges the ball's speed slightly (at most −15% to +20%), so the ball arrives at a gap exactly on a beat. Planned on-beat landings arrive within about 2ms of the beat.
   - If the natural bounce would break through off the beat, it steers onto solid ring instead, and a later bounce gets lined up on a beat.
   - About 1.8s before the drop it goes quiet: the ball bounces and the song stays muffled.
   - It times a bounce to hit the wall exactly on the drop. The ball then smashes through rings at 1.7× speed for 1.2s (`drop_power`): about 170–210 rings, with a boom, a flash and a shockwave.
   - The rules always come first: if the idle limit is about to be broken, it breaks through even off the beat.

Tested over 240 runs (60 seeds × 4 setups): the drop was hit on 100% of runs. About 86–89% of breakthroughs start on the beat (about 70% with `--gravity`, because curved paths can't be re-timed). Most of the rest are the instant re-contact just after a burst ends, which reads as part of the same burst. The stall at 7 rings lasts about 2.6s on median. No run broke a hard rule, and no run paused the ball.

## 5. All options

Run `.venv\Scripts\python generate.py --help` and `.venv\Scripts\python batch.py --help` for everything. The physics, theme and audio options are the same as in `..\Generator` (see its README), plus:

| Option | Default | |
|---|---|---|
| `--balls N` | 1 | 1–4 racers. They share the same ring layout, so the race is fair. |
| `--names A,B,...` | RED,BLUE,GREEN,YELLOW | |
| `--near-miss` | off | edge-clipping bounces, plus the stall near the end |
| `--near-miss-chance` | 0.45 | how often a quiet bounce becomes a near miss |
| `--stall-at N` | 7 | rings left when the stall happens (`0` = no stall) |
| `--hot-start` | off | |
| `--loop` / `--loop-seconds` | off / 1.0 | |
| `--no-finale` | | |
| `--title auto` | | picks a hook. Drop-themed titles are only used when a drop is found. |
| `--song-start auto\|SECONDS` | 0 | |
| `--drop auto\|none\|SECONDS` | auto | the drop's time in the *song* |
| `--drop-at SECONDS` | ~55% in | where in the *video* the drop lands (used with `--song-start auto`) |
| `--drop-length SECONDS` | ~1.2 | how long the ball keeps breaking through (song at normal sound) after the drop, before it's trapped again |
| `--no-beat-sync` | | |
| `--fx-volume` | 0.6 | drop and finale booms |
| `--renderer gpu\|cpu` | gpu | shader renderer, or the original pygame one |
| `--hq` | off | 2× supersampling (GPU) |
| `--sharpen` | off | gentle sharpen before encoding |
| `--safe-area` | off | shade TikTok's UI areas (debug) |
| `--loudness LUFS\|off` | -14 | mastering target |
| `--muffle-cutoff HZ` | 750 | filter cutoff while muffled |

### Themes

Pick one with `--theme NAME` (`batch.py` uses all of them unless you pass `--themes`):

| Theme | Look |
|---|---|
| `midnight` | blue / lavender (default) |
| `ember` | orange and gold |
| `neon` | pink / cyan synthwave |
| `mint` | green / teal |
| `pastel` | soft pink, peach, butter, mint, sky and lilac |
| `sakura` | cherry-blossom pink on plum |
| `sunset` | yellow to coral to violet |
| `ocean` | navy, blue and turquoise |
| `inferno` | crimson on black |
| `galaxy` | violet, indigo and magenta |
| `gold` | champagne and antique gold on black |
| `mono` | black and white; only the ball has colour |
| `rainbow` | full spectrum |
| `toxic` | acid green with purple bands |

For your own, pass a `.json` file (see `themes/example_ice.json`). Its `base` can be any theme above.

## 6. Files

| File | Role |
|---|---|
| `generate.py` / `batch.py` | entry points |
| `ringescape/sim.py` | physics, plus the director: rules, beat sync, drop, near misses, stall, pacing |
| `ringescape/beats.py` | tempo, beat and drop detection |
| `ringescape/search.py` | seed search: the most engaging single run, or the most exciting race |
| `ringescape/gpu.py` | GPU renderer: shader rings, sprites, bloom/post, text, safe-area layout |
| `ringescape/render.py` | CPU renderer (fallback): draws one panel with pygame |
| `ringescape/fonts/` | Anton font + its OFL licence |
| `ringescape/video.py` | puts panels together, plus title, race labels, banners, shake and the loop outro |
| `ringescape/audio.py` | muffle/unmuffle mix, panned racer sound effects, drop and finale booms |
| `ringescape/batch.py` | batch runs and the manifest |
| `PLAN.md` | roadmap for making the videos higher quality |

## Notes
- **Drops:** songs without a clear drop simply get no drop moment. You can set one with `--drop 62.5` (seconds into the song).
- **Rights:** only use music you have the rights to. Uploads with copyrighted audio may be muted.
- **Variety:** post varied batches, not near-identical copies, to stay clear of "unoriginal content" downranking.
