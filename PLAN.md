# Plan: making Ring Escape higher quality

This document says where the generator is now, what limits quality, and a phased plan to improve it. The phases are ordered by **impact on views ÷ effort**. Each item says what to build and how we'll know it worked.

---

## Where we are

| Area | Today | Main limitation |
|---|---|---|
| Rendering | pygame-ce, CPU, about 25–35 frames/s at 1080p60 | Aliased 1px/2px lines (moiré on fine rings), no real bloom, about 1 min per video |
| Motion | Director: beat-timed bounces, drop smash, stall, near misses, no pauses | About 88% of breakthroughs start on the beat (about 70% with gravity); no squash/stretch or impact feel |
| Audio | Crossfade between the dry song and a low-passed copy, synth pops and booms | Not loudness-normalised; pops ignore the song's key; the muffle is a blend, not a real filter sweep |
| Music analysis | numpy beat tracker (±8ms on a clean test track), energy-based drop finder | No downbeats or bars; can miss drops in songs without a big loudness jump |
| Output | x264 CRF 18, yuv420p | Not tuned for TikTok's re-encode (fine lines turn to mush after upload) |
| Workflow | CLI, batch mode with a manifest | Batch is serial; no feedback loop from real performance; no tests or CI |

---

## Phase 1: picture quality (biggest visible win) · ✅ DONE

### 1.1 GPU renderer with shader-drawn rings
- **What:** replace the pygame line drawing with a fragment shader (moderngl, headless). Each pixel works out its own radius and angle, then looks up "which ring, and is this angle inside a gap?" from a small texture of gap angles and widths. Everything else moves to the GPU too: the glow, sparks (instanced points) and the ball.
- **Why:**
  - Analytic anti-aliasing gives perfectly smooth rings at any resolution, with no moiré.
  - Rendering is roughly 10–50× faster, which makes 4K or 120fps masters possible and batch runs far cheaper.
- **Keep:** the simulation stays exactly as it is. The renderer only reads its state, so seeds still reproduce.
- **Done when:** at the same seed, a frame shows no stair-stepping on rings at 1080p, and a 35s video renders in under 15s.

### 1.2 Real post-processing
- Proper bloom (bright-pass, then a multi-scale gaussian, then additive), replacing the baked glow sprites.
- Subtle extras, each behind a theme setting:
  - film grain (also helps TikTok's encoder keep detail)
  - vignette
  - very light chromatic aberration on the drop and finale only
- Motion blur on the ball: accumulate 4–8 sub-frames from the 240 Hz physics we already run.
- Tone mapping and an optional colour-grade LUT per theme.

### 1.3 Make breaking rings look physical
- Each popped ring shatters into arc fragments (short line segments that fly outward and fade) instead of vanishing.
- The ball gets squash and stretch on impact, plus a small ripple ring where it hits.
- The counter scale-pulses on every burst; the pulse size scales with burst speed.
- Screen shake goes into a shared camera (with a slight zoom punch on the drop) instead of per panel.

### 1.4 Typography and layout
- Bundle a strong open-licence display font (e.g. Anton or Montserrat ExtraBold, OFL), so text doesn't depend on pygame's default.
- Lay the frame out for **TikTok safe areas**: the title, counter and labels must avoid the right-hand button column and the bottom caption area. Add a `--safe-area` debug overlay.
- Give the counter a monospaced-digit style so it doesn't jitter as numbers change.

### 1.5 Encoding that survives upload
- Defaults: `-preset slow -tune animation`, a higher bitrate cap, BT.709 colour tags, and an optional gentle sharpen.
- Optional 1440×2560 master, downscaled for upload, which keeps more detail after TikTok re-encodes.
- **Done when:** after uploading to a private test account and downloading again, fine rings are still visibly separate.

---

## Phase 2: sound that feels designed · ✅ DONE (finale-on-downbeat waits for Phase 3.1)

### 2.1 Loudness and mastering
- Normalise the final mix to **−14 LUFS integrated, −1 dBTP**, which is what TikTok and other platforms target. That means a K-weighted loudness measurement plus a look-ahead true-peak limiter, replacing today's tanh soft clip.

### 2.2 A real filter sweep
- Replace the dry/muffled crossfade with a time-varying low-pass (a state-variable filter). Its cutoff glides from about 600Hz to 20kHz as breakthroughs start.
- This sounds like a real "unmuffle" sweep, with no phase smearing from blending two copies.
- Optionally add a high-pass "underwater" tone during the pre-drop build-up.

### 2.3 Musical sound effects
- Detect the song's key (chroma profile plus key templates).
- Pitch the ring-break blips to notes of that scale, climbing as rings run out, so they sound like part of the song instead of fighting it.
- Make bounce thuds quieter and filtered, and sidechain them under the kick.
- The finale "boom" lands on the next downbeat (see 3.1).

---

## Phase 3: smarter music sync · about 2 days

### 3.1 Downbeats and sections
- Detect bars and downbeats: spectral-flux periodicity at the bar level, plus where the low end changes.
- Prefer downbeats for big moments: the first breakthrough, the drop, the finale.
- Detect sections (verse, build, drop) from self-similarity of chroma and energy, so `--song-start auto` can pick "8 bars before the best drop" instead of a fixed offset.

### 3.2 Better drop detection
- Combine loudness jump, bass-energy jump, onset-density jump and the build-up pattern (rising energy or a riser just before).
- Rank candidates and show the top 3, with an option to pick one (`--drop 2nd`).

### 3.3 Optional heavyweight analysis
- If `librosa` or `madmom` is installed, use their beat and downbeat trackers; otherwise fall back to the built-in numpy tracker.
- Write the detected grid to a sidecar `.json` so it can be checked and hand-edited.

### 3.4 Raise on-beat to 95%+ with no pauses
- Plan **two bounces ahead**: search pairs of bounces (direction 1, then direction 2) for an on-beat breakthrough, rather than one bounce at a time.
- With gravity: numerically re-time the launch speed (bisection on the landing time).
- **Done when:** the stress test shows ≥95% on-beat breakthrough starts (≥90% with gravity), with no rule violations and no pauses longer than 10ms.

---

## Phase 4: content variety and engagement · about 3–4 days

- **New arena shapes** (rings as hexagons, squares, stars or hearts): the same physics with a different wall function. Rotating arenas keep the series fresh without leaning on one look.
- **New mechanics, each a flag:**
  - the ball splits in two at the drop
  - a "shield" ring that takes 2 hits
  - colour-matching rings that only break for a matching ball colour, which suits races
  - a portal ring
- **Race extras:**
  - a live position bar at the top
  - a photo-finish slow-motion replay when the margin is under 10 rings
  - **viewer names as racers** (`--names` from the comments): a strong reason to comment
- **Series tooling:**
  - "Part N" titles
  - consistent end cards ("Follow for part N+1")
  - a cover-frame export (best-looking frame plus the title) to use as the thumbnail
- **Hook A/B:** batch can render the same run with 2–3 different opening titles or hooks, to test the first second on its own.

---

## Phase 5: speed, reliability, feedback loop · about 2 days

- **Parallel batch:** a multiprocessing pool (one render per core). With the GPU renderer, 20 videos should take minutes.
- **Tests and CI:**
  - pytest for the hard rules: the length cap, idle limit and first break, across about 200 seeds and every feature combination
  - beat-tracker accuracy on synthetic click tracks
  - loop seam identity (first frame equals the last frame plus one)
  - a GitHub Actions workflow running them on every push
- **Presets:** YAML or JSON "recipes" (theme + mechanics + timing), so a winning format can be re-run with one flag.
- **Performance feedback loop:**
  - after posting, add views, average watch time and completion rate to `manifest.csv`
  - `analyze.py` ranks features (theme, ball count, near miss, loop, title style) by their effect on completion rate
  - a bandit sampler for `batch.py`, so future batches lean towards what works while still exploring
- **Optional local web UI** (Gradio): pick a song, tick features, preview, render. Useful if someone else will be making videos.

---

## Suggested order

1. **Phase 1.1 + 1.5** (GPU renderer, upload-proof encoding): the biggest visible jump.
2. **Phase 2.1 + 2.2** (loudness, filter sweep): cheap and immediately noticeable.
3. **Phase 5 tests and CI**: lock in the guarantees before the big changes that follow.
4. **Phase 1.2–1.4**, then **Phase 3**, then **Phase 2.3**.
5. **Phase 4**, driven by what the Phase 5 feedback loop says viewers respond to.

## Risks and guardrails

- **Unoriginal-content downranking:** use the variety features (Phase 4) and the bandit's exploration share. Never post near-identical renders back to back.
- **Music rights:** keep supporting "render without music, add the sound in-app". Consider royalty-free libraries for the muffle effect.
- **Determinism:** every renderer or audio change must keep "same seed and settings give the same video". The CI loop-seam and rule tests catch regressions.
- **GPU availability:** keep the current pygame renderer as a fallback (`--renderer cpu`).
