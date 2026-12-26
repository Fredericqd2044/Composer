# Handoff: music-mvp (audio → stems → MIDI → sheet music)

*Status as of December 2026. Local research prototype, not production.*

**Your job:** (1) combine the three stages into one pipeline, and (2) filter out the incorrect and messy notes so the sheet music is readable. Both are described under [Your two tasks](#your-two-tasks). A frontend, cloud deployment and databases are **out of scope**.

## What it does

You give it a song file. It produces sheet music PDFs for each instrument, in three stages that each run on their own:

| Stage | Script | What it does | Runs where |
|---|---|---|---|
| 1. Separation | `separate.py` | Splits the song into 6 WAV stems: vocals, guitar, piano, bass, drums, other | Disband API (paid, uses credits) |
| 2. Transcription | `transcribe.py` | Turns stems into MIDI | MuScriptor model, locally (Apple GPU) |
| 3. Notation | `notation.py` | Turns MIDI into PDF sheet music: notation, guitar and bass TAB, drum notation | SimpleNotation website, driven by a Playwright browser |

The test song `malibu_nights` has been through all three stages. **116 automated tests pass.** None of them call Disband, download model weights or contact SimpleNotation.

`README.md` has every command-line option and output format. This document covers the overall picture and what you need to know before changing anything.

## Getting started

Requirements: macOS on Apple Silicon (tested on an M3 with 8 GB of RAM) and Python 3.11+ (we use 3.14).

```bash
brew install ffmpeg                       # Stage 1 validation needs ffprobe
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m playwright install chromium     # Stage 3
cp .env.example .env                      # then add your own keys (below)
python -m pytest -q                       # expect 116 passed
```

**You need your own keys in `.env`.** We don't share ours.
- `DISBAND_KEY`: from your Disband account. There are 200 free credits a day, and one 6-stem song of about 5 minutes used 48.
- `HF_TOKEN`: a Hugging Face read token. **You also have to accept the model licence** at https://huggingface.co/MuScriptor/muscriptor-small, or the download is refused even with a valid token.

## Running one song end to end

```bash
cp ~/Music/song.mp3 inputs/song.mp3
python separate.py inputs/song.mp3 --validate-only   # free local check
python separate.py inputs/song.mp3                   # PAID; saves stems to outputs/song/
python transcribe.py outputs/song --all              # MIDI to outputs/song/midi/
python notation.py outputs/song --all                # PDFs to outputs/song/sheets/
python notation.py outputs/song --all --package      # zip the PDFs
```

## Layout

```
separate.py          Stage 1
transcribe.py        Stage 2
notation.py          Stage 3
notation_poc.py      Stage 3 first prototype (single guitar file); superseded by notation.py
tests/               test_validate + test_pipeline (Stage 1), test_transcribe (2), test_notation (3)
outputs/<song>/      stems + metadata.json + job.json → midi/ → sheets/   (generated, gitignored)
inputs/              source audio (gitignored)
```

Every stage writes a JSON report next to its output: `metadata.json`, `midi/summary.json` and `sheets/notation.json`. Each report records timings and status.

## Things you need to know before changing code

### Stage 1: the upload costs money
- **Each upload to Disband is charged.** The script uploads at most once and never retries.
- **`job.json` prevents paying twice.** The job ID is saved to `outputs/<song>/job.json` as soon as Disband accepts the upload, and running the command again resumes that job for free. **Don't delete `job.json` while a job is running.** If you lose it, `--resume <separation_id>` reattaches to the job.
- **If an upload gets no clear answer** (a network error or server error), the script searches Disband for the job instead of uploading again.
- **Disband deletes the stem files about 1 hour after a job finishes,** so the download needs to happen within that window.
- **Limits:** 100 MB and 10 minutes per file (Disband's free tier), mono or stereo, in MP3, WAV, FLAC, AAC, ALAC, Ogg Vorbis or Opus. Files are checked with ffprobe before anything is uploaded.

### Stage 2: local model
- **Model:** the small model (412 MB), cached by Hugging Face after the first download. It loads in about 1.7 s and transcribes about 48× faster than real time on the M3.
- **Licence:** the model weights are **CC BY-NC 4.0 (non-commercial)**, while MuScriptor's code is MIT. Check the licence before any commercial use.
- **Load once:** the model is loaded at most once per run, and stems are processed one at a time to keep memory under about 1 GB.
- **Instruments:** each stem is limited to its own instrument groups. For example, guitar can only produce guitar notes. `other.wav` is left out of `--all`.
- **Existing MIDI is kept** unless you pass `--overwrite`.
- **Tempo detection is off** (see the first known issue below).

### Stage 3: someone else's website
- **There's no API.** The script drives SimpleNotation's public converter page in Chromium. If they change their page, it breaks; the selectors are written against button names and labels.
- **Their terms** forbid overloading the service with automated requests. The script uses one browser and one conversion at a time, with a 2 s pause between conversions, and skips PDFs that already exist. **Please keep it that way.** The conversion happens in the browser and the MIDI is never uploaded.
- **How notation is chosen:**
  - The converter page decides from the MIDI instrument: guitar and bass get notation plus TAB, drums (MIDI channel 10) get drum notation, and everything else gets standard notation.
  - TAB-only and notation-only are set through the editor's Staff and Tab checkboxes, then exported with Quick PDF.
- **`--target`** rewrites the part for another instrument (for example vocals → guitar). A playability check runs first: range, the number of notes sounding at once, and whether chords can be fretted. An arrangement that fails isn't converted unless you pass `--allow-unplayable`.
- **PDF checks:** each PDF is checked for its header, a complete trailer and readable pages. It's also checked for the expected notation, using the clef symbols and the "TAB" label SimpleNotation writes as text in its PDFs.

## Your two tasks

Do Task 1 first. Once the whole pipeline runs from one command, you can rerun it quickly to test each cleanup filter in Task 2.

### Task 1: one command for the whole pipeline

**Goal:** this single command takes a song all the way to a ZIP of sheet music:

```bash
python pipeline.py inputs/song.mp3
```

**What's already there.** Each stage is a function you can import, so `pipeline.py` mostly calls them in order:

```python
import separate, transcribe, notation

separate.separate_audio("inputs/song.mp3")                         # Stage 1: stems (paid)
song_dir = separate.OUTPUT_ROOT / separate.song_name("inputs/song.mp3")
transcribe.transcribe_all(song_dir, transcribe.RunOptions())       # Stage 2: MIDI
notation.convert_all(song_dir, notation.Options())                 # Stage 3: PDFs
notation.package_all(song_dir)                                     # ZIP
```

**Rules to follow:**
1. **Stop at the first failure.** If a stage raises an error, or reports a stem as `missing`, `failed` or `timeout`, don't carry on to the next stage with gaps.
2. **Never pay twice.** Only start Stage 1 through `separate_audio()`, which reuses the saved job in `job.json`. Don't call the Disband SDK yourself, and don't set `new=True` unless the user asks for a fresh, paid separation.
3. **Make sure new MIDI gives new PDFs.** Stage 3 keeps any PDF that already exists, even if its MIDI has changed since. When Stage 2 rewrites a MIDI file, regenerate that stem's PDF too: pass `overwrite`, or compare file timestamps.
4. **Write one report** for the run, combining `metadata.json`, `midi/summary.json` and `sheets/notation.json`: the status and time taken for each stage, and the Disband credits used.

**Good to know.** Every stage already skips work that's done (a saved job, existing MIDI, existing valid PDFs). Rerunning after a failure only redoes what's missing, and costs nothing extra.

**Done when:**
- The command works on a new song, and a second run is quick and spends no credits.
- Tests cover a failure at each stage, using the fakes already in `tests/` (Disband client, MuScriptor model, browser session). No test makes a real paid or network call.

### Task 2: clean up the notes

**Goal:** sheet music that a musician can read. Right now the MIDI from Stage 2 is noisy, and SimpleNotation draws every bit of that noise.

We found seven causes in `malibu_nights`. They're listed with the biggest improvement first.

**1. Wrong tempo (the biggest problem).**
- *What's wrong:* every MIDI file uses a placeholder 120 BPM, so bar lines don't match the song. Held notes get chopped into long strings of tied notes; guitar bar 108 shows one note as more than 20 tied 32nd notes.
- *Fix:* in Stage 2, detect the beat grid once from the **original song** (not from each stem) with MuScriptor's `model.detect_beat_grid_for(...)`. Then write every stem's MIDI with that same grid, using `model.events_to_midi_bytes(events, beat_grid=grid, export=ExportOptions(...))`.
- *Detail:* MuScriptor also measures a small timing offset (the onset delay) and corrects for it. Measure it once and use the same value for every stem, so all the parts line up.
- *Before you start:* this needs a one-time download of the "Beat This" beat-tracking model. Its code is MIT-licensed, but nobody has checked the licence of its model weights yet. Stage 2 then has to be rerun, which is local and free.

**2. Notes slightly off the beat.**
- *What's wrong:* notes start a few milliseconds early or late, which turns into tiny rests and odd note lengths on paper.
- *Fix:* use MuScriptor's `ExportOptions` (in `muscriptor.utils.midi`). `quantize=True` snaps notes to the beat, `fill_gaps=0.25` closes short silences between notes, and `trim_leading_bars=True` removes empty bars at the start.

**3. Duplicate notes.**
- *What's wrong:* MuScriptor wrote the bass twice, once as acoustic bass and once as electric (162 of 174 notes).
- *Fix:* merge notes with the same start time and pitch. `notation.arrange()` already does this, and the code can be reused in Stage 2.

**4. Tiny stray notes.**
- *What's wrong:* very short blips that aren't real notes.
- *Fix:* drop pitched notes shorter than about a 32nd note. **Don't do this to drums.** Drum notes are deliberately very short, because only the hit matters; give them a fixed length instead.

**5. Notes the instrument can't play.**
- *What's wrong:* for example, the bass goes down to E♭1, which is below a 4-string bass.
- *Fix:* `notation.check_playability()` already finds these. Drop them, or move them up or down an octave.

**6. Several vocal lines at once.**
- *What's wrong:* lead and backing vocals are mixed together, so the "single voice" part has up to 3 notes at the same time.
- *Fix:* keep only the highest note at each moment, which is usually the melody. Or ask Disband for separate `vocals.lead` and `vocals.backing` stems, which costs credits.

**7. Notes where the stem is silent.**
- *What's wrong:* notes appear where there's no sound; the guitar stem is silent for its first 3 minutes.
- *Fix:* drop notes that start where the stem's loudness is below a threshold, around −50 dBFS.

**How to work:**
- **Keep the original MIDI.** Write the cleaned version next to it, e.g. `midi/guitar.clean.mid`, and have Stage 3 read the cleaned files. That way every filter can be compared and undone.
- **Measure before and after.** `transcribe.validate_midi()` and `notation.check_playability()` give note counts, pitch range and playability. Fewer PDF pages is a rough sign of tidier notation. Always look at a few pages too.
- **Listen to it.** MuScriptor's `muscriptor/utils/auralization.py` can turn MIDI back into audio, so you can compare it with the stem by ear. We haven't tried it yet.

**Done when:**
- Bar lines line up with the song, and held notes appear as single notes.
- The PDFs no longer have long runs of tied notes, tiny rests, duplicate notes or stray notes.
- The original MIDI is kept, and each filter has a test.

## Other known issues

- **Piano comes out on one treble staff,** not a grand staff. The editor might allow two staves, but this hasn't been tested.
- **Drum notes are drawn below the staff,** not in standard drum positions. The original MuScriptor MIDI gives the same result, so it comes from SimpleNotation's handling. Task 2 #4 may help.
- **Supported versions:** MuScriptor officially supports Python up to 3.13. We run 3.14 and it works.
- **Score titles say "Imported MIDI".** No title is set yet.

## Handing over the folder safely

This folder **isn't a git repository yet.** When you copy or zip it, **leave out**:
- `.env`, which contains real API keys; use `.env.example` instead
- `.venv/` (1 GB); recreate it with `pip install -r requirements-dev.txt`
- `outputs/` (291 MB) and `inputs/`: generated files and copyrighted audio
- `__pycache__/` and `.pytest_cache/`

`.gitignore` already excludes all of these, so `git init` plus a commit is the simplest safe way to share the code.
