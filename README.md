# music-mvp: audio → stems → MIDI → sheet music

A local research prototype that turns a song into sheet music in three stages:

| Stage | Script | What it does | Runs on |
|---|---|---|---|
| 1. Separation | `separate.py` | Splits a song into 6 WAV stems: vocals, guitar, piano, bass, drums, other | [Disband](https://disband.io/docs/separations) API (paid credits) |
| 2. Transcription | `transcribe.py` | Turns stems into MIDI | [MuScriptor](https://github.com/muscriptor/muscriptor), locally (Apple GPU) |
| 3. Notation | `notation.py` | Turns MIDI into PDF sheet music, with guitar and bass TAB and drum notation | [SimpleNotation](https://simplenotation.com/convert/midi-to-guitar-tab) in a browser driven by Playwright |

For current status, open work and known issues, see **[HANDOFF.md](HANDOFF.md)**.

## Setup

You need macOS on Apple Silicon (tested on an M3) and Python 3.11+. FFmpeg provides `ffprobe`, which Stage 1 uses to check files.

```bash
brew install ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt       # requirements.txt alone for runtime only
python -m playwright install chromium     # browser for Stage 3
```

### Keys

Both keys are read from a `.env` file in the project root:

```bash
cp .env.example .env
# then edit .env:
#   DISBAND_KEY=<your Disband API key>       Stage 1
#   HF_TOKEN=<your Hugging Face read token>  Stage 2
```

- **`HF_TOKEN`:** before it will work, accept the model licence at https://huggingface.co/MuScriptor/muscriptor-small. Without that, the download is refused even with a valid token.
- **Never commit `.env`.** It's in `.gitignore`.
- **Missing keys are caught early.** If a key is missing or still the placeholder, the script stops with a clear error before making any API call. Neither the scripts nor the tests ever print a key.

## Quick start: one song end to end

```bash
cp ~/Music/song.mp3 inputs/song.mp3
python separate.py inputs/song.mp3 --validate-only   # free local check
python separate.py inputs/song.mp3                   # paid: stems in outputs/song/
python transcribe.py outputs/song --all              # MIDI in outputs/song/midi/
python notation.py outputs/song --all                # PDFs in outputs/song/sheets/
python notation.py outputs/song --all --package      # ZIP of the PDFs
```

Every stage skips work that's already done, so rerunning a command after a failure only redoes what's missing.

## Project layout

```
separate.py          Stage 1
transcribe.py        Stage 2
notation.py          Stage 3
notation_poc.py      first Stage 3 prototype (one guitar file); kept for reference
tests/               automated tests (no paid or network calls)
inputs/              your source audio (gitignored)
outputs/<song>/      stems, metadata.json, job.json
  midi/              Stage 2 MIDI, a <stem>.json report for each, summary.json
  sheets/            Stage 3 PDFs, notation.json, ZIPs
```

# Stage 1: audio source separation

`separate.py` splits a song into six WAV stems with the Disband API: vocals, guitar, piano, bass, drums and other.

## Usage

```bash
python separate.py inputs/song.mp3 --validate-only   # local check only, no API call, free
python separate.py inputs/song.mp3                   # separate (uses credits)
```

| Option | Meaning |
|---|---|
| `--validate-only` | Run the FFprobe checks and print the file's details. Nothing is sent. |
| `--timeout SECONDS` | How long to wait for the job. The default is 1800. The job keeps running after a timeout. |
| `--resume SEPARATION_ID` | Attach to an existing job by ID instead of submitting. |
| `--new` | Ignore a saved job and submit again. **This is charged.** |
| `--output-dir DIR` | The output root. The default is `outputs/`. |

### Supported input

The script accepts MP3, WAV (linear PCM), FLAC, AAC (`.m4a`/`.aac`), ALAC (`.m4a`), Ogg Vorbis and Opus. The codec is read from the file's content, not its extension. Files must be mono or stereo, 100 MB or smaller, and 10 minutes or shorter. Anything else is rejected locally before Disband is called.

### Output

```
outputs/<song_name>/
  vocals.wav  guitar.wav  piano.wav  bass.wav  drums.wav  other.wav
  metadata.json   # what came back from Disband, plus timings
  job.json        # the job ID, saved the moment Disband accepts the upload
```

Disband returns `{"silent": true}` with no file for a stem that is effectively silent. Silent stems aren't downloaded. They're listed under `silent_stems` in `metadata.json` and are still charged.

`metadata.json` holds these fields: `separation_id`, `original_filename`, `duration_seconds`, `credits_consumed`, `upload_latency_seconds`, `processing_latency_seconds` (from accepted to ready), `download_latency_seconds`, `total_latency_seconds`, `status` (`ready`, `partial` or `failed`), `available_stems`, `silent_stems`, `failed_stems` and `files`.

## Resuming and paid requests

The only paid call is `POST /separations`. The script makes it at most once per run and never retries it.

- **Rerunning the same command** resumes the job saved in `job.json`, with no new charge. This covers a wait timeout, a crash, or failed downloads. Only missing stems are downloaded again.
- **If a submit gets no clear answer** (a network error or 5xx), the script asks Disband for a matching recent job rather than submitting again. If it finds none, rerun later and it checks again first.
- **Out of credits, bad audio, or a bad key** (4xx) means nothing was created or charged.
- **Rate limits** (429 busy) are retried by the SDK after `Retry-After`. If they persist, the script reports them.
- **A failed job** is not resubmitted automatically. Use `--new` to try again.
- **Result files** are deleted about 1 hour after a job ends, so download promptly.

To check credits and the estimated cost without separating anything, run:

```bash
python -c "from separate import *; c = make_client(); print(c.usage()); print(c.estimate(stems=STEMS, duration=240))"
```

# Stage 2: transcription to MIDI

`transcribe.py` runs MuScriptor locally (Apple GPU when available). It needs `HF_TOKEN` in `.env`, and you have to accept the model licence at https://huggingface.co/MuScriptor/muscriptor-small (CC BY-NC 4.0, non-commercial).

```bash
python transcribe.py outputs/malibu_nights --all                  # guitar, bass, piano, drums, vocals
python transcribe.py outputs/malibu_nights --stems guitar piano
python transcribe.py outputs/malibu_nights/guitar.wav             # one file
```

| Option | Meaning |
|---|---|
| `--stems STEM …` / `--all` | Transcribe the chosen stems from a song folder, or every supported one: guitar, bass, piano, drums, vocals. `other` is left out of `--all`. |
| `--model` | `small` (default), `medium` or `large`. Only `small` has been tested; avoid `large` on 8 GB of RAM. |
| `--device` | `cpu` or `mps`. The default is MPS (the Apple GPU) when available. |
| `--instruments` | Single-file mode only: comma-separated MuScriptor instrument groups. The default comes from the stem name. |
| `--overwrite` | Redo stems that already have a MIDI file. Without it they are kept. |
| `--detect-tempo` | Detect the tempo instead of using a placeholder 120 BPM. This downloads the Beat This model on first use. |

**How it runs.**
- **Model:** loaded at most once per run (about 1.7 s from the cache), and stems are processed one at a time to keep memory under about 1 GB.
- **Instruments:** each stem is limited to its own instrument groups; for example, the guitar stem can only produce guitar notes.
- **Silent stems:** a stem that is silent, or that Stage 1 reported as silent, is skipped.

**Output.** MIDI goes to `outputs/<song>/midi/<stem>.mid`. Next to each file is a `<stem>.json` report with inference time, note count and MIDI checks. Each run also writes `summary.json` with model load time, total time and peak memory.

**Known issue.** Tempo detection is off by default, so bar lines don't match the song and the sheet music comes out with messy rhythms. Fixing this is the top item in [HANDOFF.md](HANDOFF.md).

# Stage 3: sheet music

`notation.py` turns Stage 2 MIDI into PDFs with [SimpleNotation](https://simplenotation.com/convert/midi-to-guitar-tab). That site is a free converter that runs in the browser, so the MIDI file isn't uploaded. Playwright drives one Chromium for each run.

```bash
python -m playwright install chromium     # once

python notation.py outputs/malibu_nights --stems guitar piano
python notation.py outputs/malibu_nights --all                     # guitar, bass, piano, vocals, drums
python notation.py outputs/malibu_nights --stems vocals --target guitar
python notation.py outputs/malibu_nights --stems guitar --notation tab
python notation.py outputs/malibu_nights --all --package           # zip existing PDFs, convert nothing
```

| Option | Meaning |
|---|---|
| `--target INSTRUMENT` | Write the part for another instrument (guitar, bass, piano, vocals). The default is the stem's own instrument. Drums can't be retargeted to a pitched instrument, or the other way round. |
| `--notation MODE` | `combined` (notation + TAB; the default for guitar and bass), `tab`, `standard` (the default for piano and vocals) or `percussion` (drums). |
| `--allow-unplayable` | Convert an arrangement even if it fails the playability check (see below). |
| `--overwrite` | Redo PDFs that already exist and are valid. Without it they are kept. |
| `--package` | Zip existing PDFs from `notation.json` without converting anything. |
| `--headed`, `--slow-mo MS` | Show the browser window. |
| `--timeout S`, `--delay S` | Seconds allowed for each browser step (default 120), and the pause between conversions (default 2). |

**Output.** `outputs/<song>/sheets/<source>[_as_<target>]_<notation>.pdf`, for example `guitar_combined.pdf`, `guitar_tab.pdf` or `vocals_as_guitar_combined.pdf`. `sheets/notation.json` records every PDF with its status, page count, file size and conversion latency, plus the last run. `--package` writes `sheets/<song>_sheets_<stems|all>.zip`, which includes a `manifest.json`.

**How the notation is chosen.** This is all through SimpleNotation's own interface:
- **Notation + TAB, standard notation, and drum notation** come straight from the converter page. It picks them from each track's General MIDI sound: guitar and bass get notation + TAB, channel 10 becomes a drum set, and anything else gets standard notation.
- **TAB only or notation only** (guitar and bass) are set in the editor's instrument settings, under *Appearance: Staff / Tab*, then exported with *Export → Quick PDF*. Nothing is saved to SimpleNotation's server.
- **A target instrument** is applied before import. The stem's notes are written as one part with the target's General MIDI sound, which is what the converter reads. Duplicate notes that MuScriptor wrote under two programs (for example acoustic and electric bass) are merged.

**Playability.** Before converting an arrangement for another instrument, the script checks:
- that the notes are in the target's range, shifting by octaves when that fits better;
- that there are no more notes at once than the instrument can play (guitar 6, bass 4, voice 1);
- for guitar and bass, that every chord fits on separate strings within a 5-fret stretch.

An arrangement that fails is not converted unless you pass `--allow-unplayable`. Either way, the result records `arrangement_valid`. For a stem's own instrument, the check is recorded as a warning only.

**Validation.** Every PDF must have a `%PDF` header, a complete trailer and readable pages. The script also checks that it contains the notation that was asked for, by looking for the clef glyphs and the TAB label that SimpleNotation writes as text. A bad download never replaces a good PDF.

**Statuses.** `converted` and `exists` are OK. The others are `missing`, `invalid_midi`, `empty`, `unplayable`, `timeout`, `failed` (a browser error) and `invalid_pdf`. A run with any of these exits with 1. Each stem is handled on its own, so one failure doesn't stop the rest.

**Using SimpleNotation responsibly.** Its terms ask users not to overload the service with automated requests. This script runs one browser and one conversion at a time, pauses between conversions, and skips PDFs that already exist. There's no official API, so a change to the site can break the automation.

## Tests

```bash
python -m pytest -q        # 116 tests
```

No test calls Disband, downloads model weights or contacts SimpleNotation.

| File | Stage | Covers |
|---|---|---|
| `test_validate.py` | 1 | Real FFprobe checks on files FFmpeg generates in all seven formats, mono and stereo, plus every rejection case |
| `test_pipeline.py` | 1 | A mocked Disband client: submit, resume, failures, out of credits, rate limits, timeouts, download failures, silent stems. Also runs the real SDK against a mock HTTP transport. |
| `test_transcribe.py` | 2 | A fake MuScriptor model: stem selection, missing and silent stems, loading the model once, keeping existing MIDI, MIDI checks |
| `test_notation.py` | 3 | A fake browser session: retargeting and playability, notation modes, invalid MIDI and PDFs, timeouts, partial failures, keeping existing PDFs, metadata, packaging |
