"""Stage 2: transcribe separated stems to MIDI with MuScriptor (local inference).

Usage:
    python transcribe.py outputs/malibu_nights/guitar.wav          # one file
    python transcribe.py outputs/malibu_nights --stems guitar piano  # selected stems
    python transcribe.py outputs/malibu_nights --all                 # every supported stem

MIDI goes to <song_dir>/midi/<stem>.mid. Existing MIDI files are kept unless --overwrite.
Stems are processed one at a time, and the model is loaded at most once per run.

The model weights are gated on Hugging Face (CC BY-NC 4.0, non-commercial). HF_TOKEN is
read from .env and used by huggingface_hub; it is never printed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import resource
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

log = logging.getLogger("transcribe")

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "small"

MIDI_DIR = "midi"
SUMMARY_FILE = "summary.json"
# A stem whose loudest sample is below this is treated as silent and not transcribed.
SILENCE_PEAK_DBFS = -60.0

# Stage 1 stem name -> MuScriptor instrument groups that condition (and constrain) decoding.
# These are the stems --all transcribes. other.wav is a mix with no single instrument, so it
# is left out; it can still be transcribed unconstrained through the single-file mode.
# Each name is checked against MuScriptor's MT3_FULL_PLUS_GROUP_NAMES before use.
STEM_INSTRUMENTS: dict[str, list[str]] = {
    "guitar": ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"],
    "bass": ["acoustic_bass", "electric_bass"],
    "piano": ["acoustic_piano", "electric_piano"],
    "drums": ["drums"],
    "vocals": ["voice"],
}


class TranscriptionError(Exception):
    """A failure with a message meant for the user."""


def load_hf_token() -> None:
    """Load HF_TOKEN from .env into the environment, where huggingface_hub reads it."""
    load_dotenv(PROJECT_DIR / ".env")
    token = (os.getenv("HF_TOKEN") or "").strip()
    if not token or token.startswith("your_"):
        raise TranscriptionError(
            "HF_TOKEN is not set. Add a Hugging Face read token to .env as HF_TOKEN=... and accept the "
            "model license at https://huggingface.co/MuScriptor/muscriptor-small"
        )


def resolve_device(requested: str | None = None):
    """Pick the torch device the same way MuScriptor's load_model does, so we know it up front.

    MuScriptor 0.4.0's TranscriptionModel has no public device attribute, so we choose the
    device ourselves and pass it to load_model explicitly.
    """
    import torch
    from muscriptor import accelerator

    if requested:
        return torch.device(requested)
    return accelerator.current_accelerator() if accelerator.is_available() else torch.device("cpu")


def weights_placement(model) -> dict[str, str]:
    """Report where the loaded weights actually live (device and dtype), for verification.

    Reads MuScriptor's internal `_model` (an nn.Module); returns {} if a future version renames it.
    """
    module = getattr(model, "_model", None)
    if module is None or not hasattr(module, "parameters"):
        return {}
    devices = {str(p.device) for p in module.parameters()}
    dtypes = {str(p.dtype).removeprefix("torch.") for p in module.parameters()}
    return {"weights_device": ",".join(sorted(devices)), "weights_dtype": ",".join(sorted(dtypes))}


def load_model(size: str = DEFAULT_MODEL, device=None):
    """Load a MuScriptor model, downloading the weights only if they aren't cached yet.

    Returns (model, load_seconds).
    """
    from muscriptor import TranscriptionModel, accelerator
    from muscriptor.utils.download import ModelDownloadError

    load_hf_token()
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(sys.stderr):  # MuScriptor prints progress to stdout
            model = TranscriptionModel.load_model(size, device=device)
    except ModelDownloadError as error:
        raise TranscriptionError(str(error)) from None
    accelerator.synchronize()
    return model, time.perf_counter() - started


def transcribe_file(
    model, audio: Path, instruments: list[str] | None, detect_tempo: bool = False
) -> tuple[bytes, float, Any]:
    """Transcribe one audio file. Returns (midi_bytes, inference_seconds, beat_grid)."""
    from muscriptor import accelerator

    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):  # keep our stdout for the JSON summary
        midi, beat_grid = model.transcribe_and_postprocess(
            str(audio), instruments=instruments, detect_tempo="best-effort" if detect_tempo else False
        )
    accelerator.synchronize()
    return midi, time.perf_counter() - started, beat_grid


class MemoryMonitor:
    """Samples Metal (MPS) driver memory in the background and keeps the peak."""

    def __init__(self, interval: float = 0.25):
        import torch

        self._mps = torch.backends.mps.is_available()
        self._torch = torch
        self._interval = interval
        self._stop = threading.Event()
        self.peak_mps_bytes = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample_mps(self) -> int:
        return self._torch.mps.driver_allocated_memory() if self._mps else 0

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.peak_mps_bytes = max(self.peak_mps_bytes, self.sample_mps())

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mps_bytes = max(self.peak_mps_bytes, self.sample_mps())


def peak_rss_bytes() -> int:
    """Peak resident memory of this process (ru_maxrss is bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


DRUM_CHANNEL = 9  # General MIDI channel 10


def expected_programs(instruments: list[str]) -> set[int]:
    """General MIDI programs MuScriptor may write for these instrument groups (its own table)."""
    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES, get_group_program_map

    group_programs = get_group_program_map("MT3_FULL_PLUS", "OMIT")
    return {program for name in instruments if name != "drums"
            for program in group_programs.get(MT3_FULL_PLUS_GROUP_NAMES[name], [])}


def validate_midi(midi: bytes, audio_seconds: float, instruments: list[str] | None) -> dict[str, Any]:
    """Parse the MIDI and check it is usable and matches the instruments it was conditioned on.

    Checks: it parses, has notes, every note-on has a note-off, it is no longer than the audio,
    pitched notes use only the requested groups' programs, drum notes appear only when drums
    were requested, and guitar notes fall in guitar range.
    """
    import io

    import mido

    mid = mido.MidiFile(file=io.BytesIO(midi))
    program_on: dict[int, int] = {}
    pitches: list[int] = []
    note_programs: set[int] = set()
    drum_notes = 0
    open_notes = 0
    for track in mid.tracks:
        for msg in track:
            if msg.type == "program_change":
                program_on[msg.channel] = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                open_notes += 1
                if msg.channel == DRUM_CHANNEL:
                    drum_notes += 1
                else:
                    pitches.append(msg.note)
                    note_programs.add(program_on.get(msg.channel, 0))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                open_notes -= 1

    problems = []
    if not pitches and not drum_notes:
        problems.append("no notes")
    if open_notes != 0:
        problems.append(f"{open_notes} unmatched note on/off events")
    if mid.length > audio_seconds + 5:
        problems.append(f"MIDI ({mid.length:.1f} s) is longer than the audio ({audio_seconds:.1f} s)")
    if instruments:
        allowed = expected_programs(instruments)
        if note_programs - allowed:
            problems.append(f"programs {sorted(note_programs - allowed)} not in the requested instruments")
        if drum_notes and "drums" not in instruments:
            problems.append(f"{drum_notes} drum notes, but drums were not requested")
        if pitches and instruments == ["drums"]:
            problems.append(f"{len(pitches)} pitched notes in a drums-only transcription")
        if pitches and all(name.endswith("guitar") for name in instruments):
            # standard-tuned guitar spans about E2 (40) to E6 (88); allow drop tunings and harmonics
            if min(pitches) < 36 or max(pitches) > 91:
                problems.append(f"pitches outside guitar range ({min(pitches)}-{max(pitches)})")

    return {
        "midi_valid": not problems,
        "midi_problems": problems,
        "midi_type": mid.type,
        "tracks": len(mid.tracks),
        "notes": len(pitches) + drum_notes,
        "drum_notes": drum_notes,
        "programs": sorted(note_programs),
        "pitch_range": [min(pitches), max(pitches)] if pitches else None,
        "midi_length_seconds": round(mid.length, 2),
    }


def check_instrument_names(names: list[str]) -> None:
    """Raise TranscriptionError unless every name is a group MuScriptor's tokenizer knows."""
    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES

    unknown = [name for name in names if name not in MT3_FULL_PLUS_GROUP_NAMES]
    if unknown:
        raise TranscriptionError(
            f"unknown MuScriptor instrument(s): {', '.join(unknown)}. "
            "Run 'muscriptor list-instruments' to see valid names."
        )


def peak_dbfs(path: Path, block: int = 1 << 18) -> float:
    """Loudest sample in dBFS, read in blocks so a long stem never sits in memory whole."""
    import numpy as np
    import soundfile as sf

    peak = 0.0
    for chunk in sf.blocks(str(path), blocksize=block, dtype="float32", always_2d=True):
        peak = max(peak, float(np.abs(chunk).max(initial=0.0)))
    return 20 * math.log10(peak) if peak > 0 else -math.inf


def stage1_silent_stems(song_dir: Path) -> set[str]:
    """Stems Stage 1 reported as silent (Disband sends no file for them), by short name."""
    try:
        metadata = json.loads((song_dir / "metadata.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return set()
    return {stem.rsplit(".", 1)[-1] for stem in metadata.get("silent_stems", [])}


class ModelLoader:
    """Loads the model the first time a stem actually needs it, and never again in this run."""

    def __init__(self, size: str = DEFAULT_MODEL, device=None, model=None):
        self.size = size
        self.device = device
        self.model = model
        self.loads = 0
        self.load_seconds: float | None = None

    def get(self):
        if self.model is None:
            log.info("Loading MuScriptor %s model on %s...", self.size, self.device)
            self.model, self.load_seconds = load_model(self.size, self.device)
            self.loads += 1
            placement = weights_placement(self.model)
            log.info("Loaded in %.1f s (weights on %s, %s)", self.load_seconds,
                     placement.get("weights_device", self.device), placement.get("weights_dtype", "?"))
        return self.model


def transcribe_stem(
    loader: ModelLoader,
    audio: Path,
    instruments: list[str] | None,
    out_dir: Path,
    *,
    name: str | None = None,
    overwrite: bool = False,
    detect_tempo: bool = False,
    known_silent: bool = False,
) -> dict[str, Any]:
    """Transcribe one stem to <out_dir>/<name>.mid, plus a <name>.json report.

    Returns a result whose status is transcribed, exists, missing, silent or failed.
    Errors loading the model propagate (no stem could succeed); errors in inference don't.
    """
    name = name or audio.stem
    midi_path = out_dir / f"{name}.mid"
    result: dict[str, Any] = {"stem": name, "input": str(audio), "midi": str(midi_path),
                              "instruments": instruments}

    if not audio.is_file():
        result["status"] = "silent" if known_silent else "missing"
        log.info("%s: %s", name, "silent in Stage 1, no file" if known_silent else f"{audio} not found")
        return result
    if midi_path.exists() and not overwrite:
        result["status"] = "exists"
        log.info("%s: %s already exists, kept (use --overwrite to redo)", name, midi_path)
        return result
    peak = peak_dbfs(audio)
    result["peak_dbfs"] = round(peak, 1) if math.isfinite(peak) else None
    if peak < SILENCE_PEAK_DBFS:
        result["status"] = "silent"
        log.info("%s: silent (peak %s dBFS), skipped", name, result["peak_dbfs"])
        return result

    model = loader.get()
    log.info("%s: transcribing (instruments: %s)...", name, ", ".join(instruments or ["any"]))
    try:
        midi, inference_seconds, beat_grid = transcribe_file(model, audio, instruments, detect_tempo)
    except Exception as error:  # one bad stem must not stop the others
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        log.error("%s: failed: %s", name, result["error"])
        return result

    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    midi_path.write_bytes(midi)
    audio_seconds = sf.info(str(audio)).duration
    result.update(
        status="transcribed",
        audio_seconds=round(audio_seconds, 2),
        inference_seconds=round(inference_seconds, 2),
        real_time_factor=round(inference_seconds / audio_seconds, 3) if audio_seconds else None,
        tempo_bpm=round(beat_grid.bpm, 1) if beat_grid is not None else None,
        **validate_midi(midi, audio_seconds, instruments),
    )
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    log.info("%s: %d notes in %.1f s%s", name, result["notes"], inference_seconds,
             "" if result["midi_valid"] else f" (check: {'; '.join(result['midi_problems'])})")
    return result


@dataclass
class Job:
    name: str
    audio: Path
    instruments: list[str] | None
    known_silent: bool = False


@dataclass
class RunOptions:
    model_size: str = DEFAULT_MODEL
    device: str | None = None
    overwrite: bool = False
    detect_tempo: bool = False
    model: Any = field(default=None, repr=False)  # an already loaded model, reused as is


def _run(jobs: list[Job], out_dir: Path, options: RunOptions) -> dict[str, Any]:
    """Transcribe jobs one after another with one shared model, and write the run summary."""
    for job in jobs:
        if job.instruments:
            check_instrument_names(job.instruments)
    device = resolve_device(options.device)
    loader = ModelLoader(options.model_size, device, model=options.model)
    started = time.perf_counter()
    with MemoryMonitor() as memory:
        results = [
            transcribe_stem(loader, job.audio, job.instruments, out_dir, name=job.name,
                            overwrite=options.overwrite, detect_tempo=options.detect_tempo,
                            known_silent=job.known_silent)
            for job in jobs
        ]
    total = time.perf_counter() - started
    summary = {
        "model": options.model_size,
        "device": str(device),
        **(weights_placement(loader.model) if loader.model is not None else {}),
        "model_loads": loader.loads,
        "model_load_seconds": round(loader.load_seconds, 2) if loader.load_seconds is not None else None,
        "inference_seconds": round(sum(r.get("inference_seconds", 0) for r in results), 2),
        "total_seconds": round(total, 2),
        "peak_process_rss_mb": round(peak_rss_bytes() / 1e6),
        "peak_mps_driver_memory_mb": round(memory.peak_mps_bytes / 1e6),
        "counts": {status: sum(r["status"] == status for r in results)
                   for status in ("transcribed", "exists", "silent", "missing", "failed")},
        "stems": results,
    }
    if any(r["status"] == "transcribed" for r in results):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _song_dir(song_dir: str | os.PathLike[str]) -> Path:
    path = Path(song_dir)
    if not path.is_dir():
        raise TranscriptionError(f"{path} is not a folder of Stage 1 stems")
    return path


def transcribe_selected(
    song_dir: str | os.PathLike[str], instruments: list[str], options: RunOptions | None = None
) -> dict[str, Any]:
    """Transcribe the chosen stems (e.g. ["guitar", "piano"]) of a Stage 1 output folder."""
    song = _song_dir(song_dir)
    names = list(dict.fromkeys(name.strip().lower() for name in instruments if name.strip()))
    if not names:
        raise TranscriptionError("no stems selected")
    unknown = [name for name in names if name not in STEM_INSTRUMENTS]
    if unknown:
        raise TranscriptionError(
            f"unsupported stem(s): {', '.join(unknown)}. Choose from: {', '.join(STEM_INSTRUMENTS)}"
        )
    silent = stage1_silent_stems(song)
    jobs = [Job(name, song / f"{name}.wav", STEM_INSTRUMENTS[name], known_silent=name in silent)
            for name in names]
    return _run(jobs, song / MIDI_DIR, options or RunOptions())


def transcribe_all(song_dir: str | os.PathLike[str], options: RunOptions | None = None) -> dict[str, Any]:
    """Transcribe every supported stem the folder has (or that Stage 1 reported silent)."""
    song = _song_dir(song_dir)
    silent = stage1_silent_stems(song)
    found = [name for name in STEM_INSTRUMENTS if (song / f"{name}.wav").is_file() or name in silent]
    if not found:
        raise TranscriptionError(
            f"no supported stems in {song} (looked for {', '.join(f'{n}.wav' for n in STEM_INSTRUMENTS)})"
        )
    return transcribe_selected(song, found, options)


def transcribe_single(
    audio: str | os.PathLike[str], instruments: list[str] | None = None, options: RunOptions | None = None
) -> dict[str, Any]:
    """Transcribe one audio file to <its folder>/midi/<name>.mid (the original CLI mode)."""
    audio = Path(audio)
    if instruments is None:
        instruments = STEM_INSTRUMENTS.get(audio.stem)
    return _run([Job(audio.stem, audio, instruments)], audio.parent / MIDI_DIR, options or RunOptions())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe Stage 1 stems to MIDI with MuScriptor.")
    parser.add_argument("path", help="a stem file (outputs/<song>/guitar.wav) or a song folder (outputs/<song>)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stems", nargs="+", metavar="STEM",
                      help=f"stems to transcribe from the folder: {', '.join(STEM_INSTRUMENTS)}")
    mode.add_argument("--all", action="store_true", help="transcribe every supported stem in the folder")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=["small", "medium", "large"])
    parser.add_argument("--device", default=None, help="cpu or mps (default: MPS if available)")
    parser.add_argument("--instruments", default=None,
                        help="single-file mode: comma-separated MuScriptor groups (default: from the stem name)")
    parser.add_argument("--overwrite", action="store_true", help="redo stems that already have a MIDI file")
    parser.add_argument("--detect-tempo", action="store_true",
                        help="detect tempo and beats (downloads the Beat This checkpoint on first use)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    options = RunOptions(model_size=args.model, device=args.device, overwrite=args.overwrite,
                         detect_tempo=args.detect_tempo)
    path = Path(args.path)
    try:
        if args.stems or args.all:
            if args.instruments:
                parser.error("--instruments only applies to a single file")
            summary = transcribe_all(path, options) if args.all else transcribe_selected(path, args.stems, options)
        else:
            if path.is_dir():
                parser.error("a folder needs --stems or --all")
            if not path.is_file():
                raise TranscriptionError(f"{path} not found")
            instruments = None
            if args.instruments:
                instruments = [name.strip() for name in args.instruments.split(",") if name.strip()]
            summary = transcribe_single(path, instruments, options)
    except TranscriptionError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 1 if summary["counts"]["missing"] or summary["counts"]["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
