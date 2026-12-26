"""Stage 1: audio source separation with the Disband API.

Usage:
    python separate.py inputs/song.mp3
    python separate.py inputs/song.mp3 --validate-only

A submitted job's ID is saved to outputs/<song_name>/job.json the moment Disband
accepts it, so running the same command again resumes that job instead of paying
for a new separation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

import disband
from disband import (
    APIError,
    AudioError,
    AuthenticationError,
    BusyError,
    Disband,
    DisbandError,
    NetworkError,
    NotFoundError,
    OutOfCreditsError,
    PermissionDeniedError,
    ServerError,
    WaitTimeoutError,
)

log = logging.getLogger("separate")

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_DIR / "outputs"

# MVP limits (Disband's free lane allows 100 MB and 10 minutes).
MAX_FILE_BYTES = 100_000_000
MAX_DURATION_SECONDS = 600.0
ALLOWED_CHANNELS = (1, 2)

# Codec names as FFprobe reports them, mapped to the format we accept.
SUPPORTED_CODECS = {
    "mp3": "MP3",
    "flac": "FLAC",
    "aac": "AAC",
    "alac": "ALAC",
    "vorbis": "Ogg Vorbis",
    "opus": "Opus",
}
# WAV holds linear PCM; FFprobe names it pcm_s16le, pcm_s24le, pcm_f32le and so on.
LINEAR_PCM = re.compile(r"pcm_[suf]\d+")

STEMS = [
    "vocals",
    "instrumental.guitar",
    "instrumental.piano",
    "instrumental.bass",
    "instrumental.drums",
    "instrumental.other",
]
OUTPUT_FORMAT = "wav"
STEM_FILENAMES = {
    "vocals": "vocals.wav",
    "instrumental.guitar": "guitar.wav",
    "instrumental.piano": "piano.wav",
    "instrumental.bass": "bass.wav",
    "instrumental.drums": "drums.wav",
    "instrumental.other": "other.wav",
}

DEFAULT_WAIT_TIMEOUT = 30 * 60  # seconds
JOB_FILE = "job.json"
METADATA_FILE = "metadata.json"
API_KEY_PLACEHOLDER = "your_api_key_here"


class SeparationError(Exception):
    """A failure with a message meant for the user."""


class InvalidAudioError(SeparationError):
    """The file was rejected locally, before anything was sent to Disband."""


class MissingAPIKeyError(SeparationError):
    """DISBAND_KEY isn't set."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def get_api_key() -> str:
    """Load DISBAND_KEY from .env (or the environment) and return it."""
    load_dotenv(PROJECT_DIR / ".env")
    key = (os.getenv("DISBAND_KEY") or "").strip()
    if not key or key == API_KEY_PLACEHOLDER:
        raise MissingAPIKeyError(
            "DISBAND_KEY is not set. Copy .env.example to .env and put your Disband API key in it."
        )
    return key


def make_client(api_key: str | None = None) -> Disband:
    return Disband(token=api_key or get_api_key())


# --------------------------------------------------------------------------- #
# 1. Local validation
# --------------------------------------------------------------------------- #


def _ffprobe(path: Path) -> dict[str, Any]:
    if shutil.which("ffprobe") is None:
        raise SeparationError("ffprobe was not found. Install FFmpeg (macOS: brew install ffmpeg).")
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=format_name,duration:stream=codec_type,codec_name,channels,duration",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as error:
        raise InvalidAudioError(f"{path.name}: ffprobe timed out reading the file") from error
    if result.returncode != 0:
        reason = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unreadable"
        raise InvalidAudioError(f"{path.name}: not a readable audio file ({reason})")
    return json.loads(result.stdout or "{}")


def validate_audio(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Check a file locally with FFprobe and return its details.

    Checks existence, size, the actual codec (not the extension), duration and channel count.
    Raises InvalidAudioError when the file must not be sent to Disband.
    """
    path = Path(path)
    if not path.exists():
        raise InvalidAudioError(f"{path}: file not found")
    if not path.is_file():
        raise InvalidAudioError(f"{path}: not a file")
    size = path.stat().st_size
    if size == 0:
        raise InvalidAudioError(f"{path.name}: file is empty")
    if size > MAX_FILE_BYTES:
        raise InvalidAudioError(
            f"{path.name}: {size / 1e6:.1f} MB is over the {MAX_FILE_BYTES / 1e6:.0f} MB limit"
        )

    probe = _ffprobe(path)
    audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise InvalidAudioError(f"{path.name}: no audio stream found")
    if len(audio_streams) > 1:
        raise InvalidAudioError(f"{path.name}: has {len(audio_streams)} audio streams, expected 1")
    stream = audio_streams[0]

    codec = stream.get("codec_name", "")
    if LINEAR_PCM.match(codec):
        fmt = "WAV"
    elif codec in SUPPORTED_CODECS:
        fmt = SUPPORTED_CODECS[codec]
    else:
        supported = "MP3, WAV, FLAC, AAC, ALAC, Ogg Vorbis, Opus"
        raise InvalidAudioError(f"{path.name}: codec '{codec}' is not supported ({supported})")

    channels = stream.get("channels")
    if channels not in ALLOWED_CHANNELS:
        raise InvalidAudioError(f"{path.name}: {channels} channels; only mono or stereo is supported")

    duration_raw = probe.get("format", {}).get("duration") or stream.get("duration")
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError):
        raise InvalidAudioError(f"{path.name}: could not read the duration") from None
    if duration <= 0:
        raise InvalidAudioError(f"{path.name}: duration is zero")
    if duration > MAX_DURATION_SECONDS:
        raise InvalidAudioError(
            f"{path.name}: {duration / 60:.1f} min is over the {MAX_DURATION_SECONDS / 60:.0f} min limit"
        )

    return {
        "path": str(path),
        "filename": path.name,
        "size_bytes": size,
        "format": fmt,
        "codec": codec,
        "container": probe.get("format", {}).get("format_name"),
        "duration_seconds": round(duration, 3),
        "channels": channels,
    }


# --------------------------------------------------------------------------- #
# 2. Disband calls
# --------------------------------------------------------------------------- #


def submit_separation(client: Disband, path: str | os.PathLike[str]) -> disband.Separation:
    """POST /separations once. This is the paid call: it is never retried here.

    The SDK itself only retries a create on 429 busy, which happens before anything is charged.
    """
    return client.separations.create(path, stems=STEMS, formats=OUTPUT_FORMAT, name=Path(path).name)


def get_separation_status(client: Disband, separation_id: str) -> disband.Separation:
    """GET /separations/{id} as it is now."""
    return client.separations.get(separation_id)


def wait_for_separation(
    client: Disband, separation_id: str, timeout: float | None = DEFAULT_WAIT_TIMEOUT
) -> disband.Separation:
    """Long-poll until the separation is ready or failed, logging each status change.

    Returns the final state (Ready or Failed). Raises WaitTimeoutError after `timeout` seconds;
    the job keeps running on Disband's side and can be resumed.
    """
    state = None
    for state in client.separations.watch(separation_id, timeout=timeout):
        if state.status == "queued" and getattr(state, "position", None):
            log.info("Status: queued (position %s)", state.position)
        else:
            log.info("Status: %s", state.status)
    return state


def find_recent_separation(client: Disband, name: str, since: datetime) -> str | None:
    """Look for a separation of `name` created after `since`. Used after a submit got no clear answer."""
    since = since - timedelta(minutes=5)  # allow for clock skew
    for separation in client.separations.list():  # newest first
        if separation.created_at < since:
            break
        if separation.name == name:
            return separation.id
    return None


# --------------------------------------------------------------------------- #
# 3. Outputs
# --------------------------------------------------------------------------- #


def song_name(path: str | os.PathLike[str]) -> str:
    name = re.sub(r"[^\w.-]+", "_", Path(path).stem).strip("._")
    return name or "song"


def stem_filename(stem_id: str) -> str:
    return STEM_FILENAMES.get(stem_id, stem_id.replace(".", "_") + "." + OUTPUT_FORMAT)


def download_stems(client: Disband, separation: disband.Ready, out_dir: Path) -> dict[str, Any]:
    """Download every non-silent stem to out_dir. Files already downloaded in full are skipped.

    Returns {"files": {stem: filename}, "silent": [...], "failed": {stem: reason}, "latency": seconds}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    silent: list[str] = []
    failed: dict[str, str] = {}
    started = time.monotonic()

    for stem_id, stem_files in separation.stems.items():
        if stem_files.silent:
            log.info("%s: silent, nothing to download", stem_id)
            silent.append(stem_id)
            continue
        file = getattr(stem_files, OUTPUT_FORMAT, None)
        if file is None:
            failed[stem_id] = f"no {OUTPUT_FORMAT} file in the result"
            continue
        target = out_dir / stem_filename(stem_id)
        if target.exists() and target.stat().st_size == file.bytes:
            log.info("%s: already downloaded", stem_id)
            files[stem_id] = target.name
            continue
        try:
            client.download(file, target)  # writes <target>.part, then renames
        except NotFoundError:
            failed[stem_id] = "download link expired (files are deleted about 1 hour after the job ends)"
        except DisbandError as error:
            failed[stem_id] = f"{type(error).__name__}: {error}"
        else:
            log.info("%s: saved %s", stem_id, target.name)
            files[stem_id] = target.name

    for stem_id in STEMS:
        if stem_id not in separation.stems:
            failed.setdefault(stem_id, "not in the result")

    return {"files": files, "silent": silent, "failed": failed, "latency": time.monotonic() - started}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def save_metadata(out_dir: Path, metadata: dict[str, Any]) -> Path:
    path = out_dir / METADATA_FILE
    _write_json(path, metadata)
    return path


# --------------------------------------------------------------------------- #
# 4. The pipeline
# --------------------------------------------------------------------------- #


def _submit_or_resume(
    client: Disband, info: dict[str, Any], out_dir: Path, *, separation_id: str | None, new: bool
) -> dict[str, Any]:
    """Return the job record, submitting a paid separation only when there is no job to resume."""
    job_path = out_dir / JOB_FILE
    job = _read_json(job_path)

    if separation_id:
        job = {
            "separation_id": separation_id,
            "original_filename": info["filename"],
            "size_bytes": info["size_bytes"],
            "submitted_at": time.time(),
            "status": "resumed_by_id",
        }
        _write_json(job_path, job)
        return job

    if job and not new:
        if job.get("original_filename") != info["filename"] or job.get("size_bytes") != info["size_bytes"]:
            raise SeparationError(
                f"{job_path} belongs to a different file ({job.get('original_filename')}). "
                "Rename the input or pass --new to start a new paid separation."
            )
        if job.get("status") == "failed":
            raise SeparationError(
                f"The last job {job.get('separation_id')} failed ({job.get('error')}). "
                "Pass --new to submit again (this is charged)."
            )
        if job.get("separation_id"):
            log.info("Resuming existing job %s (no new charge)", job["separation_id"])
            return job
        if job.get("status") in ("submitting", "submit_unknown"):
            # An earlier submit was interrupted or got no clear answer: look for it before paying again.
            since = datetime.fromtimestamp(job["submit_started_at"], timezone.utc)
            found = find_recent_separation(client, info["filename"], since)
            if found:
                log.info("Found the earlier submission %s, resuming it", found)
                job.update(separation_id=found, status="submitted")
                _write_json(job_path, job)
                return job
            log.info("No earlier submission found on Disband; submitting now")

    job = {
        "separation_id": None,
        "original_filename": info["filename"],
        "size_bytes": info["size_bytes"],
        "submit_started_at": time.time(),
        "status": "submitting",
    }
    _write_json(job_path, job)
    log.info("Submitting %s for separation (this uses credits)", info["filename"])
    try:
        separation = submit_separation(client, info["path"])
    except (NetworkError, ServerError) as error:
        # No clear answer: the separation may or may not exist (and be charged).
        job["status"] = "submit_unknown"
        _write_json(job_path, job)
        try:
            found = find_recent_separation(
                client, info["filename"], datetime.fromtimestamp(job["submit_started_at"], timezone.utc)
            )
        except DisbandError:
            found = None
        if not found:
            raise SeparationError(
                f"Submitting got no clear answer ({type(error).__name__}: {error}). No new separation was "
                "found. Run the same command again later; it checks Disband before submitting again."
            ) from error
        separation_id_found = found
        log.info("The submission did go through: %s", separation_id_found)
        job.update(separation_id=separation_id_found, status="submitted", submitted_at=time.time())
        _write_json(job_path, job)
        return job
    except APIError:
        # A 4xx answer means nothing was created or charged.
        job_path.unlink(missing_ok=True)
        raise

    job.update(
        separation_id=separation.id,
        status="submitted",
        submitted_at=time.time(),
        charge=getattr(separation, "charge", None),
    )
    _write_json(job_path, job)
    log.info("Separation ID: %s (saved to %s)", separation.id, job_path)
    return job


def separate_audio(
    path: str | os.PathLike[str],
    *,
    client: Disband | None = None,
    output_root: str | os.PathLike[str] = OUTPUT_ROOT,
    timeout: float | None = DEFAULT_WAIT_TIMEOUT,
    separation_id: str | None = None,
    new: bool = False,
) -> dict[str, Any]:
    """Validate, submit (or resume), wait, download and write metadata. Returns the metadata."""
    total_started = time.time()
    info = validate_audio(path)
    log.info(
        "Valid: %s, %s, %.1f s, %d ch, %.1f MB",
        info["filename"], info["format"], info["duration_seconds"], info["channels"], info["size_bytes"] / 1e6,
    )
    out_dir = Path(output_root) / song_name(path)
    own_client = client is None
    client = client or make_client()
    try:
        return _run(client, info, out_dir, timeout=timeout, separation_id=separation_id, new=new,
                    total_started=total_started)
    finally:
        if own_client:
            client.close()


def _run(client, info, out_dir, *, timeout, separation_id, new, total_started) -> dict[str, Any]:
    job = _submit_or_resume(client, info, out_dir, separation_id=separation_id, new=new)
    sid = job["separation_id"]
    job_path = out_dir / JOB_FILE

    try:
        state = wait_for_separation(client, sid, timeout=timeout)
    except WaitTimeoutError as error:
        raise SeparationError(
            f"Still {error.separation.status} after {timeout:.0f} s. Job {sid} keeps running; "
            "run the same command again to resume it without a new charge."
        ) from error
    except NotFoundError as error:
        raise SeparationError(
            f"Job {sid} no longer exists on Disband (its files expire about 1 hour after it ends). "
            f"Pass --new to submit again (this is charged)."
        ) from error
    ready_at = time.time()
    started = job.get("submitted_at") or job.get("submit_started_at") or total_started
    processing_latency = max(0.0, ready_at - started)

    metadata: dict[str, Any] = {
        "separation_id": sid,
        "original_filename": info["filename"],
        "input_format": info["format"],
        "duration_seconds": info["duration_seconds"],
        "credits_consumed": getattr(state, "charge", None),
        "upload_latency_seconds": (
            round(job["submitted_at"] - job["submit_started_at"], 2)
            if job.get("submitted_at") and job.get("submit_started_at") else None
        ),
        "processing_latency_seconds": round(processing_latency, 2),
        "download_latency_seconds": None,
        "total_latency_seconds": None,
        "status": state.status,
        "requested_stems": STEMS,
        "output_format": OUTPUT_FORMAT,
        "available_stems": [],
        "silent_stems": [],
        "failed_stems": {},
        "files": {},
        "created_at": state.created_at,
        "expires_at": state.expires_at,
    }

    if state.status == "failed":
        problem = state.problem
        metadata["error"] = {"type": problem.type, "detail": problem.detail}
        metadata["total_latency_seconds"] = round(time.time() - started, 2)
        save_metadata(out_dir, metadata)
        job.update(status="failed", error=problem.type)
        _write_json(job_path, job)
        refund = " Credits were returned." if problem.type in ("internal", "capacity", "timeout") else ""
        raise SeparationError(f"Separation {sid} failed: {problem.type} ({problem.detail}).{refund}")

    metadata["duration_seconds"] = state.duration
    result = download_stems(client, state, out_dir)
    metadata.update(
        download_latency_seconds=round(result["latency"], 2),
        total_latency_seconds=round(time.time() - started, 2),
        available_stems=list(result["files"]),
        silent_stems=result["silent"],
        failed_stems=result["failed"],
        files=result["files"],
        status="ready" if not result["failed"] else "partial",
    )
    save_metadata(out_dir, metadata)
    job.update(status=metadata["status"])
    _write_json(job_path, job)

    if result["failed"]:
        details = "; ".join(f"{k}: {v}" for k, v in result["failed"].items())
        raise SeparationError(
            f"Some stems were not downloaded ({details}). Run the same command again to retry "
            "the downloads for this job (no new charge)."
        )
    return metadata


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _explain(error: Exception) -> str:
    if isinstance(error, OutOfCreditsError):
        return f"Not enough credits for this separation; nothing was charged. ({error})"
    if isinstance(error, AuthenticationError):
        return f"Disband rejected the API key. Check DISBAND_KEY in .env. ({error.type})"
    if isinstance(error, PermissionDeniedError):
        return f"Disband refused the request: {error}"
    if isinstance(error, BusyError):
        return f"Rate limited: too many separations or uploads at once. Try again in a minute. ({error})"
    if isinstance(error, AudioError):
        return f"Disband could not use this audio: {error}"
    if isinstance(error, NetworkError):
        return f"Network error talking to Disband: {error}"
    return str(error)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split a song into six stems with Disband.")
    parser.add_argument("audio", help="path to an MP3, WAV, FLAC, AAC, ALAC, Ogg Vorbis or Opus file")
    parser.add_argument("--validate-only", action="store_true", help="check the file locally, call no API")
    parser.add_argument("--timeout", type=float, default=DEFAULT_WAIT_TIMEOUT,
                        help=f"seconds to wait for the job (default {DEFAULT_WAIT_TIMEOUT})")
    parser.add_argument("--resume", metavar="SEPARATION_ID", help="resume this existing job instead of submitting")
    parser.add_argument("--new", action="store_true", help="ignore a saved job and submit again (charged)")
    parser.add_argument("--output-dir", default=str(OUTPUT_ROOT), help="root folder for outputs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        if args.validate_only:
            info = validate_audio(args.audio)
            print(json.dumps(info, indent=2))
            return 0
        metadata = separate_audio(
            args.audio, output_root=args.output_dir, timeout=args.timeout, separation_id=args.resume, new=args.new
        )
    except (SeparationError, DisbandError) as error:
        print(f"Error: {_explain(error)}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir) / song_name(args.audio)
    print(f"Done: {len(metadata['available_stems'])} stems in {out_dir}"
          + (f" ({len(metadata['silent_stems'])} silent)" if metadata["silent_stems"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
