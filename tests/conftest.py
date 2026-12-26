import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# name -> (extension, ffmpeg codec args)
FORMATS = {
    "mp3": (".mp3", ["-c:a", "libmp3lame", "-b:a", "128k"]),
    "wav": (".wav", ["-c:a", "pcm_s16le"]),
    "flac": (".flac", ["-c:a", "flac"]),
    "aac": (".m4a", ["-c:a", "aac", "-b:a", "128k"]),
    "alac": (".m4a", ["-c:a", "alac"]),
    "vorbis": (".ogg", ["-c:a", "vorbis", "-strict", "-2"]),
    "opus": (".opus", ["-c:a", "libopus", "-b:a", "96k"]),
}

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg is not installed"
)


def make_audio(path: Path, codec_args: list[str], *, seconds: float = 2, channels: int = 2) -> Path:
    """Write a short sine tone with FFmpeg (libsndfile for Vorbis, as FFmpeg's own encoder is stereo-only)."""
    if "vorbis" in codec_args:
        import numpy as np
        import soundfile as sf

        tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(int(48000 * seconds)) / 48000)
        sf.write(path, np.tile(tone[:, None], (1, channels)), 48000, format="OGG", subtype="VORBIS")
        return path
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-ac", str(channels), "-ar", "48000", *codec_args, str(path)],
        check=True,
    )
    return path


@pytest.fixture(scope="session")
def audio_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("audio")
