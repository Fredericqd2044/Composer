"""Stage 2 transcription modes with a fake MuScriptor model: no weights, no inference, no network."""

import io
import json

import mido
import numpy as np
import pytest
import soundfile as sf

import transcribe
from transcribe import RunOptions, STEM_INSTRUMENTS

SR = 16000


def write_wav(path, silent=False, seconds=2.0):
    t = np.arange(int(SR * seconds)) / SR
    audio = np.zeros_like(t) if silent else 0.3 * np.sin(2 * np.pi * 220 * t)
    sf.write(path, np.stack([audio, audio], 1), SR)
    return path


def fake_midi(program=26, pitches=(52, 55, 59)):
    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.Message("program_change", program=program, time=0))
    for pitch in pitches:
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    buffer = io.BytesIO()
    mid.save(file=buffer)
    return buffer.getvalue()


class FakeModel:
    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = set(fail_on)

    def transcribe_and_postprocess(self, audio, instruments=None, detect_tempo="best-effort"):
        self.calls.append({"audio": audio, "instruments": instruments, "detect_tempo": detect_tempo})
        if any(name in audio for name in self.fail_on):
            raise RuntimeError("boom")
        return fake_midi(), None


@pytest.fixture
def fake(monkeypatch):
    """Replace model loading with a counter around one FakeModel."""
    state = {"loads": 0, "model": FakeModel()}

    def load_model(size, device=None):
        state["loads"] += 1
        return state["model"], 0.01

    monkeypatch.setattr(transcribe, "load_model", load_model)
    monkeypatch.setattr(transcribe, "resolve_device", lambda requested=None: "cpu")
    return state


@pytest.fixture
def song(tmp_path):
    """A Stage 1 folder with all six stems."""
    folder = tmp_path / "outputs" / "song"
    folder.mkdir(parents=True)
    for name in ("vocals", "guitar", "piano", "bass", "drums", "other"):
        write_wav(folder / f"{name}.wav")
    return folder


def by_stem(summary):
    return {r["stem"]: r for r in summary["stems"]}


# --- selection ------------------------------------------------------------------------------


def test_single_selection(song, fake):
    summary = transcribe.transcribe_selected(song, ["guitar"])
    assert list(by_stem(summary)) == ["guitar"]
    assert by_stem(summary)["guitar"]["status"] == "transcribed"
    assert by_stem(summary)["guitar"]["midi_valid"] is True
    assert (song / "midi" / "guitar.mid").is_file()
    assert (song / "midi" / "guitar.json").is_file()
    assert not (song / "midi" / "piano.mid").exists()
    call = fake["model"].calls[0]
    assert call["instruments"] == STEM_INSTRUMENTS["guitar"]  # instrument-specific condition
    assert call["detect_tempo"] is False


def test_multiple_selection(song, fake):
    summary = transcribe.transcribe_selected(song, ["guitar", "piano"])
    assert [r["stem"] for r in summary["stems"]] == ["guitar", "piano"]  # in the order asked, one by one
    assert [c["instruments"] for c in fake["model"].calls] == [STEM_INSTRUMENTS["guitar"],
                                                               STEM_INSTRUMENTS["piano"]]
    assert summary["counts"]["transcribed"] == 2
    for r in summary["stems"]:
        assert r["inference_seconds"] >= 0
    assert summary["total_seconds"] >= summary["inference_seconds"]
    saved = json.loads((song / "midi" / "summary.json").read_text())
    assert saved["counts"]["transcribed"] == 2


def test_selection_is_case_insensitive_and_deduplicated(song, fake):
    summary = transcribe.transcribe_selected(song, ["Guitar", "guitar"])
    assert len(summary["stems"]) == 1


def test_unknown_stem_rejected_before_loading(song, fake):
    with pytest.raises(transcribe.TranscriptionError, match="unsupported stem"):
        transcribe.transcribe_selected(song, ["guitar", "kazoo"])
    assert fake["loads"] == 0


def test_all_instruments(song, fake):
    summary = transcribe.transcribe_all(song)
    assert [r["stem"] for r in summary["stems"]] == list(STEM_INSTRUMENTS)  # other.wav is not included
    assert summary["counts"]["transcribed"] == 5
    for name in STEM_INSTRUMENTS:
        assert (song / "midi" / f"{name}.mid").is_file()
    assert not (song / "midi" / "other.mid").exists()


def test_all_with_only_some_stems(tmp_path, fake):
    folder = tmp_path / "partial"
    folder.mkdir()
    write_wav(folder / "bass.wav")
    write_wav(folder / "drums.wav")
    summary = transcribe.transcribe_all(folder)
    assert [r["stem"] for r in summary["stems"]] == ["bass", "drums"]


def test_all_with_no_stems(tmp_path, fake):
    with pytest.raises(transcribe.TranscriptionError, match="no supported stems"):
        transcribe.transcribe_all(tmp_path)


# --- missing and silent stems ---------------------------------------------------------------


def test_missing_stem(song, fake):
    (song / "piano.wav").unlink()
    summary = transcribe.transcribe_selected(song, ["guitar", "piano"])
    assert by_stem(summary)["piano"]["status"] == "missing"
    assert by_stem(summary)["guitar"]["status"] == "transcribed"
    assert summary["counts"]["missing"] == 1
    assert transcribe.main([str(song), "--stems", "piano", "--overwrite"]) == 1  # missing -> exit 1


def test_silent_wav_skipped_without_loading_model(song, fake):
    write_wav(song / "piano.wav", silent=True)
    summary = transcribe.transcribe_selected(song, ["piano"])
    assert by_stem(summary)["piano"]["status"] == "silent"
    assert fake["loads"] == 0
    assert not (song / "midi" / "piano.mid").exists()


def test_stage1_silent_stem_without_file(song, fake):
    (song / "piano.wav").unlink()
    (song / "metadata.json").write_text(json.dumps({"silent_stems": ["instrumental.piano"]}))
    summary = transcribe.transcribe_all(song)
    assert by_stem(summary)["piano"]["status"] == "silent"
    assert summary["counts"]["missing"] == 0


# --- model reuse and existing outputs -------------------------------------------------------


def test_model_loaded_once_for_many_stems(song, fake):
    summary = transcribe.transcribe_all(song)
    assert fake["loads"] == 1
    assert summary["model_loads"] == 1
    assert len(fake["model"].calls) == 5


def test_model_not_loaded_when_nothing_to_do(song, fake):
    transcribe.transcribe_selected(song, ["guitar"])
    summary = transcribe.transcribe_selected(song, ["guitar"])
    assert by_stem(summary)["guitar"]["status"] == "exists"
    assert fake["loads"] == 1  # only the first run loaded it


def test_preloaded_model_is_reused(song, fake):
    model = FakeModel()
    summary = transcribe.transcribe_selected(song, ["guitar", "bass"], RunOptions(model=model))
    assert fake["loads"] == 0 and len(model.calls) == 2
    assert summary["model_loads"] == 0


def test_existing_midi_preserved_by_default(song, fake):
    (song / "midi").mkdir()
    (song / "midi" / "guitar.mid").write_bytes(b"keep me")
    summary = transcribe.transcribe_selected(song, ["guitar", "bass"])
    assert by_stem(summary)["guitar"]["status"] == "exists"
    assert (song / "midi" / "guitar.mid").read_bytes() == b"keep me"
    assert by_stem(summary)["bass"]["status"] == "transcribed"

    transcribe.transcribe_selected(song, ["guitar"], RunOptions(overwrite=True))
    assert (song / "midi" / "guitar.mid").read_bytes() != b"keep me"


def test_one_failed_stem_does_not_stop_the_rest(song, fake):
    fake["model"].fail_on = {"piano"}
    summary = transcribe.transcribe_selected(song, ["guitar", "piano", "bass"])
    assert [r["status"] for r in summary["stems"]] == ["transcribed", "failed", "transcribed"]
    assert "boom" in by_stem(summary)["piano"]["error"]


# --- instruments and MIDI validation --------------------------------------------------------


def test_stem_instruments_exist_in_installed_muscriptor():
    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES

    for names in STEM_INSTRUMENTS.values():
        assert all(name in MT3_FULL_PLUS_GROUP_NAMES for name in names)
        transcribe.check_instrument_names(names)


def test_bad_instrument_name_rejected(song, fake):
    with pytest.raises(transcribe.TranscriptionError, match="unknown MuScriptor instrument"):
        transcribe.transcribe_single(song / "guitar.wav", ["banjo_deluxe"])
    assert fake["loads"] == 0


def test_validate_midi_flags_problems():
    ok = transcribe.validate_midi(fake_midi(), 10, STEM_INSTRUMENTS["guitar"])
    assert ok["midi_valid"] and ok["notes"] == 3
    wrong = transcribe.validate_midi(fake_midi(program=0, pitches=(20,)), 10, STEM_INSTRUMENTS["guitar"])
    assert not wrong["midi_valid"]
    assert any("not in the requested" in p for p in wrong["midi_problems"])
    assert any("guitar range" in p for p in wrong["midi_problems"])
    empty = transcribe.validate_midi(fake_midi(pitches=()), 10, None)
    assert empty["midi_problems"] == ["no notes"]


@pytest.mark.parametrize("stem,program", [("bass", 33), ("piano", 0), ("piano", 4), ("vocals", 52),
                                          ("guitar", 29)])
def test_validate_midi_accepts_each_stems_programs(stem, program):
    result = transcribe.validate_midi(fake_midi(program=program, pitches=(48, 52)), 10, STEM_INSTRUMENTS[stem])
    assert result["midi_valid"], result["midi_problems"]


def test_validate_midi_drums():
    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)
    for pitch in (36, 38, 42):
        track.append(mido.Message("note_on", channel=9, note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", channel=9, note=pitch, velocity=0, time=60))
    buffer = io.BytesIO()
    mid.save(file=buffer)
    drums = transcribe.validate_midi(buffer.getvalue(), 10, ["drums"])
    assert drums["midi_valid"] and drums["drum_notes"] == 3
    as_bass = transcribe.validate_midi(buffer.getvalue(), 10, STEM_INSTRUMENTS["bass"])
    assert any("drums were not requested" in p for p in as_bass["midi_problems"])


def test_muscriptor_stdout_is_redirected(song, fake, capsys):
    class Chatty(FakeModel):
        def transcribe_and_postprocess(self, audio, **kw):
            print("[muscriptor] progress")
            return super().transcribe_and_postprocess(audio, **kw)

    fake["model"] = Chatty()
    transcribe.main([str(song), "--stems", "guitar"])
    out = capsys.readouterr()
    json.loads(out.out)  # stdout is pure JSON
    assert "[muscriptor] progress" in out.err


# --- CLI ------------------------------------------------------------------------------------


def test_cli_single_file_still_works(song, fake, capsys):
    assert transcribe.main([str(song / "guitar.wav")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stems"][0]["status"] == "transcribed"
    assert fake["model"].calls[0]["instruments"] == STEM_INSTRUMENTS["guitar"]


def test_cli_single_file_other_is_unconstrained(song, fake):
    assert transcribe.main([str(song / "other.wav")]) == 0
    assert fake["model"].calls[0]["instruments"] is None


def test_cli_stems(song, fake, capsys):
    assert transcribe.main([str(song), "--stems", "guitar", "piano"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["stem"] for r in out["stems"]] == ["guitar", "piano"]
    assert fake["loads"] == 1


def test_cli_all(song, fake, capsys):
    assert transcribe.main([str(song), "--all"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["transcribed"] == 5
    assert fake["loads"] == 1


def test_cli_folder_needs_a_mode(song, fake):
    with pytest.raises(SystemExit):
        transcribe.main([str(song)])
