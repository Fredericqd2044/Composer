"""Stage 3 notation with a fake browser session: no Chromium, no network, no SimpleNotation requests."""

import io
import json
import zipfile
from pathlib import Path

import mido
import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from pypdf import PdfWriter

import notation
from notation import Options


# --- fixtures -------------------------------------------------------------------------------


def write_midi(path, notes, program=None, channel=0):
    """notes: (start_beat, length_beats, pitch). One track, 480 ticks per beat."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    if program is not None:
        track.append(mido.Message("program_change", channel=channel, program=program, time=0))
    events = []
    for start, length, pitch in notes:
        events.append((int(start * 480), 1, mido.Message("note_on", channel=channel, note=pitch, velocity=80)))
        events.append((int((start + length) * 480), 0, mido.Message("note_off", channel=channel, note=pitch)))
    now = 0
    for at, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
        track.append(msg.copy(time=at - now))
        now = at
    mid.save(str(path))
    return path


MELODY = [(i, 1, p) for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62])]


@pytest.fixture
def song(tmp_path):
    folder = tmp_path / "outputs" / "song"
    midi = folder / "midi"
    midi.mkdir(parents=True)
    write_midi(midi / "guitar.mid", [(0, 1, 52), (0, 1, 59), (1, 1, 64)], program=26)
    write_midi(midi / "bass.mid", [(i, 1, 40) for i in range(4)], program=33)
    write_midi(midi / "piano.mid", [(0, 2, 48), (0, 2, 60), (0, 2, 64), (2, 2, 67)], program=0)
    write_midi(midi / "vocals.mid", MELODY, program=52)
    write_midi(midi / "drums.mid", [(i / 2, 0.1, 36 if i % 2 == 0 else 42) for i in range(8)], channel=9)
    write_midi(midi / "other.mid", MELODY, program=80)
    return folder


def blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# Text SimpleNotation's PDFs carry for each notation (clef glyphs and the TAB label).
TEXT = {"combined": " T A B", "tab": "T\nA\nB 3 5", "standard": " ",
        "percussion": " "}


@pytest.fixture(autouse=True)
def fake_pdf_text(monkeypatch):
    """PDF text by notation, read from the filename the fake session wrote."""

    def pdf_text(path):
        name = Path(path).name.replace(".part", "")
        for key, text in TEXT.items():
            if name.endswith(f"_{key}.pdf"):
                return [text]
        return [" T A B"]

    monkeypatch.setattr(notation, "pdf_text", pdf_text)


class FakeSession:
    def __init__(self, fail=None, data=None):
        self.calls = []
        self.launches = 1
        self.fail = fail or {}  # source -> exception
        self.data = data

    def render(self, midi, out, *, staff=None, tab=None):
        self.calls.append({"midi": Path(midi), "out": Path(out), "staff": staff, "tab": tab,
                           "uploaded": mido.MidiFile(str(midi))})
        for source, error in self.fail.items():
            if out.name.startswith(source):
                raise error
        part = out.with_name(out.name + ".part")
        part.write_bytes(self.data if self.data is not None else blank_pdf())
        return {"page_load_seconds": 0.1, "conversion_seconds": 0.2, "part": part,
                "method": "converter" if staff is None and tab is None else "editor"}

    def close(self):
        pass


@pytest.fixture
def session():
    return FakeSession()


def by_source(summary):
    return {(r["source"], r["target"]): r for r in summary["results"]}


def programs(mid):
    return {m.program for t in mid.tracks for m in t if m.type == "program_change"}


# --- selection ------------------------------------------------------------------------------


def test_convert_single(song, session):
    summary = notation.convert_single(song, "guitar", Options(session=session))
    result = summary["results"][0]
    assert result["status"] == "converted"
    assert Path(result["pdf"]) == song / "sheets" / "guitar_combined.pdf"
    assert (song / "sheets" / "guitar_combined.pdf").is_file()
    assert result["pages"] == 1 and result["bytes"] > 0 and result["notation_verified"] is True
    assert result["conversion_seconds"] == 0.2
    assert session.calls[0]["staff"] is None and session.calls[0]["tab"] is None  # converter default


def test_convert_multiple_sequentially_in_one_session(song, session):
    summary = notation.convert_selected(song, ["guitar", "piano"], Options(session=session))
    assert [r["source"] for r in summary["results"]] == ["guitar", "piano"]
    assert [c["out"].name for c in session.calls] == ["guitar_combined.pdf", "piano_standard.pdf"]
    assert summary["counts"] == {"converted": 2}


def test_one_browser_session_per_run(song, monkeypatch):
    made = []

    class Counting(FakeSession):
        def __init__(self, **kwargs):
            super().__init__()
            made.append(self)

    monkeypatch.setattr(notation, "NotationSession", Counting)
    notation.convert_all(song)
    assert len(made) == 1 and len(made[0].calls) == 5


def test_convert_all_excludes_other(song, session):
    summary = notation.convert_all(song, Options(session=session))
    assert [r["source"] for r in summary["results"]] == list(notation.STEMS)
    assert not any("other" in c["out"].name for c in session.calls)
    names = sorted(p.name for p in (song / "sheets").glob("*.pdf"))
    assert names == ["bass_combined.pdf", "drums_percussion.pdf", "guitar_combined.pdf",
                     "piano_standard.pdf", "vocals_standard.pdf"]


def test_other_is_rejected(song, session):
    with pytest.raises(notation.NotationError, match="unsupported stem 'other'"):
        notation.convert_selected(song, ["other"], Options(session=session))


def test_convert_all_without_midi(tmp_path, session):
    with pytest.raises(notation.NotationError, match="no MIDI files"):
        notation.convert_all(tmp_path, Options(session=session))


# --- targets and playability ----------------------------------------------------------------


def test_vocals_as_guitar(song, session):
    summary = notation.convert_selected(song, ["vocals"], Options(target="guitar", session=session))
    result = summary["results"][0]
    assert result["status"] == "converted" and result["arrangement_valid"] is True
    assert Path(result["pdf"]).name == "vocals_as_guitar_combined.pdf"
    uploaded = session.calls[0]["uploaded"]
    assert programs(uploaded) == {26}  # written as a guitar part, which is what gets TAB
    assert any(m.type == "track_name" and m.name == "guitar" for t in uploaded.tracks for m in t)


def test_unplayable_arrangement_is_not_converted(song, session):
    # seven-note chords cannot be played on six strings
    write_midi(song / "midi" / "piano.mid", [(0, 2, p) for p in (48, 52, 55, 60, 64, 67, 72)], program=0)
    summary = notation.convert_selected(song, ["piano"], Options(target="guitar", session=session))
    result = summary["results"][0]
    assert result["status"] == "unplayable"
    assert "at most 6" in result["error"]
    assert session.calls == []  # no request for an arrangement we know is wrong

    summary = notation.convert_selected(song, ["piano"], Options(target="guitar", allow_unplayable=True,
                                                                 session=session))
    assert summary["results"][0]["status"] == "converted"
    assert summary["results"][0]["arrangement_valid"] is False


def test_own_instrument_is_converted_even_with_warnings(song, session):
    write_midi(song / "midi" / "vocals.mid", [(0, 1, 60), (0, 1, 64)], program=52)  # two voices at once
    result = notation.convert_single(song, "vocals", Options(session=session))["results"][0]
    assert result["status"] == "converted"
    assert result["arrangement_valid"] is False and "at most 1" in result["playability"]["issues"][0]


@pytest.mark.parametrize("source,target", [("vocals", "drums"), ("drums", "guitar")])
def test_drums_and_pitched_do_not_mix(song, session, source, target):
    with pytest.raises(notation.NotationError, match="unpitched"):
        notation.convert_selected(song, [source], Options(target=target, session=session))
    assert session.calls == []


def test_octave_shift_brings_low_part_into_range(song, session):
    write_midi(song / "midi" / "bass.mid", [(i, 1, p) for i, p in enumerate([28, 31, 33, 35])], program=33)
    result = notation.convert_selected(song, ["bass"], Options(target="guitar", session=session))["results"][0]
    assert result["arrangement"]["octave_shift"] == 12
    assert result["status"] == "converted"


def test_chord_shapes():
    guitar = notation.INSTRUMENTS["guitar"]
    assert notation._chord_fits(frozenset({40, 47, 52}), guitar)  # E5 power chord
    assert notation._chord_fits(frozenset({40, 45, 50, 55, 59, 64}), guitar)  # all open strings
    assert not notation._chord_fits(frozenset({41, 42}), guitar)  # a semitone apart, low: one string
    assert notation._chord_fits(frozenset({40, 88}), guitar)  # open low E + fret 24: open strings need no stretch
    assert not notation._chord_fits(frozenset({41, 88}), guitar)  # fret 1 + fret 24: a 23-fret stretch


def test_duplicate_notes_across_programs_are_merged(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=480)
    for program, channel in ((32, 0), (33, 1)):  # the same line twice, as MuScriptor writes bass
        track = mido.MidiTrack()
        track.append(mido.Message("program_change", channel=channel, program=program, time=0))
        track.append(mido.Message("note_on", channel=channel, note=40, velocity=80, time=0))
        track.append(mido.Message("note_off", channel=channel, note=40, time=480))
        mid.tracks.append(track)
    mid.save(str(tmp_path / "bass.mid"))
    parsed, notes = notation.read_midi(tmp_path / "bass.mid")
    _, merged, details = notation.arrange(parsed, notes, "bass", "bass")
    assert len(notes) == 2 and len(merged) == 1 and details["notes"] == 1


# --- notation modes and filenames -----------------------------------------------------------


@pytest.mark.parametrize("mode,staff,tab", [("combined", None, None), ("tab", False, True),
                                            ("standard", True, False)])
def test_guitar_notation_modes(song, session, mode, staff, tab):
    result = notation.convert_single(song, "guitar", Options(notation=mode, session=session))["results"][0]
    assert result["status"] == "converted" and result["notation_verified"] is True
    assert (session.calls[0]["staff"], session.calls[0]["tab"]) == (staff, tab)
    assert Path(result["pdf"]).name == f"guitar_{mode}.pdf"


@pytest.mark.parametrize("stem,mode", [("piano", "tab"), ("vocals", "combined"), ("drums", "standard")])
def test_notation_not_available(song, session, stem, mode):
    with pytest.raises(notation.NotationError, match="not available"):
        notation.convert_single(song, stem, Options(notation=mode, session=session))


def test_wrong_notation_in_pdf_is_caught(song, monkeypatch, session):
    monkeypatch.setattr(notation, "pdf_text", lambda path: [" only a staff"])
    result = notation.convert_single(song, "guitar", Options(notation="tab", session=session))["results"][0]
    assert result["status"] == "invalid_pdf" and "expected tab" in result["error"]
    assert not (song / "sheets" / "guitar_tab.pdf").exists()


def test_filenames():
    assert notation.pdf_filename("guitar", "guitar", "combined") == "guitar_combined.pdf"
    assert notation.pdf_filename("vocals", "guitar", "tab") == "vocals_as_guitar_tab.pdf"


def test_notation_features():
    assert notation.notation_features(" T A B")["tab"]
    assert notation.notation_features("")["bass_clef"]
    assert notation.notation_features("")["percussion"]
    assert not notation.notation_features("")["standard"]


# --- missing, invalid, failures -------------------------------------------------------------


def test_missing_midi(song, session):
    (song / "midi" / "piano.mid").unlink()
    summary = notation.convert_selected(song, ["guitar", "piano"], Options(session=session))
    assert by_source(summary)[("piano", "piano")]["status"] == "missing"
    assert by_source(summary)[("guitar", "guitar")]["status"] == "converted"


def test_invalid_midi(song, session):
    (song / "midi" / "guitar.mid").write_bytes(b"not a midi file at all")
    result = notation.convert_single(song, "guitar", Options(session=session))["results"][0]
    assert result["status"] == "invalid_midi"
    assert session.calls == []


def test_midi_without_notes(song, session):
    write_midi(song / "midi" / "guitar.mid", [], program=26)
    assert notation.convert_single(song, "guitar", Options(session=session))["results"][0]["status"] == "empty"


def test_timeout_browser_failure_and_partial_success(song):
    session = FakeSession(fail={"piano": PlaywrightTimeout("Timeout 120000ms exceeded"),
                                "bass": PlaywrightError("Target page, context or browser has been closed")})
    summary = notation.convert_all(song, Options(session=session))
    statuses = {r["source"]: r["status"] for r in summary["results"]}
    assert statuses == {"guitar": "converted", "bass": "failed", "piano": "timeout",
                        "vocals": "converted", "drums": "converted"}
    assert "browser" in by_source(summary)[("bass", "bass")]["error"]


def test_broken_download_never_replaces_a_good_pdf(song):
    notation.convert_single(song, "guitar", Options(session=FakeSession()))
    good = (song / "sheets" / "guitar_combined.pdf").read_bytes()
    result = notation.convert_single(song, "guitar", Options(overwrite=True, session=FakeSession(data=b"junk")))
    assert result["results"][0]["status"] == "invalid_pdf"
    assert (song / "sheets" / "guitar_combined.pdf").read_bytes() == good
    assert not list((song / "sheets").glob("*.part"))


# --- existing outputs and metadata ----------------------------------------------------------


def test_existing_valid_pdf_is_kept(song, session):
    notation.convert_single(song, "guitar", Options(session=session))
    again = FakeSession()
    result = notation.convert_single(song, "guitar", Options(session=again))["results"][0]
    assert result["status"] == "exists" and again.calls == []
    notation.convert_single(song, "guitar", Options(overwrite=True, session=again))
    assert len(again.calls) == 1


def test_existing_broken_pdf_is_redone(song, session):
    (song / "sheets").mkdir()
    (song / "sheets" / "guitar_combined.pdf").write_bytes(b"half a file")
    result = notation.convert_single(song, "guitar", Options(session=session))["results"][0]
    assert result["status"] == "converted" and len(session.calls) == 1


def test_metadata_is_consolidated_across_runs(song, session):
    notation.convert_single(song, "guitar", Options(session=session))
    notation.convert_single(song, "vocals", Options(target="guitar", session=session))
    metadata = json.loads((song / "sheets" / "notation.json").read_text())
    assert set(metadata["pdfs"]) == {"guitar_combined.pdf", "vocals_as_guitar_combined.pdf"}
    entry = metadata["pdfs"]["guitar_combined.pdf"]
    for key in ("status", "pages", "bytes", "conversion_seconds", "total_seconds", "notation_verified"):
        assert key in entry
    assert metadata["last_run"]["results"][0]["source"] == "vocals"


# --- packaging ------------------------------------------------------------------------------


def test_package_selected_and_all(song, session):
    notation.convert_all(song, Options(session=session))
    notation.convert_single(song, "vocals", Options(target="guitar", session=session))
    (song / "sheets" / "stray.pdf").write_bytes(blank_pdf())  # not made by notation.py: left out
    calls = len(session.calls)

    selected = notation.package_selected(song, ["guitar", "vocals"])
    assert sorted(selected["pdfs"]) == ["guitar_combined.pdf", "vocals_as_guitar_combined.pdf",
                                        "vocals_standard.pdf"]
    with zipfile.ZipFile(selected["zip"]) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("song/manifest.json"))
    assert "song/guitar_combined.pdf" in names and "song/stray.pdf" not in names
    assert set(manifest["pdfs"]) == set(selected["pdfs"])

    everything = notation.package_all(song)
    assert len(everything["pdfs"]) == 6 and everything["zip"].endswith("song_sheets_all.zip")
    assert len(session.calls) == calls  # packaging converts nothing


def test_package_skips_missing_files(song, session):
    notation.convert_selected(song, ["guitar", "bass"], Options(session=session))
    (song / "sheets" / "bass_combined.pdf").unlink()
    result = notation.package_selected(song, ["guitar", "bass"])
    assert result["pdfs"] == ["guitar_combined.pdf"]
    assert result["skipped"] == [{"pdf": "bass_combined.pdf", "reason": "file missing"}]


def test_package_without_metadata(song):
    with pytest.raises(notation.NotationError, match="convert some stems first"):
        notation.package_all(song)


# --- CLI ------------------------------------------------------------------------------------


@pytest.fixture
def cli_session(monkeypatch):
    made = []

    def factory(**kwargs):
        made.append(FakeSession())
        return made[-1]

    monkeypatch.setattr(notation, "NotationSession", factory)
    return made


def test_cli_stems(song, cli_session, capsys):
    assert notation.main([str(song), "--stems", "guitar", "piano"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in out["results"]] == ["converted", "converted"]


def test_cli_all_then_package(song, cli_session, capsys):
    assert notation.main([str(song), "--all"]) == 0
    capsys.readouterr()
    assert notation.main([str(song), "--all", "--package"]) == 0
    assert json.loads(capsys.readouterr().out)["zip"].endswith("song_sheets_all.zip")
    assert len(cli_session) == 1  # --package started no browser


def test_cli_target(song, cli_session, capsys):
    assert notation.main([str(song), "--stems", "vocals", "--target", "guitar"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["pdf"].endswith("vocals_as_guitar_combined.pdf")


def test_cli_exit_code_on_partial_failure(song, cli_session):
    (song / "midi" / "piano.mid").unlink()
    assert notation.main([str(song), "--stems", "guitar", "piano"]) == 1


def test_cli_needs_a_mode(song):
    with pytest.raises(SystemExit):
        notation.main([str(song)])
