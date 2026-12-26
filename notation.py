"""Stage 3: MIDI -> sheet music PDFs with SimpleNotation, driven by Playwright.

Usage:
    python notation.py outputs/malibu_nights --stems guitar piano
    python notation.py outputs/malibu_nights --all
    python notation.py outputs/malibu_nights --stems vocals --target guitar
    python notation.py outputs/malibu_nights --stems guitar --notation tab
    python notation.py outputs/malibu_nights --all --package        # zip existing PDFs only

How it uses SimpleNotation (https://simplenotation.com/convert/midi-to-guitar-tab):
  * The converter page reads a MIDI file in the browser (nothing is uploaded) and downloads a
    PDF. It picks the notation from each track's General MIDI sound: guitar and bass get
    notation + TAB, channel 10 becomes a drum set, everything else gets standard notation.
  * Other notation (TAB only, or notation only, for guitar and bass) comes from the editor's
    instrument settings (Appearance: Staff / Tab), then Export > Quick PDF. Nothing is saved
    to SimpleNotation's server.
  * A target instrument is set by writing the stem's notes as one part with the target's
    General MIDI sound before import, which is what the converter reads.

One browser per run, one conversion at a time, with a pause between conversions.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import logging
import sys
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mido

log = logging.getLogger("notation")

CONVERTER_URL = "https://simplenotation.com/convert/midi-to-guitar-tab"
SHEETS_DIR = "sheets"
MIDI_DIR = "midi"
METADATA_FILE = "notation.json"
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_DELAY_S = 2.0  # pause between conversions, to keep automated use light
DRUM_CHANNEL = 9

# SMuFL code points SimpleNotation writes as text in its PDFs (verified on real exports).
G_CLEFS = {"", "", ""}  # treble, treble 8vb, treble 8va
F_CLEFS = {"", "", ""}  # bass, bass 8vb, bass 8va
C_CLEFS = {""}
PERCUSSION_CLEFS = {"", ""}
PITCHED_CLEFS = G_CLEFS | F_CLEFS | C_CLEFS


class NotationError(Exception):
    """A failure with a message meant for the user."""


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Instrument:
    name: str
    program: int | None  # General MIDI program (0-based); None for drums
    low: int  # lowest playable MIDI pitch
    high: int  # highest playable MIDI pitch
    max_polyphony: int
    notations: tuple[str, ...]  # supported notations; the first is the default
    strings: tuple[int, ...] = ()  # open-string pitches, low to high, for fretted instruments
    frets: int = 0
    max_span: int = 0  # widest fret stretch for one chord, open strings excluded

    @property
    def fretted(self) -> bool:
        return bool(self.strings)

    @property
    def default_notation(self) -> str:
        return self.notations[0]


INSTRUMENTS: dict[str, Instrument] = {
    # Standard tuning, 24 frets. MuScriptor writes clean electric guitar as program 26.
    "guitar": Instrument("guitar", 26, 40, 88, 6, ("combined", "tab", "standard"),
                         strings=(40, 45, 50, 55, 59, 64), frets=24, max_span=5),
    # 4-string bass, standard tuning, 24 frets.
    "bass": Instrument("bass", 33, 28, 67, 4, ("combined", "tab", "standard"),
                       strings=(28, 33, 38, 43), frets=24, max_span=5),
    "piano": Instrument("piano", 0, 21, 108, 10, ("standard",)),
    # One singer: monophonic, from a low bass E2 to a high soprano C6.
    "vocals": Instrument("vocals", 52, 40, 84, 1, ("standard",)),
    # General MIDI percussion keys; two hands and two feet.
    "drums": Instrument("drums", None, 27, 87, 4, ("percussion",)),
}
STEMS = tuple(INSTRUMENTS)  # the default workflow; "other" is a mix and is left out
NOTATIONS = ("default", "combined", "tab", "standard", "percussion")


def resolve_target(source: str, target: str | None) -> str:
    target = (target or source).lower()
    if source not in INSTRUMENTS:
        raise NotationError(f"unsupported stem '{source}'. Choose from: {', '.join(STEMS)}")
    if target not in INSTRUMENTS:
        raise NotationError(f"unsupported target '{target}'. Choose from: {', '.join(STEMS)}")
    if (source == "drums") != (target == "drums"):
        raise NotationError(f"{source} cannot be arranged for {target}: drums are unpitched")
    return target


def resolve_notation(target: str, notation: str | None) -> str:
    instrument = INSTRUMENTS[target]
    notation = (notation or "default").lower()
    if notation == "default":
        return instrument.default_notation
    if notation not in instrument.notations:
        raise NotationError(
            f"{notation} notation is not available for {target} (choose from: {', '.join(instrument.notations)})"
        )
    return notation


def pdf_filename(source: str, target: str, notation: str) -> str:
    """e.g. guitar_combined.pdf, guitar_tab.pdf, vocals_as_guitar_combined.pdf"""
    arrangement = source if source == target else f"{source}_as_{target}"
    return f"{arrangement}_{notation}.pdf"


# --------------------------------------------------------------------------- #
# MIDI: read, arrange for the target, check playability
# --------------------------------------------------------------------------- #


@dataclass
class Note:
    start: int  # ticks
    end: int
    pitch: int
    channel: int
    program: int


def read_midi(path: Path) -> tuple[mido.MidiFile, list[Note]]:
    """Parse a MIDI file into notes. Raises NotationError if it isn't valid MIDI."""
    try:
        mid = mido.MidiFile(str(path))
    except (OSError, EOFError, ValueError, KeyError, IndexError) as error:
        raise NotationError(f"{path.name} is not a valid MIDI file ({error})") from None
    notes: list[Note] = []
    for track in mid.tracks:
        now = 0
        program = {}
        sounding: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for msg in track:
            now += msg.time
            if msg.type == "program_change":
                program[msg.channel] = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                sounding.setdefault((msg.channel, msg.note), []).append((now, program.get(msg.channel, 0)))
            elif msg.type in ("note_off", "note_on"):
                starts = sounding.get((msg.channel, msg.note))
                if starts:
                    start, prog = starts.pop(0)
                    if now > start:
                        notes.append(Note(start, now, msg.note, msg.channel, prog))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return mid, notes


def _sounding_sets(notes: list[Note]) -> list[frozenset[int]]:
    """The set of pitches sounding at each distinct note start."""
    sets = []
    for onset in sorted({n.start for n in notes}):
        sets.append(frozenset(n.pitch for n in notes if n.start <= onset < n.end))
    return sets


def _chord_fits(chord: frozenset[int], instrument: Instrument) -> bool:
    """Whether a fretted instrument can hold these pitches at once: one string each, within a hand span."""
    pitches = sorted(chord)
    if len(pitches) > len(instrument.strings):
        return False
    for strings in itertools.permutations(range(len(instrument.strings)), len(pitches)):
        frets = [p - instrument.strings[s] for p, s in zip(pitches, strings)]
        if any(f < 0 or f > instrument.frets for f in frets):
            continue
        fretted = [f for f in frets if f > 0]
        if not fretted or max(fretted) - min(fretted) <= instrument.max_span:
            return True
    return False


def check_playability(notes: list[Note], target: str) -> dict[str, Any]:
    """Range, polyphony and (for guitar and bass) chord shapes, on the notes as they would be written."""
    instrument = INSTRUMENTS[target]
    out_of_range = [n.pitch for n in notes if not instrument.low <= n.pitch <= instrument.high]
    sets = _sounding_sets(notes)
    max_polyphony = max((len(s) for s in sets), default=0)
    unplayable_chords: list[list[int]] = []
    if instrument.fretted:
        for chord in sorted(set(sets), key=sorted):
            if len(chord) > 1 and not _chord_fits(chord, instrument):
                unplayable_chords.append(sorted(chord))
    issues = []
    if out_of_range:
        issues.append(f"{len(out_of_range)} notes outside {target} range "
                      f"{instrument.low}-{instrument.high} (lowest {min(out_of_range)}, highest {max(out_of_range)})")
    if max_polyphony > instrument.max_polyphony:
        issues.append(f"up to {max_polyphony} notes at once; {target} plays at most {instrument.max_polyphony}")
    if unplayable_chords:
        issues.append(f"{len(unplayable_chords)} chord shapes cannot be fretted (e.g. {unplayable_chords[0]})")
    pitches = [n.pitch for n in notes]
    return {
        "playable": not issues,
        "issues": issues,
        "pitch_range": [min(pitches), max(pitches)] if pitches else None,
        "max_polyphony": max_polyphony,
        "notes_out_of_range": len(out_of_range),
        "unplayable_chords": len(unplayable_chords),
    }


def best_octave_shift(notes: list[Note], target: str) -> int:
    """The octave shift (semitones) that leaves the fewest playability problems, preferring none."""

    def problems(shift: int) -> tuple[int, int]:
        shifted = [Note(n.start, n.end, n.pitch + shift, n.channel, n.program) for n in notes]
        check = check_playability(shifted, target)
        return check["notes_out_of_range"] + check["unplayable_chords"], abs(shift)

    return min((0, -12, 12, -24, 24), key=problems)


def arrange(mid: mido.MidiFile, notes: list[Note], source: str, target: str) -> tuple[bytes, list[Note], dict]:
    """Write the stem as one part for the target instrument. Returns (midi_bytes, notes, details)."""
    drums = target == "drums"
    part = [n for n in notes if (n.channel == DRUM_CHANNEL) == drums]
    if not part:
        raise NotationError("no notes for this instrument in the MIDI file")

    if drums:
        program, channel = 0, DRUM_CHANNEL
    elif source == target:  # keep e.g. acoustic vs distorted guitar
        program, channel = Counter(n.program for n in part).most_common(1)[0][0], 0
    else:
        program, channel = INSTRUMENTS[target].program, 0
    shift = 0 if source == target or drums else best_octave_shift(part, target)

    # One channel now, so a pitch can sound once at a time: cut the earlier note short.
    merged: list[Note] = []
    last: dict[int, Note] = {}
    for n in sorted(part, key=lambda n: (n.start, n.pitch)):
        note = Note(n.start, n.end, n.pitch + shift, channel, program)
        previous = last.get(note.pitch)
        if previous and previous.end > note.start:
            previous.end = note.start
        merged.append(note)
        last[note.pitch] = note
    merged = [n for n in merged if n.end > n.start]

    out = mido.MidiFile(type=1, ticks_per_beat=mid.ticks_per_beat)
    conductor = mido.MidiTrack()
    metas = []
    for track in mid.tracks:
        now = 0
        for msg in track:
            now += msg.time
            if msg.is_meta and msg.type in ("set_tempo", "time_signature", "key_signature", "marker"):
                metas.append((now, msg))
    now = 0
    for at, msg in sorted(metas, key=lambda m: m[0]):
        conductor.append(msg.copy(time=at - now))
        now = at
    out.tracks.append(conductor)

    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=target, time=0))
    if not drums:
        track.append(mido.Message("program_change", channel=channel, program=program, time=0))
    events = []
    for n in merged:
        events.append((n.start, 1, mido.Message("note_on", channel=channel, note=n.pitch, velocity=80)))
        events.append((n.end, 0, mido.Message("note_off", channel=channel, note=n.pitch, velocity=0)))
    now = 0
    for at, _, msg in sorted(events, key=lambda e: (e[0], e[1])):  # note-offs before note-ons
        track.append(msg.copy(time=at - now))
        now = at
    out.tracks.append(track)
    buffer = io.BytesIO()
    out.save(file=buffer)
    return buffer.getvalue(), merged, {"program": None if drums else program, "octave_shift": shift,
                                       "notes": len(merged)}


# --------------------------------------------------------------------------- #
# PDF validation
# --------------------------------------------------------------------------- #


def pdf_text(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [page.extract_text() or "" for page in PdfReader(path).pages]


def notation_features(text: str) -> dict[str, bool]:
    chars = set(text)
    return {
        "standard": bool(chars & PITCHED_CLEFS),
        "treble_clef": bool(chars & G_CLEFS),
        "bass_clef": bool(chars & F_CLEFS),
        "tab": "T A B" in text or "T\nA\nB" in text or "" in chars,
        "percussion": bool(chars & PERCUSSION_CLEFS),
    }


EXPECTED_FEATURES = {
    "combined": {"standard": True, "tab": True},
    "tab": {"standard": False, "tab": True},
    "standard": {"standard": True, "tab": False},
    "percussion": {"percussion": True, "tab": False},
}


def validate_pdf(path: Path, notation: str | None = None) -> dict[str, Any]:
    """Check the PDF is complete and readable, and that it shows the expected notation."""
    from pypdf.errors import PdfReadError

    data = path.read_bytes()
    problems = []
    if not data.startswith(b"%PDF-"):
        problems.append("no %PDF- header")
    if b"%%EOF" not in data[-1024:]:
        problems.append("no %%EOF trailer (truncated?)")
    pages: list[str] = []
    if not problems:
        try:
            pages = pdf_text(path)
        except (PdfReadError, ValueError) as error:
            problems.append(f"unreadable: {error}")
    if not problems and not pages:
        problems.append("no pages")
    text = "\n".join(pages)
    features = notation_features(text)
    verified = None
    if notation and text.strip():
        expected = EXPECTED_FEATURES[notation]
        verified = all(features[key] == value for key, value in expected.items())
        if not verified:
            found = ", ".join(k for k, v in features.items() if v) or "none"
            problems.append(f"expected {notation} notation, found {found}")
    return {"pdf_valid": not problems, "pdf_problems": problems, "bytes": len(data), "pages": len(pages),
            "notation_found": features, "notation_verified": verified}


# --------------------------------------------------------------------------- #
# Browser session
# --------------------------------------------------------------------------- #


class NotationSession:
    """One Chromium for a whole run. Conversions happen one at a time, each in a fresh tab."""

    def __init__(self, *, headless: bool = True, slow_mo: int = 0, timeout_s: float = DEFAULT_TIMEOUT_S,
                 delay_s: float = DEFAULT_DELAY_S):
        self.headless = headless
        self.slow_mo = slow_mo
        self.timeout_ms = timeout_s * 1000
        self.delay_s = delay_s
        self.launches = 0
        self.conversions = 0
        self._playwright = None
        self._browser = None
        self._context = None
        self._last_finished: float | None = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ensure_browser(self) -> None:
        from playwright.sync_api import sync_playwright

        if self._browser is not None and self._browser.is_connected():
            return
        self.close()  # a crashed browser is replaced, once per call
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.headless, slow_mo=self.slow_mo)
        self._context = self._browser.new_context(accept_downloads=True, viewport={"width": 1400, "height": 1000})
        self.launches += 1
        log.info("Started Chromium (%s)", "headless" if self.headless else "headed")

    def _pace(self) -> None:
        if self._last_finished is not None:
            wait = self.delay_s - (time.monotonic() - self._last_finished)
            if wait > 0:
                time.sleep(wait)

    def render(self, midi: Path, out: Path, *, staff: bool | None = None, tab: bool | None = None) -> dict:
        """Convert one MIDI file to a PDF at `out`. staff/tab None keeps SimpleNotation's default layout."""
        self._pace()
        self._ensure_browser()
        page = self._context.new_page()
        page.set_default_timeout(self.timeout_ms)
        try:
            started = time.perf_counter()
            page.goto(CONVERTER_URL, wait_until="domcontentloaded")
            file_input = page.locator('input[type="file"][accept*=".mid"]')
            file_input.wait_for(state="attached")
            page.get_by_role("button", name="Choose a file").wait_for(state="visible")
            page_load = time.perf_counter() - started

            converting = time.perf_counter()
            with page.expect_download() as first:
                file_input.set_input_files(str(midi))
            download = first.value
            if staff is not None or tab is not None:
                download = self._export_from_editor(page, staff, tab)
            if download.failure():
                raise NotationError(f"download failed: {download.failure()}")
            conversion = time.perf_counter() - converting
            part = out.with_name(out.name + ".part")
            download.save_as(part)
            return {"page_load_seconds": round(page_load, 2), "conversion_seconds": round(conversion, 2),
                    "part": part, "method": "converter" if staff is None and tab is None else "editor"}
        finally:
            page.close()
            self.conversions += 1
            self._last_finished = time.monotonic()

    def _export_from_editor(self, page, staff: bool | None, tab: bool | None):
        page.get_by_role("button", name="Open in the editor").click()
        instruments = page.get_by_role("button", name="Instruments").first
        instruments.wait_for()
        tour = page.get_by_role("button", name="Done for now")
        if tour.count() and tour.first.is_visible():
            tour.first.click()
        instruments.click()
        page.get_by_role("button", name="Edit", exact=True).last.click()
        dialog = page.get_by_role("dialog", name="Edit")
        if staff is not None:
            dialog.get_by_role("checkbox", name="Staff", exact=True).set_checked(staff)
        if tab is not None:
            dialog.get_by_role("checkbox", name="Tab", exact=True).set_checked(tab)
        dialog.get_by_role("button", name="Done").click()
        listing = page.get_by_role("dialog", name="Instruments")
        if listing.count():
            listing.get_by_role("button", name="Done").click()
        page.get_by_role("button", name="Export").first.click()
        with page.expect_download() as exported:
            page.get_by_role("menuitem", name="Quick PDF").click()
        return exported.value

    def close(self) -> None:
        for closer in (self._context, self._browser):
            try:
                if closer is not None:
                    closer.close()
            except Exception:  # already gone
                pass
        if self._playwright is not None:
            self._playwright.stop()
        self._playwright = self._browser = self._context = None


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #


@dataclass
class Options:
    target: str | None = None  # None: each stem's own instrument
    notation: str = "default"
    overwrite: bool = False
    allow_unplayable: bool = False
    headless: bool = True
    slow_mo: int = 0
    timeout_s: float = DEFAULT_TIMEOUT_S
    delay_s: float = DEFAULT_DELAY_S
    session: Any = field(default=None, repr=False)  # an open NotationSession to reuse


def _layout(target: str, notation: str) -> tuple[bool | None, bool | None]:
    """Editor Staff/Tab settings for a notation; (None, None) when the converter's default is it."""
    if notation == INSTRUMENTS[target].default_notation:
        return None, None
    return {"tab": (False, True), "standard": (True, False)}[notation]


def generate_sheet_music(session: NotationSession, song_dir: Path, source: str, target: str | None = None,
                         notation: str = "default", *, overwrite: bool = False,
                         allow_unplayable: bool = False) -> dict[str, Any]:
    """Turn <song>/midi/<source>.mid into <song>/sheets/<name>.pdf for the target and notation."""
    started = time.perf_counter()
    target = resolve_target(source, target)
    notation = resolve_notation(target, notation)
    sheets = song_dir / SHEETS_DIR
    out = sheets / pdf_filename(source, target, notation)
    midi = song_dir / MIDI_DIR / f"{source}.mid"
    result: dict[str, Any] = {"source": source, "target": target, "notation": notation,
                              "midi": str(midi), "pdf": str(out)}

    def done(status: str, **extra) -> dict[str, Any]:
        result.update(status=status, total_seconds=round(time.perf_counter() - started, 2), **extra)
        level = logging.INFO if status in ("converted", "exists") else logging.WARNING
        log.log(level, "%s: %s%s", out.name, status, f" ({extra['error']})" if "error" in extra else "")
        return result

    if not midi.is_file():
        return done("missing", error=f"{midi} not found")
    if out.exists() and not overwrite:
        existing = validate_pdf(out, notation)
        if existing["pdf_valid"]:
            return done("exists", **existing)
        log.info("%s exists but is not valid (%s); converting again", out.name, existing["pdf_problems"])

    try:
        mid, notes = read_midi(midi)
        midi_bytes, arranged, details = arrange(mid, notes, source, target)
    except NotationError as error:
        status = "empty" if "no notes" in str(error) else "invalid_midi"
        return done(status, error=str(error))
    playability = check_playability(arranged, target)
    result.update(arrangement=details, playability=playability, arrangement_valid=playability["playable"])
    if source != target and not playability["playable"] and not allow_unplayable:
        return done("unplayable", error="; ".join(playability["issues"]))

    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    sheets.mkdir(parents=True, exist_ok=True)
    staff, tab = _layout(target, notation)
    with tempfile.TemporaryDirectory() as work:
        upload = Path(work) / f"{out.stem}.mid"
        upload.write_bytes(midi_bytes)
        try:
            timing = session.render(upload, out, staff=staff, tab=tab)
        except PlaywrightTimeout as error:
            return done("timeout", error=f"no PDF within the time limit: {error.message.splitlines()[0]}")
        except (PlaywrightError, NotationError) as error:
            message = getattr(error, "message", str(error)).splitlines()[0]
            return done("failed", error=f"browser: {message}")

    part = timing.pop("part")
    check = validate_pdf(part, notation)
    if not check["pdf_valid"]:
        part.unlink(missing_ok=True)  # never replace a good PDF with a bad one
        return done("invalid_pdf", error="; ".join(check["pdf_problems"]), **timing, **check)
    part.replace(out)
    return done("converted", **timing, **check)


def _save_metadata(song_dir: Path, results: list[dict], summary: dict) -> Path:
    path = song_dir / SHEETS_DIR / METADATA_FILE
    try:
        metadata = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        metadata = {"song": song_dir.name, "pdfs": {}}
    for result in results:
        if result["status"] in ("converted", "exists"):
            metadata["pdfs"][Path(result["pdf"]).name] = result
    metadata["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata["last_run"] = {**summary, "results": results}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    tmp.replace(path)
    return path


def _song(song_dir) -> Path:
    path = Path(song_dir)
    if not path.is_dir():
        raise NotationError(f"{path} is not a song folder")
    return path


def convert_selected(song_dir, stems: list[str], options: Options | None = None) -> dict[str, Any]:
    """Convert the chosen stems one after another in one browser session."""
    options = options or Options()
    song = _song(song_dir)
    names = list(dict.fromkeys(s.strip().lower() for s in stems if s.strip()))
    if not names:
        raise NotationError("no stems selected")
    for name in names:  # fail fast on bad choices, before any browser starts
        target = resolve_target(name, options.target)
        resolve_notation(target, options.notation)

    started = time.perf_counter()
    own = options.session is None
    session = options.session or NotationSession(headless=options.headless, slow_mo=options.slow_mo,
                                                 timeout_s=options.timeout_s, delay_s=options.delay_s)
    try:
        results = [generate_sheet_music(session, song, name, options.target, options.notation,
                                        overwrite=options.overwrite, allow_unplayable=options.allow_unplayable)
                   for name in names]
    finally:
        if own:
            session.close()
    summary = {
        "song": song.name,
        "browser_launches": session.launches,
        "conversions": sum(r["status"] in ("converted", "invalid_pdf") for r in results),
        "conversion_seconds": round(sum(r.get("conversion_seconds", 0) for r in results), 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        "counts": dict(Counter(r["status"] for r in results)),
    }
    summary["metadata"] = str(_save_metadata(song, results, summary))
    summary["results"] = results
    return summary


def convert_single(song_dir, stem: str, options: Options | None = None) -> dict[str, Any]:
    return convert_selected(song_dir, [stem], options)


def convert_all(song_dir, options: Options | None = None) -> dict[str, Any]:
    """Convert every supported stem that has a MIDI file (other is left out)."""
    song = _song(song_dir)
    found = [s for s in STEMS if (song / MIDI_DIR / f"{s}.mid").is_file()]
    if not found:
        raise NotationError(f"no MIDI files for {', '.join(STEMS)} in {song / MIDI_DIR}")
    if options and options.target:  # a target applies only to stems that can be arranged for it
        found = [s for s in found if (s == "drums") == (options.target == "drums")]
    return convert_selected(song, found, options)


# --------------------------------------------------------------------------- #
# Packaging
# --------------------------------------------------------------------------- #


def package_selected(song_dir, stems: list[str], zip_path: Path | None = None) -> dict[str, Any]:
    """Zip the existing, valid PDFs made for these stems (as recorded in notation.json). Converts nothing."""
    song = _song(song_dir)
    names = [s.strip().lower() for s in stems]
    unknown = [n for n in names if n not in INSTRUMENTS]
    if unknown:
        raise NotationError(f"unsupported stem(s): {', '.join(unknown)}")
    sheets = song / SHEETS_DIR
    try:
        recorded = json.loads((sheets / METADATA_FILE).read_text())["pdfs"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        raise NotationError(f"no {METADATA_FILE} in {sheets}; convert some stems first") from None

    included, skipped = [], []
    for filename, entry in sorted(recorded.items()):
        if entry.get("source") not in names:
            continue
        pdf = sheets / filename
        if not pdf.is_file():
            skipped.append({"pdf": filename, "reason": "file missing"})
        elif not validate_pdf(pdf)["pdf_valid"]:
            skipped.append({"pdf": filename, "reason": "not a valid PDF"})
        else:
            included.append(filename)
    if not included:
        raise NotationError(f"no valid PDFs to package for {', '.join(names)}")

    label = "all" if set(names) == set(STEMS) else "_".join(names)
    zip_path = zip_path or sheets / f"{song.name}_sheets_{label}.zip"
    part = zip_path.with_name(zip_path.name + ".part")
    manifest = {"song": song.name, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "pdfs": {name: recorded[name] for name in included}}
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in included:
            archive.write(sheets / filename, arcname=f"{song.name}/{filename}")
        archive.writestr(f"{song.name}/manifest.json", json.dumps(manifest, indent=2, default=str))
    part.replace(zip_path)
    log.info("Packaged %d PDFs into %s", len(included), zip_path)
    return {"zip": str(zip_path), "pdfs": included, "skipped": skipped, "bytes": zip_path.stat().st_size}


def package_all(song_dir, zip_path: Path | None = None) -> dict[str, Any]:
    return package_selected(song_dir, list(STEMS), zip_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

OK_STATUSES = {"converted", "exists"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make sheet music PDFs from Stage 2 MIDI with SimpleNotation.")
    parser.add_argument("song_dir", help="a song folder, e.g. outputs/malibu_nights")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stems", nargs="+", metavar="STEM", help=f"stems to convert: {', '.join(STEMS)}")
    mode.add_argument("--all", action="store_true", help="every stem with a MIDI file (other is excluded)")
    parser.add_argument("--target", choices=STEMS, help="instrument to write for (default: the stem's own)")
    parser.add_argument("--notation", choices=NOTATIONS, default="default",
                        help="combined (notation + TAB), tab, standard or percussion; default suits the target")
    parser.add_argument("--overwrite", action="store_true", help="redo PDFs that already exist and are valid")
    parser.add_argument("--allow-unplayable", action="store_true",
                        help="convert an arrangement even if it fails the range/polyphony check")
    parser.add_argument("--package", action="store_true", help="only zip existing PDFs; convert nothing")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--slow-mo", type=int, default=0, help="ms between browser actions (with --headed)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per browser step")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_S, help="seconds between conversions")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        if args.package:
            result = package_all(args.song_dir) if args.all else package_selected(args.song_dir, args.stems)
            print(json.dumps(result, indent=2))
            return 0
        options = Options(target=args.target, notation=args.notation, overwrite=args.overwrite,
                          allow_unplayable=args.allow_unplayable, headless=not args.headed,
                          slow_mo=args.slow_mo, timeout_s=args.timeout, delay_s=args.delay)
        summary = convert_all(args.song_dir, options) if args.all else \
            convert_selected(args.song_dir, args.stems, options)
    except NotationError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, default=str))
    return 0 if all(r["status"] in OK_STATUSES for r in summary["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())
