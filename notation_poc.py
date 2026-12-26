"""Stage 3 proof of concept: MIDI -> sheet music + guitar TAB PDF via SimpleNotation, driven by Playwright.

Usage:
    python notation_poc.py                       # headed: watch the browser do it
    python notation_poc.py --headless            # no window
    python notation_poc.py --midi outputs/<song>/midi/guitar.mid --out outputs/<song>/sheets/guitar.pdf

SimpleNotation's converter runs in the browser ("nothing is uploaded"); this script only
automates what a person would do on https://simplenotation.com/convert/midi-to-guitar-tab:
pick the file, wait for the PDF download. One conversion per run, no parallel requests.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

PROJECT_DIR = Path(__file__).resolve().parent
CONVERTER_URL = "https://simplenotation.com/convert/midi-to-guitar-tab"
DEFAULT_MIDI = PROJECT_DIR / "outputs" / "malibu_nights" / "midi" / "guitar.mid"
CONVERSION_TIMEOUT_MS = 120_000


class NotationError(Exception):
    """A failure with a message meant for the user."""


def validate_pdf(path: Path) -> dict[str, Any]:
    """Check the file is a real, readable PDF with notation in it."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    data = path.read_bytes()
    problems = []
    if not data.startswith(b"%PDF-"):
        problems.append("no %PDF- header")
    if b"%%EOF" not in data[-1024:]:
        problems.append("no %%EOF trailer (truncated?)")
    pages = 0
    text = ""
    try:
        reader = PdfReader(path)
        pages = len(reader.pages)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except PdfReadError as error:
        problems.append(f"unreadable: {error}")
    if pages == 0:
        problems.append("no pages")
    has_tab = "TAB" in text or "T\nA\nB" in text
    return {
        "pdf_valid": not problems,
        "pdf_problems": problems,
        "bytes": len(data),
        "pages": pages,
        "pdf_version": data[5:8].decode(errors="replace"),
        "has_tab_label": has_tab,
        "text_sample": " ".join(text.split())[:200],
    }


def convert(midi: Path, out: Path, *, headless: bool, slow_mo: int, hold: float) -> dict[str, Any]:
    """Open the converter, give it the MIDI file, and save the PDF it downloads."""
    started = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=headless, slow_mo=slow_mo)
        try:
            context = browser.new_context(accept_downloads=True)
            page = context.new_page()

            page_started = time.perf_counter()
            page.goto(CONVERTER_URL, wait_until="domcontentloaded")
            file_input = page.locator('input[type="file"][accept*=".mid"]')
            file_input.wait_for(state="attached", timeout=30_000)
            page.get_by_role("button", name="Choose a file").wait_for(state="visible", timeout=30_000)
            page_load_seconds = time.perf_counter() - page_started

            # The PDF downloads by itself once the conversion finishes.
            conversion_started = time.perf_counter()
            with page.expect_download(timeout=CONVERSION_TIMEOUT_MS) as download_info:
                file_input.set_input_files(str(midi))
            download = download_info.value
            conversion_seconds = time.perf_counter() - conversion_started

            if download.failure():
                raise NotationError(f"download failed: {download.failure()}")
            tmp = out.with_suffix(".pdf.part")
            download.save_as(tmp)
            tmp.replace(out)
            suggested = download.suggested_filename

            screenshot = out.with_suffix(".png")
            page.screenshot(path=str(screenshot), full_page=False)
            if not headless and hold > 0:
                page.wait_for_timeout(hold * 1000)  # leave the result on screen to look at
        except PlaywrightTimeout as error:
            raise NotationError(
                f"SimpleNotation did not produce a PDF within {CONVERSION_TIMEOUT_MS / 1000:.0f} s "
                f"(the page may have changed): {error.message.splitlines()[0]}"
            ) from None
        finally:
            browser.close()

    validation = validate_pdf(out)
    return {
        "input": str(midi),
        "pdf": str(out),
        "screenshot": str(screenshot),
        "suggested_filename": suggested,
        "mode": "headless" if headless else "headed",
        "page_load_seconds": round(page_load_seconds, 2),
        "conversion_seconds": round(conversion_seconds, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        **validation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert a MIDI file to a notation + TAB PDF with SimpleNotation.")
    parser.add_argument("--midi", type=Path, default=DEFAULT_MIDI)
    parser.add_argument("--out", type=Path, default=None,
                        help="PDF path (default: <song>/sheets/<stem>.pdf next to the midi folder)")
    parser.add_argument("--headless", action="store_true", help="run without a browser window")
    parser.add_argument("--slow-mo", type=int, default=250, help="ms between browser actions (headed mode)")
    parser.add_argument("--hold", type=float, default=5.0, help="seconds to keep the window open at the end")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing PDF")
    args = parser.parse_args(argv)

    midi = args.midi
    out = args.out or midi.parent.parent / "sheets" / f"{midi.stem}.pdf"
    if not midi.is_file():
        print(f"Error: {midi} not found", file=sys.stderr)
        return 1
    if out.exists() and not args.overwrite:
        print(f"Error: {out} already exists (use --overwrite or --out)", file=sys.stderr)
        return 1

    try:
        result = convert(midi, out, headless=args.headless,
                         slow_mo=0 if args.headless else args.slow_mo, hold=args.hold)
    except (NotationError, PlaywrightError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["pdf_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
