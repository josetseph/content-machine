"""Fetch Wattpad story-part text into a project script file."""

from __future__ import annotations

import gzip
import html
import re
import urllib.error
import urllib.request
from pathlib import Path

from content_machine.progress import current_reporter

_USER_AGENT = (
    "Mozilla/5.0 (compatible; content-machine/0.1; +https://github.com/josetseph/content-machine)"
)
_PART_ID_RE = re.compile(
    r"(?:https?://)?(?:www\.)?wattpad\.com/(?:api/v3/story_parts/)?(\d+)",
    re.IGNORECASE,
)


def parse_wattpad_part_id(url_or_id: str) -> int:
    """Extract a Wattpad story-part id from a URL or bare numeric id."""
    raw = url_or_id.strip()
    if raw.isdigit():
        return int(raw)
    match = _PART_ID_RE.search(raw)
    if not match:
        raise ValueError(
            f"Not a Wattpad story-part URL or id: {url_or_id!r}. "
            "Paste a chapter link like "
            "https://www.wattpad.com/632967598-some-title"
        )
    return int(match.group(1))


def _html_to_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", "\n", raw)
    text = html.unescape(text)
    text = text.replace("\ufeff", "").replace("\ufffc", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _fetch_page_bytes(part_id: int, page: int, *, timeout: float = 30.0) -> bytes:
    url = f"https://www.wattpad.com/apiv2/?m=storytext&id={part_id}&page={page}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept-Encoding": "gzip",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            encoding = (resp.headers.get("Content-Encoding") or "").lower()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Wattpad HTTP {exc.code} for part {part_id} page {page}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Wattpad network error: {exc.reason}") from exc

    if encoding == "gzip" or data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except OSError:
            pass
    return data


def fetch_wattpad_part_text(
    url_or_id: str,
    *,
    max_pages: int = 20,
    timeout: float = 30.0,
) -> tuple[int, str]:
    """Download all pages of a Wattpad part. Returns ``(part_id, cleaned_text)``."""
    part_id = parse_wattpad_part_id(url_or_id)
    pages: list[str] = []
    truncated = True
    reporter = current_reporter()
    with reporter.task(f"Wattpad fetch (up to {max_pages} pages)", total=max_pages):
        for page in range(1, max_pages + 1):
            raw = _fetch_page_bytes(part_id, page, timeout=timeout)
            if not raw:
                truncated = False
                reporter.update(completed=page - 1)
                break
            text = _html_to_text(raw.decode("utf-8", errors="replace"))
            if not text:
                truncated = False
                reporter.update(completed=page - 1)
                break
            pages.append(text)
            reporter.update(
                completed=page,
                description=f"Wattpad · page {page} ({len(text)} chars)",
            )
    if truncated:
        reporter.log(
            f"WARNING: Wattpad part {part_id} still returned text at page "
            f"{max_pages}; the script may be truncated mid-story. "
            "Raise max_pages if the part is longer."
        )

    if not pages:
        raise RuntimeError(
            f"No text returned for Wattpad part {part_id}. "
            "Check the link (must be a chapter/part URL, not only the story hub)."
        )

    body = "\n\n".join(pages).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    return part_id, "\n\n".join(paras) + "\n"


def write_wattpad_script(
    project_dir: Path,
    url_or_id: str,
    *,
    output_name: str = "script.txt",
) -> Path:
    """Fetch a Wattpad chapter and write it under the project directory."""
    project_dir = Path(project_dir)
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Not a project directory: {project_dir}")

    name = Path(output_name).name
    if not name:
        raise ValueError("output_name must be a filename like script.txt")
    dest = project_dir / name

    current_reporter().log(f"Fetching Wattpad chapter → {dest}…")
    part_id, text = fetch_wattpad_part_text(url_or_id)
    dest.write_text(text, encoding="utf-8")
    current_reporter().log(
        f"Wrote {dest} ({len(text)} chars, part_id={part_id})"
    )
    return dest
