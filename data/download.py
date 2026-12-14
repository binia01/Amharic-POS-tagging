"""
Download the two corpora for the Amharic HMM POS tagger into data/raw/.

    WIC   Walta Information Center corpus: about 200k tokens from 1,065 news
          articles, manually POS-tagged, in vertical format (wic.vert.gz).
          Source: LINDAT/CLARIAH-CZ, http://hdl.handle.net/11234/1-2593
          Cite:   Rychly, P. (2016). Amharic WIC Corpus. LINDAT/CLARIAH-CZ.

    GPAC  General-Purpose Amharic Corpus: about 1 GB of untagged text,
          stored as a single line (GPAC.txt).
          Source: the Google Drive copy shared for the course (the authors'
                  repo, github.com/Fanpoliti/GPAC, has no download yet).
          Cite:   Gereme et al. (2021). Information 12(1):20,
                  doi:10.3390/info12010020

Every file is checked against a known size and checksum before it is used,
so a truncated or wrong download is never picked up silently. Downloads go
to a ".part" file first and resume if the connection drops: run the command
again to continue.

Usage, from the project root:
    python -m data.download                       # both corpora
    python -m data.download --only wic            # only WIC (1.3 MB)
    python -m data.download --from "C:/Users/me/Downloads"
                                                  # copy files you already have
    python -m data.download --dest D:/corpora     # save somewhere else

From code:
    from data.download import ensure_wic, ensure_gpac
    wic_path = ensure_wic()     # downloads only if the file is missing

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterator, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = PROJECT_ROOT / "data" / "raw"

USER_AGENT = "Mozilla/5.0 (Amharic-HMM-POS-tagger corpus downloader)"
CHUNK_SIZE = 1 << 20          # 1 MiB
TIMEOUT = 60                  # seconds per network read


class CorpusError(RuntimeError):
    """Raised when a corpus cannot be obtained or fails verification."""


@dataclass(frozen=True)
class Corpus:
    key: str
    filename: str
    size: int                 # exact size in bytes
    hash_name: str            # hashlib algorithm name
    hash_value: str           # expected hex digest
    page: str                 # where to download it by hand
    url_source: Callable[[], Iterator[str]]


# --------------------------------------------------------------------------
# WIC (LINDAT/CLARIAH-CZ, DSpace 7)
# --------------------------------------------------------------------------

LINDAT_API = "https://lindat.mff.cuni.cz/repository/server/api"
WIC_ITEM_UUID = "eecea27e-7313-4993-9a8f-7616e9e69e62"
WIC_FALLBACK_URLS = [
    "https://lindat.mff.cuni.cz/repository/bitstream/handle/11234/1-2593/wic.vert.gz?sequence=1",
    "https://lindat.mff.cuni.cz/repository/xmlui/bitstream/handle/11234/1-2593/wic.vert.gz?sequence=1&isAllowed=y",
]


def _get_json(url: str) -> dict:
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(req, timeout=TIMEOUT) as resp:
        return json.load(resp)


def _lindat_bitstream_url(item_uuid: str, filename: str) -> Optional[str]:
    """Ask the repository's REST API for the file's current download link."""
    bundles = _get_json(f"{LINDAT_API}/core/items/{item_uuid}/bundles")
    for bundle in bundles.get("_embedded", {}).get("bundles", []):
        if bundle.get("name") != "ORIGINAL":
            continue
        listing = _get_json(bundle["_links"]["bitstreams"]["href"])
        for bitstream in listing.get("_embedded", {}).get("bitstreams", []):
            if bitstream.get("name") == filename:
                return bitstream["_links"]["content"]["href"]
    return None


def _wic_urls() -> Iterator[str]:
    try:
        url = _lindat_bitstream_url(WIC_ITEM_UUID, "wic.vert.gz")
        if url:
            yield url
    except (HTTPError, URLError, OSError, ValueError, KeyError) as exc:
        print(f"  LINDAT API lookup failed ({exc}); trying direct links")
    yield from WIC_FALLBACK_URLS


# --------------------------------------------------------------------------
# GPAC (Google Drive)
# --------------------------------------------------------------------------

GPAC_DRIVE_ID = "1jEOAORylTBAiNKes_JerD6gFF7cnLFyr"


def _gpac_urls() -> Iterator[str]:
    # confirm=t skips Drive's "too large to scan for viruses" page.
    yield "https://drive.usercontent.google.com/download?" + urlencode(
        {"id": GPAC_DRIVE_ID, "export": "download", "confirm": "t"})
    yield "https://drive.google.com/uc?" + urlencode(
        {"id": GPAC_DRIVE_ID, "export": "download"})


WIC = Corpus(
    key="wic",
    filename="wic.vert.gz",
    size=1_300_976,
    hash_name="md5",
    hash_value="fce181efd29e144d6ae8ccac4ab481ba",    # MD5 published by LINDAT
    page="http://hdl.handle.net/11234/1-2593",
    url_source=_wic_urls,
)

GPAC = Corpus(
    key="gpac",
    filename="GPAC.txt",
    size=1_063_098_071,
    hash_name="sha256",
    hash_value="977706859188f7598ca97a29d7203d86926c11ede591fba31915c74ae9eabcfa",
    page=f"https://drive.google.com/file/d/{GPAC_DRIVE_ID}/view",
    url_source=_gpac_urls,
)

CORPORA = {c.key: c for c in (WIC, GPAC)}


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

def _hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _problem(path: Path, corpus: Corpus) -> Optional[str]:
    """Return a description of what is wrong with the file, or None if it is good."""
    size = path.stat().st_size
    if size != corpus.size:
        return f"size is {size:,} bytes, expected {corpus.size:,}"
    actual = _hash_file(path, corpus.hash_name)
    if actual != corpus.hash_value:
        return f"{corpus.hash_name} is {actual}, expected {corpus.hash_value}"
    return None


def _stamp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.verified")


def _stamp_value(path: Path, corpus: Corpus) -> str:
    st = path.stat()
    return f"{corpus.hash_name}={corpus.hash_value} size={st.st_size} mtime_ns={st.st_mtime_ns}"


def _is_verified(path: Path, corpus: Corpus) -> bool:
    """True if the file was hashed before and has not changed since."""
    stamp = _stamp_path(path)
    try:
        return stamp.read_text(encoding="ascii").strip() == _stamp_value(path, corpus)
    except OSError:
        return False


def _mark_verified(path: Path, corpus: Corpus) -> None:
    try:
        _stamp_path(path).write_text(_stamp_value(path, corpus) + "\n", encoding="ascii")
    except OSError:
        pass   # the stamp only saves time; missing it is harmless


# --------------------------------------------------------------------------
# Downloading
# --------------------------------------------------------------------------

class _HtmlPage(Exception):
    """The server sent a web page instead of the file."""

    def __init__(self, html: str, url: str) -> None:
        super().__init__(url)
        self.html = html
        self.url = url


class _DriveFormParser(HTMLParser):
    """Finds the download form on Google Drive's large-file warning page."""

    def __init__(self) -> None:
        super().__init__()
        self.action: Optional[str] = None
        self.fields: dict = {}
        self._in_form = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form" and self.action is None and (
                a.get("id") == "download-form" or "download" in (a.get("action") or "")):
            self.action = a.get("action")
            self._in_form = True
        elif tag == "input" and self._in_form and a.get("type") == "hidden" and a.get("name"):
            self.fields[a["name"]] = a.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self._in_form = False


def _confirm_url_from_html(html: str, base_url: str) -> Optional[str]:
    parser = _DriveFormParser()
    parser.feed(html)
    if not parser.action:
        return None
    return urljoin(base_url, parser.action) + "?" + urlencode(parser.fields)


def _format_mb(n: int) -> str:
    return f"{n / 1_048_576:,.1f} MB"


def _fetch(url: str, part: Path, expected_size: int) -> None:
    """Download url into part, resuming from whatever part already holds."""
    have = part.stat().st_size if part.exists() else 0
    if have > expected_size:          # leftover from something else
        part.unlink()
        have = 0
    if have == expected_size:
        return

    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        resp = urlopen(Request(url, headers=headers), timeout=TIMEOUT)
    except HTTPError as exc:
        if exc.code == 416 and have:  # range not satisfiable: start over
            part.unlink()
            return _fetch(url, part, expected_size)
        raise

    with resp:
        if "text/html" in resp.headers.get("Content-Type", "").lower():
            body = resp.read(4_000_000).decode("utf-8", "replace")
            raise _HtmlPage(body, resp.geturl())

        if have and resp.status == 206:
            mode = "ab"
            print(f"  resuming at {_format_mb(have)}")
        else:
            mode, have = "wb", 0

        done = have
        started = last = time.monotonic()
        with open(part, mode) as out:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last >= 0.5:
                    last = now
                    rate = (done - have) / max(now - started, 1e-6)
                    print(f"\r  {_format_mb(done)} / {_format_mb(expected_size)}"
                          f" ({100 * done / expected_size:5.1f}%)"
                          f"  {_format_mb(int(rate))}/s   ", end="", flush=True)
        print(f"\r  {_format_mb(done)} / {_format_mb(expected_size)} (100.0%)"
              + " " * 20)


def _copy_resumable(source: Path, part: Path) -> None:
    """Copy source into part, continuing from whatever part already holds."""
    total = source.stat().st_size
    have = part.stat().st_size if part.exists() else 0
    if have > total:
        part.unlink()
        have = 0
    if have:
        print(f"  resuming copy at {_format_mb(have)}")
    with open(source, "rb") as src, open(part, "ab" if have else "wb") as out:
        src.seek(have)
        shutil.copyfileobj(src, out, CHUNK_SIZE)


def _download(url: str, part: Path, corpus: Corpus) -> None:
    try:
        _fetch(url, part, corpus.size)
    except _HtmlPage as page:
        confirm = _confirm_url_from_html(page.html, page.url)
        if not confirm:
            raise CorpusError(f"{url} returned a web page instead of the file")
        print("  following Google Drive's download confirmation")
        try:
            _fetch(confirm, part, corpus.size)
        except _HtmlPage:
            raise CorpusError(
                "Google Drive kept returning a web page; the file may have hit "
                "its download quota or no longer be shared") from None


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def ensure(corpus: Corpus, dest: Path = DEFAULT_DEST,
           local_dir: Optional[Path] = None, verify: bool = True) -> Path:
    """Make sure the corpus file is in dest and return its path.

    The file is used as-is if it is already there and verified, copied from
    local_dir if a copy exists there, and downloaded otherwise.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / corpus.filename
    part = dest / (corpus.filename + ".part")

    # 1. Already there?
    if target.exists():
        if not verify or _is_verified(target, corpus):
            print(f"[{corpus.key}] already present: {target}")
            return target
        print(f"[{corpus.key}] checking existing {target.name} ...")
        problem = _problem(target, corpus)
        if problem is None:
            _mark_verified(target, corpus)
            print(f"[{corpus.key}] already present and verified: {target}")
            return target
        raise CorpusError(
            f"{target} exists but its {problem}. Delete it and run this again.")

    # 2. Copy from a folder the user already downloaded into.
    if local_dir is not None:
        source = Path(local_dir) / corpus.filename
        if source.exists():
            print(f"[{corpus.key}] copying {source}")
            _copy_resumable(source, part)
            problem = _problem(part, corpus) if verify else None
            if problem:
                part.unlink()
                raise CorpusError(f"{source} does not match the expected file: its {problem}")
            os.replace(part, target)
            if verify:
                _mark_verified(target, corpus)
            print(f"[{corpus.key}] ready: {target}")
            return target
        print(f"[{corpus.key}] not found in {local_dir}; downloading instead")

    # 3. Download, trying each known link in turn.
    errors: List[str] = []
    for url in corpus.url_source():
        print(f"[{corpus.key}] downloading {corpus.filename} ({_format_mb(corpus.size)})")
        print(f"  from {url}")
        try:
            _download(url, part, corpus)
        except (CorpusError, HTTPError, URLError, OSError) as exc:
            print(f"\n  failed: {exc}")
            errors.append(f"{url}: {exc}")
            continue

        if part.stat().st_size < corpus.size:
            errors.append(f"{url}: connection closed early")
            print("\n  the connection closed early; run the command again to resume")
            break     # keep the .part file so the next run resumes it

        if verify:
            print("  verifying ...")
            problem = _problem(part, corpus)
            if problem:
                part.unlink()
                errors.append(f"{url}: downloaded file's {problem}")
                print(f"  bad download: {problem}")
                continue
        os.replace(part, target)
        if verify:
            _mark_verified(target, corpus)
        print(f"[{corpus.key}] ready: {target}")
        return target

    raise CorpusError(
        f"could not download {corpus.filename}.\n    "
        + "\n    ".join(errors)
        + f"\n  Download it by hand from {corpus.page}, then run\n"
        f"    python -m data.download --only {corpus.key} --from <folder it is in>")


def ensure_wic(dest: Path = DEFAULT_DEST, **kwargs) -> Path:
    return ensure(WIC, dest, **kwargs)


def ensure_gpac(dest: Path = DEFAULT_DEST, **kwargs) -> Path:
    return ensure(GPAC, dest, **kwargs)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the WIC and GPAC corpora into data/raw/.")
    parser.add_argument("--only", choices=sorted(CORPORA),
                        help="fetch just one corpus")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help=f"folder to save into (default: {DEFAULT_DEST})")
    parser.add_argument("--from", dest="local_dir", type=Path,
                        help="copy files from this folder instead of downloading, "
                             "when they are there")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the checksum checks (not recommended)")
    args = parser.parse_args(argv)

    selected = [CORPORA[args.only]] if args.only else [WIC, GPAC]
    failed = 0
    for corpus in selected:
        try:
            ensure(corpus, args.dest, local_dir=args.local_dir,
                   verify=not args.no_verify)
        except CorpusError as exc:
            failed += 1
            print(f"[{corpus.key}] ERROR: {exc}", file=sys.stderr)
        except KeyboardInterrupt:
            print("\nStopped. Run the command again to resume.", file=sys.stderr)
            return 130
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
