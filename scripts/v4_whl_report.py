"""Import a published WHL weekly report URL from the devbox. No discovery or retries."""

import argparse
import datetime as dt
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from scripts.shadow_hockey_v4 import first_write
from scripts.v4_availability import load_files, weekly_report


def read_pdf(url):
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.netloc != "media.chl.ca"
        or not parts.path.startswith("/wp-content/uploads/sites/6/")
        or not parts.path.lower().endswith(".pdf")
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Use the official media.chl.ca WHL report link")
    with httpx.stream("GET", url, timeout=20) as response:
        response.raise_for_status()
        content = bytearray()
        for block in response.iter_bytes():
            content.extend(block)
            if len(content) > 5_000_000:
                raise ValueError("Unexpected report size")
    if not content.startswith(b"%PDF-"):
        raise ValueError("Expected a PDF")
    return subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=content, capture_output=True, check=True, timeout=15
    ).stdout.decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url")
    ap.add_argument(
        "--daily", type=Path, default=Path.home() / ".local/share/sportpredictor/v4/daily/20261214"
    )
    args = ap.parse_args()
    os.umask(0o077)
    folder = args.daily / "injuries" / "whl"
    folder.mkdir(parents=True, exist_ok=True)
    reports = load_files(folder)
    if any(r["source"] == args.url for r in reports):
        print("Already archived")
        return
    text = read_pdf(args.url)
    now = dt.datetime.now(dt.UTC)
    report = weekly_report(text, args.url, now)
    if reports and report["date"] < max(r["date"] for r in reports):
        raise ValueError("Earlier than current weekly report")
    path = folder / f"{now:%Y%m%dT%H%M%S%fZ}.json"
    if not first_write(path, report):
        raise RuntimeError("Report already written")
    print(path, report["date"], len(report["teams"]), "teams")


if __name__ == "__main__":
    main()
