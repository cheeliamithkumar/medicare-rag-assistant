"""Download the Medicare PDFs listed in data/sources.json into data/raw/.

Run:  python scripts/download_docs.py
"""
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag import config  # noqa: E402


def main() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for source in json.loads(config.SOURCES_FILE.read_text()):
        path = config.RAW_DIR / f"{source['id']}.pdf"
        if path.exists():
            print(f"already have {path.name}")
            continue
        response = requests.get(source["url"], timeout=60)
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise ValueError(f"{source['url']} did not return a PDF")
        path.write_bytes(response.content)
        print(f"downloaded {path.name} ({len(response.content) // 1024} KB)")


if __name__ == "__main__":
    main()
