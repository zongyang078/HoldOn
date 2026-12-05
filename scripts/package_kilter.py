"""Package the local Kilter data (manifest, clips, annotations, labels) into one zip for the team Drive.

The file list comes from the manifest; iPhone originals are not included. Writes ``<zip>.sha256``
next to the archive; put the digest into configs/paths.yaml (``shared.kilter_zip_sha256``) and upload
the zip to the team Drive next to wayup.zip.

Usage:
    python3 scripts/package_kilter.py [--out data/share/kilter.zip]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.config import load_config
from holdon.data.archive import package_kilter


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--config", default="configs/kilter.yaml")
    parser.add_argument("--out", default="data/share/kilter.zip")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    root = Path(load_config(args.paths)["raw"]["kilter"])
    out = Path(args.out)
    digest = package_kilter(root, out, load_config(args.config))
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n")
    logging.info("Wrote %s (%.1f MB)", out, out.stat().st_size / 1e6)
    logging.info("SHA-256 %s", digest)


if __name__ == "__main__":
    main()
