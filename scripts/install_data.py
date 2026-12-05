"""Install a shared dataset archive (wayup.zip or kilter.zip) downloaded from the team Google Drive.

Verifies the SHA-256 checksum from configs/paths.yaml, extracts the archive to the ``raw.wayup`` or
``raw.kilter`` folder and checks that all expected files are present. The dataset is taken from the
archive name unless ``--dataset`` is given.

Usage:
    python3 scripts/install_data.py ~/Downloads/wayup.zip [--paths configs/paths.yaml]
    python3 scripts/install_data.py ~/Downloads/kilter.zip
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from holdon.config import load_config
from holdon.data.archive import install_archive, install_kilter_archive

DATASETS = ("wayup", "kilter")


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", help="path to the downloaded wayup.zip or kilter.zip")
    parser.add_argument("--dataset", choices=DATASETS, default=None,
                        help="which dataset the archive holds (default: from the file name)")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset = args.dataset or next((d for d in DATASETS if Path(args.archive).name.startswith(d)), None)
    if dataset is None:
        sys.exit(f"cannot tell the dataset from {args.archive!r}; pass --dataset {{{','.join(DATASETS)}}}")
    paths = load_config(args.paths)
    dest = Path(paths["raw"][dataset])
    sha = paths["shared"][f"{dataset}_zip_sha256"]
    try:
        if dataset == "wayup":
            install_archive(args.archive, dest, sha)
        else:
            install_kilter_archive(args.archive, dest, sha, load_config(args.kilter_config))
    except ValueError as err:
        logging.error("%s", err)
        sys.exit(1)
    logging.info("%s installed and complete at %s", dataset, dest)


if __name__ == "__main__":
    main()
