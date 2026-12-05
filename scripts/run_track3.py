"""Run Track 3 (3D limb-to-hold distance rule) with LOPO tuning and report held-out metrics.

Reads the distance files of ``versions.distance3d`` (``scripts/make_distance3d.py``), applies the
threshold-plus-duration rule of ``configs/track3.yaml`` and tunes its parameters fold by fold
(``holdon.models.track3.run_track3``). Writes to ``<results>/track3/<distance_version>_<run_name>/``:

- ``events_lopo.csv``: held-out predictions of every video,
- ``config.yaml``: the config used,
- ``chosen_params.csv``: the config picked in each fold (on training participants only),
- ``metrics.md``: the ``scripts/evaluate.py`` report of ``events_lopo.csv`` plus the untuned default,
- ``errors.md``: unmatched events by kind (wrong hold, timing, no body, too far) and hold density per route.

``--kilter-version wham3d-kilter_<date>``: cross-dataset test instead. The config is tuned on all 22
The Way Up videos and applied unchanged to the Kilter clips (``holdon.models.track3.run_track3_kilter``)
-> ``<results>/track3/<kilter_version>_<run_name>/`` (``events.csv``, ``config.yaml``, ``metrics.md``,
``errors.md``).

Usage:
    python3 scripts/run_track3.py [--config configs/track3.yaml] [--distance-version ...] [--run-name ...]
    python3 scripts/run_track3.py --kilter-version wham3d-kilter_<date>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.config import load_config
from holdon.models.track3 import run_track3, run_track3_kilter


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/track3.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--distance-version", help="override versions.distance3d from paths.yaml")
    parser.add_argument("--run-name", help="override run_name from the config")
    parser.add_argument("--kilter-version", help="Kilter distance version: cross-dataset test (see above)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    cfg = load_config(args.config)
    if args.distance_version:
        cfg["distance_version"] = args.distance_version
    if args.run_name:
        cfg["run_name"] = args.run_name
    eval_cfg, paths = load_config(args.eval_config), load_config(args.paths)
    if args.kilter_version:
        out_dir = run_track3_kilter(cfg, eval_cfg, paths, args.kilter_version)
    else:
        out_dir = run_track3(cfg, eval_cfg, paths)
    print((Path(out_dir) / "metrics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
