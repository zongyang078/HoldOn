"""Kilter board geometry for Track 3: two planes (main panel and kicker) per route.

The self-recorded Kilter clips (docs/dataset_schema.md, "Kilter") show a board made of an adjustable main
panel hinged on a fixed kicker. Each route has, in ``<raw.kilter>/annotations/``:

- ``{route}_routeAnnotation.json``: hold boxes in The Way Up schema plus ``panel`` (``main`` / ``kicker``),
- ``{route}_bolt_holes.json`` / ``{route}_kicker_bolt_holes.json``: the 4 corners of each plane, image
  pixels and plane centimetres (The Way Up bolt-hole schema).

``route_planes`` turns them into one ``WallPose`` per plane (focal length ``kilter.focal_length_px`` of
``configs/track3.yaml``), the plane index of every hold and the holds themselves, ready for
``holdon.features.distance3d.compute_distance3d_planes``. Clip ids are ``k{nn}_{climber}_{route}``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from holdon.data import wayup
from holdon.data.wayup import Hold
from holdon.preprocessing.homography import WallPose, fit_wall_pose

PANELS: tuple[str, ...] = ("main", "kicker")
"""Plane order: index 0 = main panel (the depth anchor's plane), 1 = kicker."""

_CORNER_FILES = {"main": "bolt_holes", "kicker": "kicker_bolt_holes"}


def route_of(clip_id: str) -> str:
    """Route of a Kilter climb, e.g. ``k01_c1_r1`` -> ``r1``."""
    return clip_id.rsplit("_", 1)[1]


def hold_panels(path: str | Path) -> list[str]:
    """Panel of every hold of a route annotation, in hold-id order (``main`` if the key is missing)."""
    holds = json.loads(Path(path).read_text(encoding="utf-8"))["holds"]
    panels = [h.get("panel", "main") for h in holds]
    unknown = set(panels) - set(PANELS)
    if unknown:
        raise ValueError(f"{path}: unknown panels {sorted(unknown)}")
    return panels


@dataclass(frozen=True)
class RoutePlanes:
    """Board geometry of one Kilter route."""

    planes: list[WallPose]  # in ``PANELS`` order
    plane_of_hold: list[int]  # index into ``planes`` per hold
    holds: list[Hold]


def route_planes(annotations: str | Path, route: str, focal: float, width: int, height: int) -> RoutePlanes:
    """Plane poses, hold planes and holds of one route (see the module docstring)."""
    ann = Path(annotations)
    planes = []
    for panel in PANELS:
        ref = wayup.load_wall_reference(ann / f"{route}_{_CORNER_FILES[panel]}.json")
        planes.append(fit_wall_pose(ref.img_coords, ref.world_coords, focal, width, height))
    holds = wayup.load_holds(ann / f"{route}_routeAnnotation.json")
    panels = hold_panels(ann / f"{route}_routeAnnotation.json")
    return RoutePlanes(planes, [PANELS.index(p) for p in panels], holds)
