"""Self-recorded Kilter board clips: manifest handling and conversion of the iPhone originals.

The originals (``original/IMG_*.MOV``, 4K HEVC HDR, variable frame rate) are never modified. Every
processed clip is described by one row of ``manifest.csv``: source file, trim points and metadata.
Conversion is two steps per clip:

1. macOS ``avconvert``: trim, HDR (HLG) -> SDR tone mapping, downscale to 1080p.
2. ``ffmpeg``: resample to a constant frame rate and encode H.264 without audio.

Route annotations (hold boxes, board corners) and contact labels use The Way Up file formats, so
``holdon.data.wayup.load_holds`` / ``load_wall_reference`` read them too.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MANIFEST_COLUMNS = [
    "source",       # original file name in original/, e.g. IMG_9109.MOV
    "kind",         # climb | empty (empty board, used for hold boxes and the board homography)
    "duration_s",   # duration of the original, filled by the template generator
    "empty_ref",    # climb rows: source of the empty-board clip of the same route and board angle
    "clip_id",      # output name without extension, e.g. k01_c1_r1_30; rows without it are skipped
    "route",
    "board_angle",  # degrees
    "climber",      # anonymous id (c1, c2, ...), never a name
    "start_s",      # trim start in the original, seconds; empty = 0
    "end_s",        # trim end in the original, seconds; empty = end of file
    "completed",    # yes | no
    "notes",
    "exclude",      # yes = left out of the dataset (kept on disk); the reason goes in notes
]
OPTIONAL_COLUMNS = ("exclude",)
KINDS = ("climb", "empty")


@dataclass(frozen=True)
class ManifestRow:
    """One original file and how to turn it into a processed clip."""

    source: str
    kind: str
    duration_s: float
    empty_ref: str
    clip_id: str
    route: str
    board_angle: str
    climber: str
    start_s: float
    end_s: float | None
    completed: str
    notes: str
    exclude: bool = False

    @property
    def trim_duration_s(self) -> float:
        """Length of the trimmed clip in seconds."""
        end = self.duration_s if self.end_s is None else self.end_s
        return end - self.start_s


def _float_or_none(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


def read_manifest(path: str | Path) -> list[ManifestRow]:
    """Read ``manifest.csv`` into rows; raises ``ValueError`` on missing columns."""
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in MANIFEST_COLUMNS
                   if c not in (reader.fieldnames or []) and c not in OPTIONAL_COLUMNS]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows = []
        for rec in reader:
            rec = {k: (v or "").strip() for k, v in rec.items() if k is not None}
            rows.append(
                ManifestRow(
                    source=rec["source"],
                    kind=rec["kind"],
                    duration_s=float(rec["duration_s"]),
                    empty_ref=rec["empty_ref"],
                    clip_id=rec["clip_id"],
                    route=rec["route"],
                    board_angle=rec["board_angle"],
                    climber=rec["climber"],
                    start_s=_float_or_none(rec["start_s"]) or 0.0,
                    end_s=_float_or_none(rec["end_s"]),
                    completed=rec["completed"],
                    notes=rec["notes"],
                    exclude=rec.get("exclude", "").lower() in ("yes", "y", "true", "1"),
                )
            )
    return rows


def write_manifest(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write manifest rows (dicts keyed by ``MANIFEST_COLUMNS``) to CSV."""
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in MANIFEST_COLUMNS})


@dataclass(frozen=True)
class KilterClip:
    """One labelled Kilter climb of the cross-dataset test and the files every track reads for it."""

    clip_id: str
    route: str
    climber: str
    video: Path        # clips/{clip_id}.mp4
    holds: Path        # annotations/{route}_routeAnnotation.json
    labels: Path       # labels/{clip_id}_holdUsage.csv


def climb_clips(root: str | Path, cfg: dict[str, Any]) -> list[KilterClip]:
    """Climbs of the cross-dataset test (docs/interfaces.md §6a), sorted by clip id.

    Empty-board clips, rows without a clip id and rows with ``exclude = yes`` are left out.

    Args:
        root: ``configs/paths.yaml`` -> ``raw.kilter``.
        cfg: ``configs/kilter.yaml`` (``manifest``, ``clips_dir``, ``annotations_dir``, ``labels_dir``).
    """
    root = Path(root)
    clips = [
        KilterClip(
            clip_id=r.clip_id,
            route=r.route,
            climber=r.climber,
            video=root / cfg["clips_dir"] / f"{r.clip_id}.mp4",
            holds=root / cfg["annotations_dir"] / f"{r.route}_routeAnnotation.json",
            labels=root / cfg["labels_dir"] / f"{r.clip_id}_holdUsage.csv",
        )
        for r in read_manifest(root / cfg["manifest"])
        if r.kind == "climb" and r.clip_id and not r.exclude
    ]
    return sorted(clips, key=lambda c: c.clip_id)


def outline_files(root: str | Path, cfg: dict[str, Any], route: str) -> list[Path]:
    """Board outline files of a route: main panel ``{route}_bolt_holes.json``, then the kicker's."""
    ann = Path(root) / cfg["annotations_dir"]
    return [ann / f"{route}_bolt_holes.json", ann / f"{route}_kicker_bolt_holes.json"]


def empty_clips(root: str | Path, cfg: dict[str, Any]) -> dict[str, Path]:
    """Route -> processed empty-board clip (the first ``kind = empty`` row of each route)."""
    root = Path(root)
    out: dict[str, Path] = {}
    for r in read_manifest(root / cfg["manifest"]):
        if r.kind == "empty" and r.clip_id and not r.exclude:
            out.setdefault(r.route, root / cfg["clips_dir"] / f"{r.clip_id}.mp4")
    return dict(sorted(out.items()))



def validate_manifest(rows: list[ManifestRow]) -> list[str]:
    """Return a list of problems (empty if the manifest is usable)."""
    problems: list[str] = []
    sources = {r.source for r in rows}
    seen_ids: set[str] = set()
    for r in rows:
        tag = r.source
        if r.kind not in KINDS:
            problems.append(f"{tag}: kind must be one of {KINDS}, got {r.kind!r}")
        if r.clip_id:
            if r.clip_id in seen_ids:
                problems.append(f"{tag}: duplicate clip_id {r.clip_id!r}")
            seen_ids.add(r.clip_id)
        if r.start_s < 0:
            problems.append(f"{tag}: start_s < 0")
        if r.end_s is not None and r.end_s > r.duration_s + 1e-3:
            problems.append(f"{tag}: end_s {r.end_s} beyond duration {r.duration_s}")
        if r.trim_duration_s <= 0:
            problems.append(f"{tag}: trim interval is empty")
        if r.kind == "climb" and r.clip_id and r.climber and r.route:
            if not r.clip_id.endswith(f"_{r.climber}_{r.route}"):
                problems.append(f"{tag}: clip_id {r.clip_id!r} does not match climber/route columns")
        if r.kind == "climb" and r.empty_ref and r.empty_ref not in sources:
            problems.append(f"{tag}: empty_ref {r.empty_ref!r} not in manifest")
    return problems


def guess_kinds(durations: dict[str, float], empty_max_duration_s: float) -> list[dict[str, Any]]:
    """Build template rows: short clips are guessed empty, each climb points to the preceding empty clip.

    ``durations`` maps source file name to duration; files are processed in name order, which is
    recording order for iPhone ``IMG_####`` names.
    """
    rows: list[dict[str, Any]] = []
    last_empty = ""
    for source in sorted(durations):
        duration = durations[source]
        kind = "empty" if duration < empty_max_duration_s else "climb"
        if kind == "empty":
            last_empty = source
        rows.append(
            {
                "source": source,
                "kind": kind,
                "duration_s": f"{duration:.3f}",
                "empty_ref": last_empty if kind == "climb" else "",
            }
        )
    return rows


def probe_duration(path: str | Path) -> float:
    """Container duration in seconds via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def avconvert_command(row: ManifestRow, src: Path, dst: Path, preset: str) -> list[str]:
    """Command for step 1 (trim + tone mapping + downscale)."""
    return [
        "avconvert", "--source", str(src), "--output", str(dst), "--preset", preset,
        "--start", f"{row.start_s:.3f}", "--duration", f"{row.trim_duration_s:.3f}", "--replace",
    ]


def ffmpeg_command(src: Path, dst: Path, fps: float, crf: int, x264_preset: str) -> list[str]:
    """Command for step 2 (constant frame rate H.264, no audio, BT.709 tags)."""
    return [
        "ffmpeg", "-v", "error", "-y", "-i", str(src),
        "-vf", f"fps={fps}", "-c:v", "libx264", "-crf", str(crf), "-preset", x264_preset,
        "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-colorspace", "bt709", "-an", "-movflags", "+faststart", str(dst),
    ]


def convert_clip(row: ManifestRow, original_dir: Path, clips_dir: Path, cfg: dict[str, Any]) -> Path:
    """Convert one manifest row into ``clips_dir/<clip_id>.mp4`` and return the output path."""
    if not row.clip_id:
        raise ValueError(f"{row.source}: clip_id is empty")
    for tool in ("avconvert", "ffmpeg"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} not found (avconvert ships with macOS)")
    src = original_dir / row.source
    if not src.exists():
        raise FileNotFoundError(src)
    clips_dir.mkdir(parents=True, exist_ok=True)
    dst = clips_dir / f"{row.clip_id}.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        sdr = Path(tmp) / "sdr.mov"
        subprocess.run(avconvert_command(row, src, sdr, cfg["avconvert_preset"]),
                       check=True, capture_output=True)
        subprocess.run(ffmpeg_command(sdr, dst, cfg["fps"], cfg["crf"], cfg["x264_preset"]), check=True)
    return dst


# --- Route annotation: hold boxes and board corners (The Way Up file formats) ---------------------
#
# The board has two planes: the adjustable main panel and the fixed kicker below it (bottom two hold
# rows). The outline is clicked as 6 points, clockwise: main TL, main TR, hinge right, kicker BR,
# kicker BL, hinge left. The hinge line is shared by both planes.

HOLD_ROLES = ("start", "any", "finish", "foot")
"""Kilter LED roles: green = start (hands), blue = any limb, pink = finish (hands), yellow = feet only."""
_LEGACY_ROLES = {"hand": "any"}  # early files called the blue holds "hand"
PANELS = ("main", "kicker")
OUTLINE_NAMES = ("TL", "TR", "HR", "KBR", "KBL", "HL")
"""Outline point names: main top-left/right, hinge right, kicker bottom-right/left, hinge left."""


@dataclass
class HoldBox:
    """One hold box in pixel coordinates of the processed clip, with its LED role and panel."""

    x1: int
    y1: int
    x2: int
    y2: int
    role: str = "any"
    panel: str = "main"

    def normalized(self) -> "HoldBox":
        """Return the box with ``x1 <= x2`` and ``y1 <= y2``."""
        return HoldBox(min(self.x1, self.x2), min(self.y1, self.y2),
                       max(self.x1, self.x2), max(self.y1, self.y2), self.role, self.panel)

    def contains(self, x: float, y: float) -> bool:
        """True if the point lies inside the (normalized) box."""
        b = self.normalized()
        return b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2

    @property
    def center(self) -> tuple[float, float]:
        """Box centre in pixels."""
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


def split_outline(outline: list[tuple[float, float]]) -> dict[str, list[tuple[float, float]]]:
    """Split the 6-point outline into the 4 corners (TL, TR, BR, BL) of each plane."""
    if len(outline) != 6:
        raise ValueError(f"need 6 outline points, got {len(outline)}")
    tl, tr, hr, kbr, kbl, hl = outline
    return {"main": [tl, tr, hr, hl], "kicker": [hl, hr, kbr, kbl]}


def join_outline(main: list[tuple[float, float]], kicker: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Inverse of :func:`split_outline` (the hinge points are taken from the main panel)."""
    return [main[0], main[1], main[2], kicker[2], kicker[3], main[3]]


def assign_panels(holds: list[HoldBox], outline: list[tuple[float, float]]) -> list[HoldBox]:
    """Set each hold's panel from where its centre lies; outside both quads -> nearest quad."""
    quads = {k: np.asarray(v, np.float32) for k, v in split_outline(outline).items()}
    out = []
    for h in holds:
        dist = {k: cv2.pointPolygonTest(q, h.center, True) for k, q in quads.items()}
        h = h.normalized()
        h.panel = max(dist, key=dist.get)  # signed distance: positive inside
        out.append(h)
    return out


def sort_holds(holds: list[HoldBox]) -> list[HoldBox]:
    """Order holds bottom to top, then left to right; the list index becomes the hold id."""
    return sorted((h.normalized() for h in holds), key=lambda h: (-(h.y1 + h.y2) / 2, h.x1))


def save_route_annotation(holds: list[HoldBox], path: str | Path) -> None:
    """Write ``{route}_routeAnnotation.json`` in The Way Up schema plus ``role`` and ``panel`` keys."""
    data = {"holds": [
        {"topLeftCorner": {"x": h.x1, "y": h.y1}, "bottomRightCorner": {"x": h.x2, "y": h.y2},
         "isFoothold": h.role == "foot", "role": h.role, "panel": h.panel}
        for h in sort_holds(holds)
    ]}
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_route_annotation(path: str | Path) -> list[HoldBox]:
    """Read a route annotation written by :func:`save_route_annotation`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        HoldBox(h["topLeftCorner"]["x"], h["topLeftCorner"]["y"],
                h["bottomRightCorner"]["x"], h["bottomRightCorner"]["y"],
                _LEGACY_ROLES.get(h.get("role", ""), h.get("role", "foot" if h["isFoothold"] else "any")),
                h.get("panel", "main"))
        for h in data["holds"]
    ]


def board_world_corners(width_cm: float, height_cm: float) -> np.ndarray:
    """Plane corners in plane coordinates (cm, y up, origin bottom-left), order TL, TR, BR, BL."""
    return np.array([[0, height_cm], [width_cm, height_cm], [width_cm, 0], [0, 0]], dtype=np.float64)


def save_board_reference(corners_px: list[tuple[float, float]], path: str | Path,
                         size_cm: tuple[float, float] | None) -> None:
    """Write a ``*_bolt_holes.json`` file for one plane: 4 corners and, if the size is known, the homography.

    ``corners_px`` are in order TL, TR, BR, BL. Without ``size_cm`` (width, height along the plane)
    only ``img_coords`` is stored; rerun with the size to add ``world_coords`` and ``homography_mat``
    (image pixels -> plane cm, same convention as The Way Up).
    """
    img = np.asarray(corners_px, dtype=np.float64)
    if img.shape != (4, 2):
        raise ValueError(f"need 4 corners, got shape {img.shape}")
    data: dict[str, Any] = {"img_coords": img.round(1).tolist()}
    if size_cm is not None:
        world = board_world_corners(*size_cm)
        homography = cv2.getPerspectiveTransform(img.astype(np.float32), world.astype(np.float32))
        data["world_coords"] = np.column_stack([world, np.zeros(4)]).tolist()
        data["homography_mat"] = homography.tolist()
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_board_corners(path: str | Path) -> list[tuple[float, float]]:
    """Read the 4 image corners from a ``*_bolt_holes.json`` file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(float(x), float(y)) for x, y in data["img_coords"]]


def plane_sizes(cfg: dict[str, Any]) -> dict[str, tuple[float, float] | None]:
    """Physical (width, height) in cm of each plane from ``configs/kilter.yaml``, None if not measured."""
    b = cfg.get("board_cm") or {}
    width, main_h, kicker_h = b.get("width"), b.get("main_height"), b.get("kicker_height")
    return {
        "main": (width, main_h) if width and main_h else None,
        "kicker": (width, kicker_h) if width and kicker_h else None,
    }
