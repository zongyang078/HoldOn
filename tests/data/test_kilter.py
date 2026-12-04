"""Tests for Kilter manifest handling and conversion commands (no video files, no subprocess)."""

from __future__ import annotations

from pathlib import Path

from holdon.data import kilter


def _write(tmp_path: Path, rows: list[dict]) -> list[kilter.ManifestRow]:
    path = tmp_path / "manifest.csv"
    kilter.write_manifest(rows, path)
    return kilter.read_manifest(path)


def test_guess_kinds_links_climbs_to_preceding_empty() -> None:
    rows = kilter.guess_kinds({"IMG_2.MOV": 30.0, "IMG_1.MOV": 6.0, "IMG_3.MOV": 5.0, "IMG_4.MOV": 40.0}, 10.0)
    assert [r["kind"] for r in rows] == ["empty", "climb", "empty", "climb"]
    assert [r["empty_ref"] for r in rows] == ["", "IMG_1.MOV", "", "IMG_3.MOV"]


def test_roundtrip_and_trim_duration(tmp_path: Path) -> None:
    rows = _write(tmp_path, [
        {"source": "a.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k01", "start_s": "2.5", "end_s": "20"},
        {"source": "b.MOV", "kind": "empty", "duration_s": "6", "clip_id": "e01"},
    ])
    assert rows[0].trim_duration_s == 17.5
    assert rows[1].start_s == 0.0 and rows[1].end_s is None and rows[1].trim_duration_s == 6.0
    assert kilter.validate_manifest(rows) == []


def test_validate_reports_problems(tmp_path: Path) -> None:
    rows = _write(tmp_path, [
        {"source": "a.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k01", "end_s": "31", "empty_ref": "x"},
        {"source": "b.MOV", "kind": "climbing", "duration_s": "30", "clip_id": "k01", "start_s": "9", "end_s": "8"},
    ])
    text = " ".join(kilter.validate_manifest(rows))
    for needle in ("beyond duration", "not in manifest", "kind must be", "duplicate clip_id", "empty"):
        assert needle in text


def test_validate_clip_id_matches_climber_and_route(tmp_path: Path) -> None:
    rows = _write(tmp_path, [
        {"source": "a.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k01_c1_r3", "climber": "c3", "route": "r3"},
        {"source": "b.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k02_c3_r3", "climber": "c3", "route": "r3"},
    ])
    problems = kilter.validate_manifest(rows)
    assert len(problems) == 1 and "a.MOV" in problems[0]


def test_commands() -> None:
    row = kilter.ManifestRow("a.MOV", "climb", 30.0, "", "k01", "", "", "", 2.0, 12.0, "", "")
    av = kilter.avconvert_command(row, Path("a.MOV"), Path("t.mov"), "Preset1920x1080")
    assert av[av.index("--start") + 1] == "2.000" and av[av.index("--duration") + 1] == "10.000"
    ff = kilter.ffmpeg_command(Path("t.mov"), Path("k01.mp4"), 25, 18, "medium")
    assert "fps=25" in ff and "-an" in ff and ff[-1] == "k01.mp4"


def test_sort_and_roundtrip_route_annotation(tmp_path: Path) -> None:
    holds = [
        kilter.HoldBox(50, 10, 40, 0, "finish"),     # top, given with swapped corners
        kilter.HoldBox(0, 100, 10, 110, "foot"),     # bottom
        kilter.HoldBox(20, 50, 30, 60, "start"),
    ]
    path = tmp_path / "r1_routeAnnotation.json"
    kilter.save_route_annotation(holds, path)
    back = kilter.load_route_annotation(path)
    assert [h.role for h in back] == ["foot", "start", "finish"]
    assert (back[2].x1, back[2].y1, back[2].x2, back[2].y2) == (40, 0, 50, 10)

    from holdon.data import wayup  # The Way Up loader reads the same file
    loaded = wayup.load_holds(path)
    assert [h.is_foothold for h in loaded] == [True, False, False] and loaded[0].hold_id == "0"


def test_board_reference_homography(tmp_path: Path) -> None:
    import numpy as np

    from holdon.data import wayup

    corners = [(100.0, 200.0), (900.0, 220.0), (950.0, 1500.0), (80.0, 1480.0)]
    path = tmp_path / "r1_bolt_holes.json"
    kilter.save_board_reference(corners, path, None)
    assert kilter.load_board_corners(path) == corners
    kilter.save_board_reference(corners, path, (300.0, 400.0))
    ref = wayup.load_wall_reference(path)
    pts = np.column_stack([ref.img_coords, np.ones(4)]) @ ref.homography.T
    np.testing.assert_allclose(pts[:, :2] / pts[:, 2:], kilter.board_world_corners(300, 400), atol=1e-6)


def test_outline_split_join_and_panel_assignment() -> None:
    outline = [(0, 0), (100, 0), (100, 80), (100, 100), (0, 100), (0, 80)]
    quads = kilter.split_outline(outline)
    assert quads["main"] == [(0, 0), (100, 0), (100, 80), (0, 80)]
    assert quads["kicker"] == [(0, 80), (100, 80), (100, 100), (0, 100)]
    assert kilter.join_outline(quads["main"], quads["kicker"]) == outline
    holds = [kilter.HoldBox(40, 20, 60, 30), kilter.HoldBox(40, 85, 60, 95, "foot"),
             kilter.HoldBox(40, 101, 60, 105)]  # last one just below the outline -> nearest (kicker)
    assert [h.panel for h in kilter.assign_panels(holds, outline)] == ["main", "kicker", "kicker"]


def test_plane_sizes() -> None:
    assert kilter.plane_sizes({"board_cm": {"width": None}}) == {"main": None, "kicker": None}
    sizes = kilter.plane_sizes({"board_cm": {"width": 300, "main_height": 350, "kicker_height": 40}})
    assert sizes == {"main": (300, 350), "kicker": (300, 40)}


def test_exclude_column_optional(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text("source,kind,duration_s,empty_ref,clip_id,route,board_angle,climber,start_s,end_s,"
                    "completed,notes\na.MOV,climb,30,,k01,r1,15,c1,,,yes,\n")
    assert kilter.read_manifest(path)[0].exclude is False      # older manifests without the column
    kilter.write_manifest([{"source": "a.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k01",
                            "exclude": "yes", "notes": "foot slips"}], path)
    row = kilter.read_manifest(path)[0]
    assert row.exclude is True and row.notes == "foot slips"


def test_climb_clips_skips_empty_and_excluded(tmp_path: Path) -> None:
    kilter.write_manifest([
        {"source": "e.MOV", "kind": "empty", "duration_s": "6", "clip_id": "e_r1", "route": "r1"},
        {"source": "b.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k02_c2_r1", "route": "r1", "climber": "c2"},
        {"source": "a.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k01_c1_r1", "route": "r1", "climber": "c1"},
        {"source": "x.MOV", "kind": "climb", "duration_s": "30", "clip_id": "k03_c3_r1", "route": "r1", "exclude": "yes"},
        {"source": "y.MOV", "kind": "climb", "duration_s": "30", "clip_id": "", "route": "r1"},
    ], tmp_path / "manifest.csv")
    cfg = {"manifest": "manifest.csv", "clips_dir": "clips", "annotations_dir": "annotations", "labels_dir": "labels"}
    clips = kilter.climb_clips(tmp_path, cfg)
    assert [c.clip_id for c in clips] == ["k01_c1_r1", "k02_c2_r1"]
    assert clips[0].video == tmp_path / "clips" / "k01_c1_r1.mp4"
    assert clips[0].holds == tmp_path / "annotations" / "r1_routeAnnotation.json"
    assert clips[0].labels == tmp_path / "labels" / "k01_c1_r1_holdUsage.csv"
    assert clips[0].climber == "c1"
