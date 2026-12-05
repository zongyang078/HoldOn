"""Smoke tests for overlay drawing and timeline plots."""

from __future__ import annotations

import numpy as np

from holdon.data.wayup import Hold
from holdon.events import ContactEvent
from holdon.visualization.overlay import contact_panel, draw_keypoints, highlight_holds
from holdon.visualization.timeline import plot_timeline


def test_draw_keypoints_and_highlight():
    frame = np.zeros((40, 40, 3), np.uint8)
    out = draw_keypoints(frame, [(10, 10), (np.nan, 5)], color=(0, 0, 255), radius=2)
    assert out[10, 10].tolist() == [0, 0, 255] and frame.sum() == 0  # input untouched
    out = highlight_holds(frame, [Hold("1", 5, 5, 30, 30, False), Hold("2", 0, 0, 3, 3, True)], ["1"],
                          (0, 255, 0), thickness=1)
    assert out[5, 20].tolist() == [0, 255, 0] and out[0, 0].tolist() == [0, 0, 0]


def test_plot_timeline(tmp_path):
    gt = [ContactEvent("v", "left_hand", "3", 0, 49)]
    pred = [ContactEvent("v", "left_hand", "3", 5, 60, 0.8)]
    fig = plot_timeline(gt, pred, fps=25, title="v")
    fig.savefig(tmp_path / "t.png")
    assert (tmp_path / "t.png").stat().st_size > 0


def test_contact_panel_colors_rows():
    band = contact_panel(300, {"left_hand": "3"}, {"left_hand": "3", "right_foot": "7"}, header="v")
    assert band.shape[1] == 300 and band.shape[0] > 100
    rows = band[:, :, 1] < 200  # dark pixels
    assert rows.any()


def test_hold_annotator_mouse_and_render():
    import cv2

    from holdon.visualization.hold_annotator import HoldAnnotator, fit_view

    view, crop = fit_view((200, 100, 3), 100)
    assert view.scale == 0.5 and crop == (0, 0, 100, 200)
    assert view.to_frame(*view.to_display(40, 60)) == (40, 60)

    ann = HoldAnnotator(np.zeros((200, 100, 3), np.uint8), "t", max_height=100)
    ann._render()  # sets the help-bar height used to map mouse coordinates
    bar = ann._bar_h
    for x, y in [(10, 10), (90, 10), (90, 150), (90, 190), (10, 190), (10, 150)]:
        dx, dy = view.to_display(x, y)
        ann._on_mouse(cv2.EVENT_LBUTTONDOWN, dx, dy + bar, 0, None)
    ann._on_mouse(cv2.EVENT_LBUTTONDOWN, 5, bar + 5, 0, None)  # a 7th click is ignored
    assert len(ann.s.corners) == 6
    ann._enter_holds()
    ann._render()
    v, bar = ann.view, ann._bar_h
    p1, p2 = v.to_display(20, 30), v.to_display(40, 50)
    ann._on_mouse(cv2.EVENT_LBUTTONDOWN, p1[0], p1[1] + bar, 0, None)
    ann._on_mouse(cv2.EVENT_MOUSEMOVE, p2[0], p2[1] + bar, 0, None)
    ann._on_mouse(cv2.EVENT_LBUTTONUP, p2[0], p2[1] + bar, 0, None)
    assert len(ann.s.holds) == 1 and ann.s.selected == 0
    h = ann.s.holds[0]
    assert abs(h.x1 - 20) <= 2 and abs(h.y2 - 50) <= 2 and h.role == "any"
    ann._on_mouse(cv2.EVENT_LBUTTONDOWN, 1, bar + 1, 0, None)  # click outside every box: deselect
    ann._on_mouse(cv2.EVENT_LBUTTONUP, 1, bar + 1, 0, None)
    assert ann.s.selected is None
    assert ann._render().ndim == 3


def test_contact_labeler_keys(tmp_path):
    import cv2

    from holdon.data.kilter import HoldBox
    from holdon.data.kilter_labels import LabelStore
    from holdon.visualization.contact_labeler import ContactLabeler, FrameSource

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 8, np.uint8))
    writer.release()

    saved = []
    frames = FrameSource(path, scale=1.0)
    lab = ContactLabeler(frames, [HoldBox(10, 10, 30, 30, "start")], LabelStore(), "t",
                         lambda s: saved.append(len(s.events)))
    press = lambda keys: [lab.handle_key(ord(k)) for k in keys]  # noqa: E731
    press("2i")
    assert "click a hold" in lab.message and not saved
    lab._on_mouse(cv2.EVENT_LBUTTONDOWN, 20, 20, 0, None)
    assert lab.hold == "0"
    press("i" + "d" * 5 + "o")
    assert [(e.label, e.start, e.end) for e in lab.store.events] == [("rh 0", 0, 5)] and saved
    press("3wiD")                       # left foot on the wall, still open at frame 15
    assert lab.frame == 15 and lab.store.open_event("lf") is not None
    lab._on_mouse(cv2.EVENT_LBUTTONDOWN, 0, lab.video_h + 5, 0, None)  # timeline click seeks
    assert lab.frame == 0
    assert lab._render().shape[1] == 64 + 340
    press("vz")                         # hide boxes, zoom on the clicked hold (hold w: placeholder)
    assert not lab.show_boxes and lab.zoom and lab._render().shape[1] == 64 + 340
    lab.hold = "0"
    assert lab._draw_zoom().shape[:2] == (lab._draw_zoom().shape[0],) * 2
    assert lab.frames.get_full(3).shape == (48, 64, 3)
    assert lab.handle_key(ord("q")) is True     # open event: first q only warns
    assert lab.handle_key(ord("q")) is False
    frames.release()


def test_tracks_timeline_and_cursor_mapping():
    from holdon.visualization.timeline import plot_tracks_timeline, render_timeline

    gt = [ContactEvent("v", "left_hand", "3", 0, 49)]
    preds = {"Track 1": [ContactEvent("v", "left_hand", "4", 0, 49)], "Track 3": gt}
    tl = render_timeline(plot_tracks_timeline(gt, preds, fps=25, window_s=(0.0, 4.0), legend=False), 600)
    assert tl.image.shape[1] == 600 and tl.image.shape[2] == 3
    assert tl.column(0.0) < tl.column(2.0) < tl.column(4.0) <= 600
    assert tl.column(2.0) == round((tl.x0 + tl.x1) / 2)


def test_status_panel_and_active_holds():
    from holdon.visualization.demo import active_holds
    from holdon.visualization.overlay import hex_to_bgr, status_panel

    events = [ContactEvent("v", "left_hand", "3", 10, 20), ContactEvent("v", "right_foot", "7", 0, 5)]
    assert active_holds(events, 15) == {"left_hand": "3", "right_hand": None, "left_foot": None, "right_foot": None}
    assert hex_to_bgr("#c020c0") == (192, 32, 192)
    panel = status_panel((500, 300), {"left_hand": "3"}, {"Track 1": {"left_hand": "4"}}, {"Track 1": (255, 0, 255)},
                         header=["v  t = 0.6 s"], notes={"left_hand": "3D: 2 cm to hold 3"}, legend=["legend"])
    assert panel.shape == (300, 500, 3) and (panel < 200).any()


def test_render_clip_and_concat(tmp_path):
    import cv2

    from holdon.visualization.demo import FRAME_SIZE, DemoClip, concat_videos, render_clip, title_card
    from holdon.visualization.overlay import open_video_writer

    src = tmp_path / "v.mp4"
    writer = open_video_writer(src, 25, (90, 160))  # portrait like the climbing videos
    for i in range(30):
        writer.write(np.full((160, 90, 3), 8 * i, np.uint8))
    writer.release()
    gt = [ContactEvent("v", "left_hand", "1", 5, 25)]
    clip = DemoClip("v", src, 25.0, [Hold("1", 10, 10, 40, 40, False)], gt, {"Track 1": gt, "Track 2": []})
    assert render_clip(clip, tmp_path / "demo.mp4", 0.2, 1.0) == 20
    card = title_card(["Title", ["row", "1", "2"]])
    assert card.shape == (FRAME_SIZE[1], FRAME_SIZE[0], 3)
    assert concat_videos([(card, 0.4), tmp_path / "demo.mp4"], tmp_path / "all.mp4", 25) == 30
    cap = cv2.VideoCapture(str(tmp_path / "all.mp4"))
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == FRAME_SIZE
    cap.release()


def test_pause_freezes_with_caption(tmp_path):
    from holdon.visualization.demo import CAPTION_HEIGHT, FRAME_SIZE, ClipPart, Pause, caption_band, concat_videos
    from holdon.visualization.overlay import open_video_writer

    w, h = FRAME_SIZE
    src = tmp_path / "clip.mp4"
    writer = open_video_writer(src, 25, FRAME_SIZE)
    for i in range(10):
        writer.write(np.full((h, w, 3), 200, np.uint8))
    writer.release()
    frame = np.full((h, w, 3), 200, np.uint8)
    out = caption_band(frame, "Left hand on hold 27")
    assert (out[: h - CAPTION_HEIGHT] == 200).all() and out[h - CAPTION_HEIGHT:].mean() < 100
    # The clip starts at 2.0 s of its source; the pause at 2.2 s is its frame 5, held for 0.4 s (10 frames).
    part = ClipPart(src, 2.0, (Pause(2.2, "caption", 0.4),))
    assert concat_videos([part], tmp_path / "out.mp4", 25) == 20
