"""Contact labels for Kilter clips: an editable event store that reads and writes The Way Up format.

A ``holdUsage.csv`` row is ``<limb><hold>,startFrame,endFrame,framesOccluded`` with 0-based inclusive
frames, e.g. ``rh 3,47,239,"59-69, 133-195"`` (see docs/dataset_schema.md). The store also keeps
*open* events (start marked, end not yet) while labeling; only closed events are written.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field
from pathlib import Path

from holdon.data.wayup import LIMB_CODES, WALL_HOLD_ID, parse_label, parse_occlusion

LIMB_KEYS: tuple[str, ...] = ("lh", "rh", "lf", "rf")
"""Limb codes in key order (1-4)."""
_CODE_OF_LIMB = {name: code for code, name in LIMB_CODES.items()}


@dataclass
class LabelEvent:
    """One contact being labeled; ``end`` is None while the event is open."""

    limb: str                      # lh | rh | lf | rf
    hold: str                      # hold id (list index in the route annotation) or "w"
    start: int
    end: int | None = None
    occluded: list[tuple[int, int]] = field(default_factory=list)
    occ_start: int | None = None   # open occlusion range

    @property
    def label(self) -> str:
        """CSV label, e.g. ``rh 3``."""
        return f"{self.limb} {self.hold}"

    def covers(self, frame: int) -> bool:
        """True if the event is in contact at ``frame`` (open events extend to the right)."""
        return self.start <= frame and (self.end is None or frame <= self.end)


class LabelStore:
    """Events of one clip with undo; every mutating method records an undo snapshot first."""

    def __init__(self, events: list[LabelEvent] | None = None) -> None:
        self.events: list[LabelEvent] = list(events or [])
        self._undo: list[list[LabelEvent]] = []

    # --- queries ---------------------------------------------------------------------------------

    def open_event(self, limb: str) -> LabelEvent | None:
        """The open event of ``limb``, if any."""
        return next((e for e in self.events if e.limb == limb and e.end is None), None)

    def active_at(self, frame: int) -> list[LabelEvent]:
        """Events in contact at ``frame``."""
        return [e for e in self.events if e.covers(frame)]

    def sorted_events(self) -> list[LabelEvent]:
        """Events ordered by start frame, then limb."""
        return sorted(self.events, key=lambda e: (e.start, LIMB_KEYS.index(e.limb)))

    def problems(self) -> list[str]:
        """Open events and overlapping events of the same limb."""
        out = [f"{e.label} from {e.start} is still open" for e in self.events if e.end is None]
        out += [f"{e.label} {e.start}-{e.end}: occlusion started at {e.occ_start} not ended"
                for e in self.events if e.end is not None and e.occ_start is not None]
        for limb in LIMB_KEYS:
            closed = sorted((e for e in self.events if e.limb == limb and e.end is not None),
                            key=lambda e: e.start)
            for a, b in zip(closed, closed[1:]):
                if b.start <= a.end:
                    out.append(f"{a.label} {a.start}-{a.end} overlaps {b.label} {b.start}-{b.end}")
                elif b.start == a.end + 1 and b.hold == a.hold:
                    out.append(f"{a.label} {a.start}-{a.end} and {b.start}-{b.end} touch: one contact?")
        return out

    # --- edits -----------------------------------------------------------------------------------

    def _snapshot(self) -> None:
        self._undo.append(copy.deepcopy(self.events))

    def undo(self) -> bool:
        """Revert the last edit; False if there is nothing to undo."""
        if not self._undo:
            return False
        self.events = self._undo.pop()
        return True

    def start(self, limb: str, hold: str, frame: int) -> LabelEvent:
        """Open a contact of ``limb`` on ``hold`` at ``frame``.

        If the limb already has an open event it is closed at ``frame - 1`` (the limb moved straight
        to the next hold); if that event started at ``frame`` it is replaced instead. Starting the
        hold the limb is already on raises ``ValueError``: staying on a hold is one contact.
        """
        prev = self.open_event(limb)
        if prev is not None and prev.hold == hold and prev.start < frame:
            raise ValueError(f"{limb} is already on {hold} since {prev.start}; press o when it lets go")
        self._snapshot()
        if prev is not None:
            if prev.start >= frame:
                self.events.remove(prev)
            else:
                self._close(prev, frame - 1)
        event = LabelEvent(limb, hold, frame)
        self.events.append(event)
        return event

    def end(self, limb: str, frame: int) -> LabelEvent:
        """Close the open event of ``limb`` at ``frame`` (inclusive)."""
        event = self.open_event(limb)
        if event is None:
            raise ValueError(f"{limb} has no open event")
        if frame < event.start:
            raise ValueError(f"end {frame} before start {event.start}")
        self._snapshot()
        self._close(event, frame)
        return event

    @staticmethod
    def _close(event: LabelEvent, frame: int) -> None:
        if event.occ_start is not None:
            event.occluded.append((event.occ_start, frame))
            event.occ_start = None
        event.end = frame
        event.occluded = [(a, min(b, frame)) for a, b in event.occluded if a <= frame]

    def toggle_occlusion(self, limb: str, frame: int, event: LabelEvent | None = None) -> LabelEvent:
        """Start or end an occluded range inside ``event`` (default: the open event of ``limb``).

        Works on closed events too, so occlusion can be added on a second pass; ``frame`` must lie
        inside the event.
        """
        event = event if event is not None else self.open_event(limb)
        if event is None:
            raise ValueError(f"{limb} has no open event; select an event to edit its occlusion")
        if not event.covers(frame):
            raise ValueError(f"frame {frame} is outside {event.label} {event.start}-{event.end}")
        self._snapshot()
        if event.occ_start is None:
            event.occ_start = max(frame, event.start)
        else:
            event.occluded.append((event.occ_start, max(frame, event.occ_start)))
            event.occ_start = None
        return event

    def clear_occlusion(self, event: LabelEvent) -> None:
        """Remove every occluded range of ``event``."""
        self._snapshot()
        event.occluded = []
        event.occ_start = None

    def set_start(self, event: LabelEvent, frame: int) -> None:
        """Move the start of ``event`` to ``frame``."""
        if event.end is not None and frame > event.end:
            raise ValueError(f"start {frame} after end {event.end}")
        self._snapshot()
        event.start = frame
        event.occluded = [(max(a, frame), b) for a, b in event.occluded if b >= frame]

    def set_end(self, event: LabelEvent, frame: int) -> None:
        """Move (or set) the end of ``event`` to ``frame``."""
        if frame < event.start:
            raise ValueError(f"end {frame} before start {event.start}")
        self._snapshot()
        self._close(event, frame)

    def delete(self, event: LabelEvent) -> None:
        """Remove ``event``."""
        self._snapshot()
        self.events.remove(event)

    # --- files -----------------------------------------------------------------------------------

    def save(self, path: str | Path, clip_id: str) -> int:
        """Write closed events to ``holdUsage.csv`` (The Way Up format); returns the number written."""
        closed = [e for e in self.sorted_events() if e.end is not None]
        with Path(path).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([clip_id, "startFrame", "endFrame", "framesOccluded"])
            for e in closed:
                occ = ", ".join(f"{a}-{b}" for a, b in sorted(e.occluded))
                writer.writerow([e.label, e.start, e.end, occ])
        return len(closed)

    @classmethod
    def load(cls, path: str | Path) -> "LabelStore":
        """Read a ``holdUsage.csv`` written by :meth:`save` (or by The Way Up)."""
        events = []
        with Path(path).open(newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader)
            for row in reader:
                if not row or not row[0].strip():
                    continue
                parsed = parse_label(row[0])
                if parsed is None:
                    raise ValueError(f"{path}: cannot parse label {row[0]!r}")
                limb, hold = parsed
                occ = list(parse_occlusion(row[3] if len(row) > 3 else ""))
                events.append(LabelEvent(_CODE_OF_LIMB[limb], hold, int(row[1]), int(row[2]), occ))
        return cls(events)


__all__ = ["LIMB_KEYS", "LabelEvent", "LabelStore", "WALL_HOLD_ID"]
