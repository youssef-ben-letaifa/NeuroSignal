"""Deterministic fixed-window construction and event-aware labels."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from .data.chbmit import SeizureInterval


@dataclass(frozen=True)
class EEGWindow:
    start_sample: int
    stop_sample: int
    start_sec: float
    stop_sec: float
    label: int | None
    label_name: str
    event_indices: tuple[int, ...] = ()


def build_windows(
    n_samples: int,
    sfreq: float,
    events: list[SeizureInterval],
    *,
    window_sec: float = 12.0,
    hop_sec: float | None = None,
    positive_overlap: float = 0.5,
    boundary_guard_sec: float = 5.0,
) -> list[EEGWindow]:
    """Label windows by seizure overlap; unannotated time is background, not normal."""
    if n_samples <= 0 or sfreq <= 0 or window_sec <= 0:
        raise ValueError("n_samples, sfreq, and window_sec must be positive")
    if not 0 < positive_overlap <= 1:
        raise ValueError("positive_overlap must be in (0, 1]")
    hop_sec = window_sec if hop_sec is None else hop_sec
    if hop_sec <= 0:
        raise ValueError("hop_sec must be positive")
    window_samples = round(window_sec * sfreq)
    hop_samples = round(hop_sec * sfreq)
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("window and hop must map to at least one sample")

    ordered = sorted(events)
    for left, right in pairwise(ordered):
        if right.start_sec < left.end_sec:
            raise ValueError("Seizure intervals must not overlap")
    windows: list[EEGWindow] = []
    for start in range(0, n_samples - window_samples + 1, hop_samples):
        stop = start + window_samples
        start_sec, stop_sec = start / sfreq, stop / sfreq
        overlaps: list[tuple[int, float]] = []
        for index, event in enumerate(ordered):
            overlap = max(0.0, min(stop_sec, event.end_sec) - max(start_sec, event.start_sec))
            if overlap > 0:
                overlaps.append((index, overlap))
        if overlaps:
            positive_events = tuple(index for index, overlap in overlaps
                                    if overlap / window_sec >= positive_overlap)
            if positive_events:
                label, label_name, event_indices = 1, "seizure", positive_events
            else:
                label, label_name, event_indices = None, "boundary", tuple(i for i, _ in overlaps)
        else:
            distances = []
            for event in ordered:
                if stop_sec < event.start_sec:
                    distances.append(event.start_sec - stop_sec)
                elif start_sec > event.end_sec:
                    distances.append(start_sec - event.end_sec)
                else:
                    distances.append(0.0)
            near_boundary = any(distance <= boundary_guard_sec for distance in distances)
            if near_boundary:
                label, label_name, event_indices = None, "guard", ()
            else:
                label, label_name, event_indices = 0, "background_unannotated", ()
        windows.append(EEGWindow(start, stop, start_sec, stop_sec, label, label_name, event_indices))
    return windows
