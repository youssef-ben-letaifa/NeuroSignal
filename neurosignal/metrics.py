"""Event postprocessing and event-level scoring."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data.chbmit import SeizureInterval
from .windowing import EEGWindow


def scores_to_events(
    windows: list[EEGWindow], scores: np.ndarray, *, threshold: float,
    merge_gap_sec: float = 12.0,
) -> list[SeizureInterval]:
    events, _alarm_times = scores_to_events_with_alarm_times(
        windows, scores, threshold=threshold, merge_gap_sec=merge_gap_sec,
    )
    return events


def scores_to_events_with_alarm_times(
    windows: list[EEGWindow],
    scores: np.ndarray,
    *,
    threshold: float,
    merge_gap_sec: float = 12.0,
) -> tuple[list[SeizureInterval], list[float]]:
    """Group positive windows and record when each alarm becomes available.

    A window score is available at ``stop_sec``. All quality-valid windows,
    including boundary and guard windows excluded from supervised fitting, are
    eligible for continuous inference.
    """
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(values) != len(windows):
        raise ValueError("scores and windows must have the same length")
    positives = [(window, score) for window, score in zip(windows, values, strict=True)
                 if score >= threshold]
    if not positives:
        return [], []
    intervals: list[SeizureInterval] = []
    alarm_times: list[float] = [positives[0][0].stop_sec]
    start, end = positives[0][0].start_sec, positives[0][0].stop_sec
    for window, _score in positives[1:]:
        if window.start_sec - end <= merge_gap_sec:
            end = window.stop_sec
        else:
            intervals.append(SeizureInterval(start, end))
            start, end = window.start_sec, window.stop_sec
            alarm_times.append(window.stop_sec)
    intervals.append(SeizureInterval(start, end))
    return intervals, alarm_times


def score_events(
    truth: list[SeizureInterval], predictions: list[SeizureInterval],
    *, background_hours: float, prediction_alarm_times_sec: list[float] | None = None,
    background_intervals_sec: list[SeizureInterval] | None = None,
) -> dict[str, Any]:
    """One-to-one maximum-overlap matching with optional window-aware alarm latency."""
    n_truth, n_pred = len(truth), len(predictions)
    if prediction_alarm_times_sec is not None and len(prediction_alarm_times_sec) != n_pred:
        raise ValueError("prediction_alarm_times_sec must have one time per predicted event")
    intersections = np.zeros((n_truth, n_pred), dtype=np.float64)
    for i, actual in enumerate(truth):
        for j, predicted in enumerate(predictions):
            intersections[i, j] = max(
                0.0, min(actual.end_sec, predicted.end_sec) - max(actual.start_sec, predicted.start_sec)
            )
    matched: list[tuple[int, int]] = []
    if n_truth and n_pred:
        cost = -intersections
        rows, cols = linear_sum_assignment(cost)
        matched = [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if intersections[i, j] > 0]
    true_matched = {i for i, _ in matched}
    pred_matched = {j for _, j in matched}
    if background_intervals_sec is None:
        eligible_predictions = set(range(n_pred))
    else:
        eligible_predictions = set()
        for j, predicted in enumerate(predictions):
            overlaps_truth = any(
                min(predicted.end_sec, actual.end_sec) > max(predicted.start_sec, actual.start_sec)
                for actual in truth
            )
            overlaps_background = any(
                min(predicted.end_sec, background.end_sec) > max(predicted.start_sec, background.start_sec)
                for background in background_intervals_sec
            )
            if overlaps_truth or overlaps_background:
                eligible_predictions.add(j)
    # Unmatched alarms in guard/boundary/quality-excluded/tail time alone do
    # not count as false alarms, because those intervals are not in the FA/h
    # exposure denominator. Predictions that touch truth or scored background
    # remain part of precision and false-alarm accounting.
    false_alarms = len(eligible_predictions - pred_matched)
    scored_prediction_count = len(eligible_predictions)
    sensitivity = len(matched) / n_truth if n_truth else None
    precision = (len(matched) / scored_prediction_count if scored_prediction_count
                 else (1.0 if n_truth == 0 else 0.0))
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if sensitivity is not None and precision + sensitivity else (0.0 if n_truth else None))
    latencies = ([prediction_alarm_times_sec[j] - truth[i].start_sec for i, j in matched]
                 if prediction_alarm_times_sec is not None else [])
    matched_details = [{
        "reference_event_index": i,
        "prediction_event_index": j,
        "reference_onset_sec": truth[i].start_sec,
        "predicted_interval_start_sec": predictions[j].start_sec,
        "predicted_interval_end_sec": predictions[j].end_sec,
        "first_alarm_available_sec": prediction_alarm_times_sec[j],
        "latency_sec": prediction_alarm_times_sec[j] - truth[i].start_sec,
    } for i, j in matched if prediction_alarm_times_sec is not None]
    return {
        "true_events": n_truth,
        "predicted_events": scored_prediction_count,
        "raw_predicted_events": n_pred,
        "excluded_prediction_events": n_pred - scored_prediction_count,
        "matched_events": len(matched),
        "unmatched_true_events": sorted(set(range(n_truth)) - true_matched),
        "false_alarm_events": false_alarms,
        "event_sensitivity": sensitivity,
        "event_precision": precision,
        "event_f1": f1,
        "false_alarms_per_hour": false_alarms / background_hours if background_hours > 0 else None,
        "latency_sec": latencies,
        "mean_latency_sec": float(np.mean(latencies)) if latencies else None,
        "latency_definition": "first threshold-positive window stop minus annotated onset; null when window timing is unavailable",
        "matched_event_details": matched_details,
        "background_hours": background_hours,
    }
