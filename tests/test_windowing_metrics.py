import numpy as np

from neurosignal.data.chbmit import SeizureInterval
from neurosignal.features import aggregate_features
from neurosignal.metrics import score_events, scores_to_events, scores_to_events_with_alarm_times
from neurosignal.windowing import EEGWindow, build_windows


def test_window_labels_seizure_boundary_guard_and_unannotated_background():
    windows = build_windows(
        n_samples=60 * 256,
        sfreq=256,
        events=[SeizureInterval(25, 34)],
        window_sec=12,
    )
    by_start = {round(window.start_sec): window for window in windows}
    assert by_start[0].label_name == "background_unannotated"
    assert by_start[12].label_name == "guard"
    assert by_start[24].label == 1
    assert by_start[36].label_name == "guard"
    assert by_start[48].label_name == "background_unannotated"


def test_channel_aggregated_features_have_fixed_schema():
    sfreq = 256
    t = np.arange(12 * sfreq) / sfreq
    signal = np.stack([
        20 * np.sin(2 * np.pi * 8 * t),
        10 * np.sin(2 * np.pi * 15 * t),
    ])
    features, names = aggregate_features(signal, sfreq)
    assert features.shape == (len(names),)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert len(names) == 30


def test_event_metrics_match_one_to_one_and_count_false_alarms():
    truth = [SeizureInterval(10, 20), SeizureInterval(40, 50)]
    predictions = [SeizureInterval(12, 22), SeizureInterval(40, 51), SeizureInterval(70, 80)]
    metrics = score_events(
        truth, predictions, background_hours=2.0,
        prediction_alarm_times_sec=[22, 51, 82],
    )
    assert metrics["matched_events"] == 2
    assert metrics["false_alarm_events"] == 1
    assert metrics["event_sensitivity"] == 1.0
    assert abs(metrics["event_precision"] - 2 / 3) < 1e-12
    assert metrics["false_alarms_per_hour"] == 0.5
    assert metrics["latency_sec"] == [12, 11]


def test_alarm_wholly_in_guard_zone_is_not_a_false_alarm():
    predictions = [SeizureInterval(0, 10), SeizureInterval(20, 30)]
    metrics = score_events(
        [], predictions, background_hours=1,
        background_intervals_sec=[SeizureInterval(20, 40)],
    )
    assert metrics["raw_predicted_events"] == 2
    assert metrics["predicted_events"] == 1
    assert metrics["excluded_prediction_events"] == 1
    assert metrics["false_alarm_events"] == 1


def test_alarm_postprocessing_merges_adjacent_positive_windows():
    windows = [
        EEGWindow(0, 12, 0, 12, 0, "background_unannotated"),
        EEGWindow(12, 24, 12, 24, 1, "seizure"),
        EEGWindow(24, 36, 24, 36, 1, "seizure"),
    ]
    events = scores_to_events(windows, np.asarray([0.1, 0.8, 0.9]), threshold=0.5)
    assert events == [SeizureInterval(12, 36)]


def test_continuous_alarm_timeline_includes_unlabeled_guard_windows():
    windows = build_windows(
        n_samples=60 * 256,
        sfreq=256,
        events=[SeizureInterval(25, 34)],
        window_sec=12,
    )
    intervals, available_at = scores_to_events_with_alarm_times(
        windows, np.asarray([0.1, 0.8, 0.9, 0.1, 0.1]), threshold=0.5,
    )
    assert intervals == [SeizureInterval(12, 36)]
    assert available_at == [24]
    metrics = score_events(
        [SeizureInterval(25, 34)], intervals, background_hours=1,
        prediction_alarm_times_sec=available_at,
    )
    assert metrics["latency_sec"] == [-1]
    assert metrics["matched_event_details"][0]["first_alarm_available_sec"] == 24
