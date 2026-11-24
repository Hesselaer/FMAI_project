import numpy as np

from neural_clbf.evaluation.eval_f16_paper_metrics import (
    ALT,
    build_windows,
    score,
    taylor_predict,
)

FLOOR, CEIL = 1000.0, 45000.0


def make_states(alt_series):
    alt_series = np.asarray(alt_series, dtype=float)
    states = np.zeros((1, len(alt_series), 16))
    states[0, :, ALT] = alt_series
    return states, np.array([len(alt_series)])


def test_taylor_is_exact_on_a_line_for_every_degree():
    t = np.arange(40, dtype=float)
    alt = 5000.0 - 7.0 * t
    ts = np.array([5, 10, 20])
    horizon = 8
    for degree in (1, 2, 3):
        pred = taylor_predict(alt, ts, degree, horizon)
        for row, start in zip(pred, ts):
            assert np.allclose(row, alt[start + 1 : start + horizon + 1])


def test_degree_two_matches_the_paper_formula_by_hand():
    t = np.arange(40, dtype=float)
    alt = 5000.0 - 7.0 * t + 0.25 * t**2
    start, horizon = 10, 5
    pred = taylor_predict(alt, np.array([start]), 2, horizon)[0]
    d1 = alt[start] - alt[start - 1]
    d2 = alt[start] - 2 * alt[start - 1] + alt[start - 2]
    expected = [alt[start] + i * d1 + i**2 / 2 * d2 for i in range(1, horizon + 1)]
    assert np.allclose(pred, expected)
    err2 = np.abs(pred - alt[start + 1 : start + horizon + 1]).max()
    err1 = np.abs(taylor_predict(alt, np.array([start]), 1, horizon)[0] - alt[start + 1 : start + horizon + 1]).max()
    assert err2 < err1


def test_windows_skip_unsafe_current_states_and_short_futures():
    alt = np.array([3000, 2500, 2000, 1500, 1200, 900, 800, 700, 600, 500], dtype=float)
    states, lengths = make_states(alt)
    windows = build_windows(states, lengths, horizon=3, min_history=2, floor=FLOOR, ceiling=CEIL)
    ep, ts, future = windows[0]
    assert ep == 0
    assert list(ts) == [2, 3, 4]
    assert future.shape == (3, 3)
    assert np.allclose(future[0], alt[3:6])


def test_oracle_predictions_have_no_errors_and_counts_are_consistent():
    alt = np.concatenate([np.linspace(4000, 1200, 40), np.linspace(1200, 500, 20), np.full(30, 4000.0)])
    states, lengths = make_states(alt)
    horizon = 10
    windows = build_windows(states, lengths, horizon, 3, FLOOR, CEIL)
    result = score(windows, [future for _, _, future in windows], states, lengths, horizon, FLOOR, CEIL)
    c = result["confusion"]
    assert c["fp"] == 0 and c["fn"] == 0 and c["tp"] > 0 and c["tn"] > 0
    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == result["windows"]
    assert result["q_ft_all_windows"] == 0.0
    assert result["detected_before_first_violation"] == result["assessable_violating_episodes"] == 1


def test_never_warning_monitor_misses_everything():
    alt = np.concatenate([np.linspace(4000, 1200, 40), np.linspace(1200, 500, 20)])
    states, lengths = make_states(alt)
    horizon = 10
    windows = build_windows(states, lengths, horizon, 3, FLOOR, CEIL)
    safe_predictions = [np.full_like(future, 5000.0) for _, _, future in windows]
    result = score(windows, safe_predictions, states, lengths, horizon, FLOOR, CEIL)
    assert result["confusion"]["tp"] == 0 and result["confusion"]["fp"] == 0
    assert result["confusion"]["fn"] > 0
    assert result["detected_before_first_violation"] == 0
