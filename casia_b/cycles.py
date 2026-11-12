"""Estimate two-step periods without joining missing-frame intervals."""

import numpy as np
from scipy.signal import find_peaks


def contiguous_runs(frame_numbers):
    numbers = np.asarray(frame_numbers)
    if numbers.ndim != 1 or not len(numbers) or np.any(np.diff(numbers) <= 0):
        raise ValueError("Frame numbers must be nonempty and strictly increasing.")
    boundaries = np.r_[0, np.flatnonzero(np.diff(numbers) != 1) + 1, len(numbers)]
    return list(zip(boundaries[:-1].tolist(), boundaries[1:].tolist()))


def gait_signals(frames):
    """Use lower-half foreground area and occupied-column width."""
    lower = frames[:, frames.shape[1] // 2:]
    return np.column_stack([lower.sum(axis=(1, 2)), lower.any(axis=1).sum(axis=1)]).astype(float)


def estimate_period(frames, min_step=6, max_step=20):
    """Double a strong short-lag autocorrelation peak to include both steps.

    The period is an estimate in the supplied frame units. It has no externally
    annotated cycle ground truth. Low-confidence estimates remain identifiable.
    """
    upper = min(max_step, (len(frames) - 1) // 2)
    if min_step < 2 or upper < min_step:
        raise ValueError("A contiguous interval is too short for period estimation.")
    signals = gait_signals(frames)
    variation = signals.std(axis=0)
    keep = variation > 1e-10
    if not keep.any():
        raise ValueError("The gait-period signals are constant.")
    signals = (signals[:, keep] - signals[:, keep].mean(axis=0)) / variation[keep]
    lags = np.arange(1, upper + 2)
    correlations = []
    for lag in lags:
        first, second = signals[:-lag].ravel(), signals[lag:].ravel()
        denominator = np.linalg.norm(first) * np.linalg.norm(second)
        correlations.append(float(first @ second / max(denominator, 1e-15)))
    correlations = np.asarray(correlations)
    peaks, _ = find_peaks(correlations)
    peaks = peaks[(lags[peaks] >= min_step) & (lags[peaks] <= upper)]
    fallback = not len(peaks)
    if fallback:
        eligible = np.flatnonzero((lags >= min_step) & (lags <= upper))
        chosen = eligible[np.argmax(correlations[eligible])]
    else:
        threshold = max(.2, .6 * correlations[peaks].max())
        strong = peaks[correlations[peaks] >= threshold]
        chosen = strong[0] if len(strong) else peaks[np.argmax(correlations[peaks])]
    return {
        "step_period": int(lags[chosen]),
        "period": int(2 * lags[chosen]),
        "correlation": float(correlations[chosen]),
        "low_confidence": bool(fallback or correlations[chosen] < .3),
        "fallback_peak": bool(fallback),
        "lags": lags.tolist(),
        "correlations": correlations.tolist(),
    }


def average_cycles(frames, frame_numbers, min_step=6, max_step=20):
    """Average complete estimated periods within each continuous interval."""
    frames = np.asarray(frames)
    numbers = np.asarray(frame_numbers)
    if frames.ndim != 3 or len(frames) != len(numbers) or not np.isin(frames, [0, 1]).all():
        raise ValueError("Binary frames and frame numbers must have compatible shapes.")
    runs = contiguous_runs(numbers)
    longest = max(runs, key=lambda interval: interval[1] - interval[0])
    estimate = estimate_period(frames[longest[0]:longest[1]], min_step, max_step)
    period = estimate["period"]
    means, windows = [], []
    for begin, end in runs:
        for start in range(begin, end - period + 1, period):
            means.append(frames[start:start + period].mean(axis=0))
            windows.append({"first_frame": int(numbers[start]),
                            "last_frame": int(numbers[start + period - 1]),
                            "frames": period})
    if not means:
        raise ValueError("The recording has no complete estimated gait period.")
    audit = {**estimate, "continuous_runs": [
        {"first_frame": int(numbers[begin]), "last_frame": int(numbers[end - 1]),
         "frames": end - begin} for begin, end in runs],
        "estimation_interval": [int(numbers[longest[0]]), int(numbers[longest[1] - 1])],
        "cycles": windows, "used_frames": len(means) * period,
        "discarded_frames": len(frames) - len(means) * period}
    return np.stack(means), audit
