"""Shared evaluation for the MELD experiments. Needs numpy and pandas only.

Every system saves its predictions in one format, and every score in the
project is computed by this file, so all systems are scored the same way.

Prediction file: a CSV with one row per utterance of the split, in any order:

    uid, p_neutral, p_surprise, p_fear, p_sadness, p_joy, p_disgust, p_anger

The labels always come from manifest.csv, never from the prediction file.
File name: <system>__<condition>__<split>__seed<k>.csv, for example
B1_text__clean__dev__seed0.csv (no double underscores inside a name).

Units: weighted_f1, accuracy and macro_f1 are in percent, because the
protocol's margins are in points; ece, nll, brier and aurc are plain numbers.
For all four of those, lower is better.

Intervals: all bootstrap functions use the basic (bias-corrected) bootstrap by
default. ECE with 15 bins is biased upwards on data of this size (on about 1,100
dev utterances a model with a true ECE of 0.03 measures about 0.045 on average),
and resampling adds the same bias again; plain percentile intervals for ECE
therefore sit above the estimate and rarely contain the true value. The basic
interval removes the resampling part and is centred on the bias-corrected
estimate ("corrected" = estimate - bias), so for ECE the interval can lie below
the plain estimate. Report the corrected value with the interval. Even corrected,
ECE stays somewhat high for very well-calibrated systems, and differences between
two systems shrink towards zero (conservative for H2).
"""
import os
import re

import numpy as np
import pandas as pd

EMOTIONS = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")
PROB_COLUMNS = tuple("p_" + e for e in EMOTIONS)
METRICS = ("weighted_f1", "accuracy", "macro_f1", "ece", "nll", "brier", "aurc")
HIGHER_IS_BETTER = {"weighted_f1": True, "accuracy": True, "macro_f1": True,
                    "ece": False, "nll": False, "brier": False, "aurc": False}
_NAME = re.compile(r"[A-Za-z0-9.-]+(?:_[A-Za-z0-9.-]+)*")
_FILE = re.compile(r"^(?P<system>.+?)__(?P<condition>.+?)__(?P<split>train|dev|test)__seed(?P<seed>\d+)\.csv$")


# ---------------------------------------------------------------- files

def prediction_path(results_dir, system, condition, split, seed):
    """Where a system's predictions for one condition, split and seed are stored."""
    for part in (system, condition):
        assert _NAME.fullmatch(part), "%r: use letters, digits, '.', '-' and single underscores" % part
    return os.path.join(results_dir, "predictions", "%s__%s__%s__seed%d.csv" % (system, condition, split, int(seed)))


def save_predictions(path, uids, probs):
    """Save class probabilities ([n, 7], rows in the order of `uids`)."""
    probs = np.asarray(probs, dtype=np.float64)
    assert probs.shape == (len(uids), len(EMOTIONS)), "probs must be [n_utterances, 7]"
    assert np.isfinite(probs).all() and probs.min() >= 0, "probabilities must be finite and non-negative"
    probs = probs / probs.sum(axis=1, keepdims=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame = pd.DataFrame(probs, columns=list(PROB_COLUMNS))
    frame.insert(0, "uid", list(uids))
    frame.to_csv(path, index=False, float_format="%.6g")


def load_labels(feature_dir, split):
    """uid, label and dialogue id of every utterance of a split, in manifest order."""
    manifest = pd.read_csv(os.path.join(feature_dir, "manifest.csv"), keep_default_na=False)
    rows = manifest[manifest["split"] == split]
    assert len(rows), "no utterances for split %r" % split
    return pd.DataFrame({"uid": rows["uid"].to_numpy(),
                         "label": rows["label"].astype(int).to_numpy(),
                         "dialogue": rows["uid"].str.replace(r"_utt\d+$", "", regex=True).to_numpy()})


def load_predictions(path, labels):
    """Probabilities [n, 7] in the row order of `labels`. Fails loudly on a
    missing, duplicated or unknown utterance and on rows that do not sum to 1."""
    frame = pd.read_csv(path, keep_default_na=False)
    absent = [c for c in ("uid",) + PROB_COLUMNS if c not in frame.columns]
    assert not absent, "%s: missing columns %s" % (path, absent)
    assert not frame["uid"].duplicated().any(), "%s: an utterance appears twice" % path
    frame = frame.set_index("uid")
    missing = labels["uid"][~labels["uid"].isin(frame.index)]
    assert missing.empty, "%s: no prediction for %d utterances, e.g. %s" % (path, len(missing), missing.iloc[0])
    unknown = frame.index[~frame.index.isin(labels["uid"])]
    assert unknown.empty, "%s: %d utterances are not in this split, e.g. %s" % (path, len(unknown), unknown[0])
    probs = frame.loc[labels["uid"], list(PROB_COLUMNS)].to_numpy(np.float64)
    assert np.isfinite(probs).all() and probs.min() >= 0, "%s: invalid probabilities" % path
    sums = probs.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-3), "%s: rows do not sum to 1" % path
    return probs / sums[:, None]


def find_predictions(results_dir, split, condition="clean"):
    """{system: {seed: path}} for every prediction file of a split and condition."""
    found = {}
    folder = os.path.join(results_dir, "predictions")
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        m = _FILE.match(name)
        if m and m["split"] == split and m["condition"] == condition:
            found.setdefault(m["system"], {})[int(m["seed"])] = os.path.join(folder, name)
    return found


def load_system(results_dir, labels, system, split, condition="clean"):
    """All seeds of one system as a list of probability arrays, ordered by seed."""
    paths = find_predictions(results_dir, split, condition).get(system, {})
    assert paths, "no predictions for %s / %s / %s in %s" % (system, condition, split, results_dir)
    return [load_predictions(paths[s], labels) for s in sorted(paths)]


# ---------------------------------------------------------------- metrics

def _f1_per_class(y, pred):
    k = len(EMOTIONS)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp, support, predicted = np.diag(cm).astype(float), cm.sum(axis=1), cm.sum(axis=0)
    denom = support + predicted
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0), support, denom > 0


def weighted_f1(y, probs):
    f1, support, _ = _f1_per_class(y, probs.argmax(axis=1))
    return 100.0 * float((f1 * support).sum() / support.sum())


def macro_f1(y, probs):
    """Mean over the classes that occur in the labels or the predictions (as scikit-learn does)."""
    f1, _, present = _f1_per_class(y, probs.argmax(axis=1))
    return 100.0 * float(f1[present].mean())


def accuracy(y, probs):
    return 100.0 * float((probs.argmax(axis=1) == y).mean())


def ece(y, probs, bins=15):
    """Expected calibration error of the top-class confidence, equal-width bins (lo, hi]."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    idx = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    gap = np.bincount(idx, weights=correct, minlength=bins) - np.bincount(idx, weights=conf, minlength=bins)
    return float(np.abs(gap).sum() / len(y))


def nll(y, probs):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean()) + 0.0   # no "-0.0"


def brier(y, probs):
    """Multi-class Brier score: squared error summed over the 7 classes, averaged over utterances."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def aurc(y, probs):
    """Area under the risk-coverage curve when the least confident predictions are
    rejected first. Ties in confidence are averaged over, not broken by row order."""
    conf = probs.max(axis=1)
    order = np.argsort(-conf, kind="stable")
    conf, err = conf[order], (probs.argmax(axis=1) != y)[order].astype(float)
    n = len(y)
    starts = np.flatnonzero(np.r_[True, conf[1:] != conf[:-1]])
    sizes = np.diff(np.r_[starts, n])
    group = np.repeat(np.arange(len(starts)), sizes)
    errors_in_group = np.add.reduceat(err, starts)
    errors_before = np.r_[0.0, np.cumsum(errors_in_group)[:-1]]
    position = np.arange(n) - starts[group] + 1
    expected_errors = errors_before[group] + position / sizes[group] * errors_in_group[group]
    return float((expected_errors / np.arange(1, n + 1)).mean())


_METRIC = {"weighted_f1": weighted_f1, "accuracy": accuracy, "macro_f1": macro_f1,
           "ece": ece, "nll": nll, "brier": brier, "aurc": aurc}


def score(y, probs, metric):
    return _METRIC[metric](np.asarray(y), np.asarray(probs))


def scores(y, probs):
    """All seven metrics as a dict."""
    return {m: score(y, probs, m) for m in METRICS}


def per_class_f1(y, probs):
    """F1 of each emotion in percent (exploratory)."""
    f1, support, _ = _f1_per_class(np.asarray(y), np.asarray(probs).argmax(axis=1))
    return pd.DataFrame({"f1": 100.0 * f1, "support": support}, index=list(EMOTIONS))


# ---------------------------------------------------------------- statistics

def _dialogue_groups(labels):
    codes, _ = pd.factorize(labels["dialogue"])
    return [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]


def _resampled_mean(prob_sets, y, idx, seed_counts, metric):
    values = [score(y[idx], p[idx], metric) for p, c in zip(prob_sets, seed_counts) if c]
    return float(np.average(values, weights=seed_counts[seed_counts > 0]))


_RANGE = {"weighted_f1": (0.0, 100.0), "accuracy": (0.0, 100.0), "macro_f1": (0.0, 100.0),
          "ece": (0.0, 1.0), "nll": (0.0, None), "brier": (0.0, 2.0), "aurc": (0.0, 1.0)}


def _replicates(systems, conditions, labels, metric, n_boot, seed):
    """Full-data estimates and bootstrap replicates [n_boot, n_systems] of the metric,
    averaged over each system's seeds and then over `conditions`. One dialogue draw per
    replicate is shared by all systems and conditions; each system's seeds are drawn
    once per replicate and shared by its conditions."""
    y, groups = labels["label"].to_numpy(), _dialogue_groups(labels)
    rng = np.random.default_rng(seed)
    full = np.array([np.mean([np.mean([score(y, p, metric) for p in s[c]]) for c in conditions]) for s in systems])
    reps = np.empty((n_boot, len(systems)))
    for b in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        for k, s in enumerate(systems):
            n = len(s[conditions[0]])
            counts = np.bincount(rng.integers(0, n, n), minlength=n)
            reps[b, k] = np.mean([_resampled_mean(s[c], y, idx, counts, metric) for c in conditions])
    return full, reps


def _summarise(estimate, reps, level, interval, bounds=None):
    """Interval, one-sided upper limit, two-sided p-value and the resampling bias.
    interval="basic" (the default everywhere) reflects every replicate around the
    estimate (2 * estimate - replicate) before taking quantiles. This removes the
    first-order bias that resampling adds, which matters for ECE: resampled data
    always look less calibrated, so plain percentile intervals for ECE lie above the
    estimate. interval="percentile" gives the plain percentile interval."""
    bias = float(reps.mean() - estimate)
    if interval == "basic":
        reps = 2 * estimate - reps
    elif interval != "percentile":
        raise ValueError("interval must be 'basic' or 'percentile'")
    lo, hi = np.quantile(reps, [(1 - level) / 2, (1 + level) / 2])
    if bounds:
        lo, hi = max(lo, bounds[0]), hi if bounds[1] is None else min(hi, bounds[1])
    tail = min((reps <= 0).sum(), (reps >= 0).sum())
    return {"lo": float(lo), "hi": float(hi), "upper_one_sided": float(np.quantile(reps, level)),
            "p_two_sided": float(min(1.0, 2 * (tail + 1) / (len(reps) + 1))), "bias": bias, "interval": interval}


def bootstrap(prob_sets, labels, metric, n_boot=10000, seed=0, level=0.95, interval="basic"):
    """One system: the metric averaged over its seeds, with an interval from a
    two-level bootstrap that resamples dialogues and seeds. `bias` is how much
    resampling shifts the metric on average (large for ECE); `corrected` is the
    estimate minus that bias, the centre of the basic interval."""
    full, reps = _replicates([{"all": prob_sets}], ["all"], labels, metric, n_boot, seed)
    s = _summarise(full[0], reps[:, 0], level, interval, _RANGE.get(metric))
    return {"metric": metric, "estimate": float(full[0]), "corrected": float(full[0]) - s["bias"], "lo": s["lo"],
            "hi": s["hi"], "bias": s["bias"], "interval": interval, "n_seeds": len(prob_sets)}


def paired_bootstrap(sets_a, sets_b, labels, metric, n_boot=10000, seed=0, level=0.95, interval="basic"):
    """Difference A - B (each averaged over its seeds). Both systems are scored on
    the same resampled dialogues; seeds are resampled within each system.
    Returns the estimate, a two-sided interval, the one-sided upper limit (for
    non-inferiority checks such as G0), a two-sided bootstrap p-value and the bias."""
    full, reps = _replicates([{"all": sets_a}, {"all": sets_b}], ["all"], labels, metric, n_boot, seed)
    s = _summarise(full[0] - full[1], reps[:, 0] - reps[:, 1], level, interval)
    return {"metric": metric, "estimate": float(full[0] - full[1]), "corrected": float(full[0] - full[1]) - s["bias"], **s}


def family_bootstrap(sets_a, labels, metric, conditions=None, sets_b=None, n_boot=10000, seed=0, level=0.95,
                     interval="basic"):
    """A family of stress conditions, as the hypotheses use them (S1 for H1, the
    held-out S2 conditions for H2, S3 for H4): the metric averaged over seeds and
    then over the conditions, for one system or as the difference A - B.
    sets_a, sets_b: {condition: [probabilities per seed]}."""
    conditions = list(conditions if conditions is not None else sets_a)
    systems = [sets_a] + ([sets_b] if sets_b is not None else [])
    full, reps = _replicates(systems, conditions, labels, metric, n_boot, seed)
    if sets_b is None:
        s = _summarise(full[0], reps[:, 0], level, interval, _RANGE.get(metric))
        return {"metric": metric, "estimate": float(full[0]), "corrected": float(full[0]) - s["bias"], "lo": s["lo"],
                "hi": s["hi"], "bias": s["bias"], "interval": interval, "n_conditions": len(conditions)}
    s = _summarise(full[0] - full[1], reps[:, 0] - reps[:, 1], level, interval)
    return {"metric": metric, "estimate": float(full[0] - full[1]), "corrected": float(full[0] - full[1]) - s["bias"],
            "n_conditions": len(conditions), **s}


def holm(p_values):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out
