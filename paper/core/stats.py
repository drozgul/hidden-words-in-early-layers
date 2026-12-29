"""Statistics of the paper: shares with confidence intervals from resamples of the topics."""
from __future__ import annotations

import numpy as np


def interval(values, topics, level: float = 95, seed: int = 510, draws: int = 10000) -> list[float]:
    """Mean and confidence interval in percent: [mean, lower limit, upper limit].

    Facts of one topic are similar to each other. The topics are therefore drawn, not the facts.
    The same rule and the same random numbers as in the frozen analysis program.
    """
    values, topics = np.asarray(values, float), np.asarray(topics)
    if len(values) == 0:
        return [float("nan")] * 3
    names = np.unique(topics)
    sums = np.array([values[topics == name].sum() for name in names])
    sizes = np.array([(topics == name).sum() for name in names], float)
    rng = np.random.default_rng([seed, len(values)])
    drawn = rng.integers(0, len(names), (draws, len(names)))
    means = sums[drawn].sum(1) / sizes[drawn].sum(1)
    tail = (100 - level) / 2
    numbers = (values.mean(), np.percentile(means, tail), np.percentile(means, 100 - tail))
    return [round(100 * float(x), 1) for x in numbers]


def roc_area(with_need, without_need) -> float:
    """Area under the ROC curve: how well a score separates two groups (0.5 = not at all)."""
    a, b = np.asarray(with_need, float), np.asarray(without_need, float)
    higher = (a[:, None] > b[None]).mean()
    equal = (a[:, None] == b[None]).mean()
    return float(higher + equal / 2)


def roc_area_interval(with_need, without_need, topics, level: float = 95, seed: int = 510,
                      draws: int = 10000) -> list[float]:
    """ROC area with an interval from resamples of the topics; pairs of a fact stay together."""
    a, b, topics = np.asarray(with_need, float), np.asarray(without_need, float), np.asarray(topics)
    names, number = np.unique(topics, return_inverse=True)
    wins = (a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])
    member = np.eye(len(names))[number]
    by_topic = member.T @ wins @ member
    sizes = member.sum(0)
    rng = np.random.default_rng([seed, len(a)])
    drawn = rng.integers(0, len(names), (draws, len(names)))
    weight = np.stack([(drawn == k).sum(1) for k in range(len(names))], 1).astype(float)
    areas = np.einsum("di,ij,dj->d", weight, by_topic, weight) / (weight @ sizes) ** 2
    tail = (100 - level) / 2
    numbers = (roc_area(a, b), np.percentile(areas, tail), np.percentile(areas, 100 - tail))
    return [round(float(x), 3) for x in numbers]


def ratio_interval(top, bottom, topics, level: float = 95, seed: int = 510,
                   draws: int = 10000) -> list[float]:
    """Ratio of two shares (for example a likelihood ratio) with an interval over the topics."""
    top, bottom, topics = np.asarray(top, float), np.asarray(bottom, float), np.asarray(topics)
    names = np.unique(topics)
    upper = np.array([top[topics == name].sum() for name in names])
    lower = np.array([bottom[topics == name].sum() for name in names])
    rng = np.random.default_rng([seed, len(top)])
    drawn = rng.integers(0, len(names), (draws, len(names)))
    ratios = upper[drawn].sum(1) / lower[drawn].sum(1)
    tail = (100 - level) / 2
    numbers = (top.sum() / bottom.sum(), np.percentile(ratios, tail),
               np.percentile(ratios, 100 - tail))
    return [round(float(x), 2) for x in numbers]
