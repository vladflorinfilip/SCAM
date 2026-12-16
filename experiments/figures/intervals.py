"""Confidence intervals for the paper's binomial proportions."""

from math import sqrt


def wilson(successes, total):
    """Return the two-sided 95% Wilson interval, including boundary proportions."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Expected a positive total and 0 <= successes <= total")
    p = successes / total
    z = 1.96
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, min(p, center - radius)), min(1.0, max(p, center + radius))
