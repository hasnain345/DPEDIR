from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import norm

@dataclass(frozen=True)
class DPConfig:
    epsilon: float = 5.0
    delta: float = 1e-5
    clip_bound: float = 1.0
    adjacency: str = 'replacement'

    @property
    def sensitivity(self) -> float:
        if self.adjacency == 'replacement':
            return 2.0 * float(self.clip_bound)
        if self.adjacency == 'add_remove':
            return float(self.clip_bound)
        raise ValueError(f'Unsupported adjacency: {self.adjacency}')


def clip_l2(x: np.ndarray, clip_bound: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm_x = float(np.linalg.norm(x.reshape(-1), ord=2))
    if norm_x == 0.0 or norm_x <= clip_bound:
        return x.copy()
    return (x * (float(clip_bound) / norm_x)).astype(np.float32)


def gaussian_delta(epsilon: float, sigma: float, sensitivity: float) -> float:
    """Exact delta of the Gaussian mechanism for a fixed epsilon.

    This evaluates the privacy-loss tail expression for two Gaussian releases
    separated by L2 sensitivity `sensitivity`.
    """
    if sigma <= 0 or sensitivity <= 0:
        return 1.0
    a = sensitivity / (2.0 * sigma) - epsilon * sigma / sensitivity
    b = -sensitivity / (2.0 * sigma) - epsilon * sigma / sensitivity
    # Use exp(epsilon) directly for manuscript-scale eps <= 10.
    return float(norm.cdf(a) - math.exp(epsilon) * norm.cdf(b))


def analytical_gaussian_sigma(epsilon: float, delta: float, sensitivity: float) -> float:
    """Calibrate Gaussian noise by monotone bisection on the exact delta expression."""
    if math.isinf(epsilon):
        return 0.0
    if epsilon <= 0:
        raise ValueError('epsilon must be positive or infinity.')
    if not (0.0 < delta < 1.0):
        raise ValueError('delta must lie in (0, 1).')
    if sensitivity <= 0:
        return 0.0

    low = 0.0
    high = max(float(sensitivity), 1e-6)
    while gaussian_delta(epsilon, high, sensitivity) > delta:
        high *= 2.0
        if high > 1e12:
            raise RuntimeError('Failed to bracket analytical Gaussian sigma.')

    for _ in range(100):
        mid = 0.5 * (low + high)
        if gaussian_delta(epsilon, mid, sensitivity) > delta:
            low = mid
        else:
            high = mid
    return float(high)


def classical_gaussian_sigma(epsilon: float, delta: float, sensitivity: float) -> float:
    if math.isinf(epsilon):
        return 0.0
    return float(sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon)


def privatize_vector(
    x: np.ndarray,
    config: DPConfig,
    rng: np.random.Generator | None = None,
    analytical: bool = True,
) -> tuple[np.ndarray, dict]:
    """Clip the complete descriptor and add calibrated Gaussian noise.

    For epsilon=infinity, the non-private ablation returns the unperturbed input.
    """
    x = np.asarray(x, dtype=np.float32)
    if math.isinf(float(config.epsilon)):
        return x.copy(), {
            'epsilon': float('inf'), 'delta': float(config.delta), 'clip_bound': float(config.clip_bound),
            'sensitivity': 0.0, 'sigma': 0.0, 'clipped': False,
        }
    clipped = clip_l2(x, config.clip_bound)
    sensitivity = config.sensitivity
    sigma = analytical_gaussian_sigma(config.epsilon, config.delta, sensitivity) if analytical else classical_gaussian_sigma(config.epsilon, config.delta, sensitivity)
    rng = np.random.default_rng() if rng is None else rng
    noise = rng.normal(loc=0.0, scale=sigma, size=clipped.shape).astype(np.float32)
    released = (clipped + noise).astype(np.float32)
    return released, {
        'epsilon': float(config.epsilon), 'delta': float(config.delta), 'clip_bound': float(config.clip_bound),
        'sensitivity': float(sensitivity), 'sigma': float(sigma), 'clipped': True,
    }
