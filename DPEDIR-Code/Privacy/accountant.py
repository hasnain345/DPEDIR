from __future__ import annotations

from dataclasses import dataclass, field
import math

@dataclass
class ReleaseLedger:
    """Simple cumulative ledger for distinct descriptor releases.

    Exact session-local cache hits do not call `record`, so they do not create a
    fresh release. Basic composition is deliberately explicit and conservative.
    """
    epsilon_limit: float = math.inf
    delta_limit: float = 1.0
    releases: list[tuple[float, float, str]] = field(default_factory=list)

    @property
    def epsilon_spent(self) -> float:
        if any(math.isinf(e) for e, _, _ in self.releases):
            return math.inf
        return float(sum(e for e, _, _ in self.releases))

    @property
    def delta_spent(self) -> float:
        return float(sum(d for _, d, _ in self.releases))

    def can_release(self, epsilon: float, delta: float) -> bool:
        next_eps = math.inf if math.isinf(epsilon) or math.isinf(self.epsilon_spent) else self.epsilon_spent + epsilon
        return next_eps <= self.epsilon_limit and (self.delta_spent + delta) <= self.delta_limit

    def record(self, epsilon: float, delta: float, release_id: str = '') -> None:
        if not self.can_release(epsilon, delta):
            raise RuntimeError('Approved cumulative privacy budget would be exceeded.')
        self.releases.append((float(epsilon), float(delta), str(release_id)))
