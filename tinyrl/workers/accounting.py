"""Measure wall time and divide GPU time equally among concurrent model calls."""

from dataclasses import dataclass
from time import monotonic_ns

from tinyrl.types import Charge


@dataclass
class GpuTimer:
  gpus: int
  active: int = 0
  last_ns: int = 0
  service_ms: float = 0.0  # GPU milliseconds an always-active call would have accumulated

  def _change_active(self, delta: int) -> tuple[int, float]:
    now = monotonic_ns()
    if self.active:
      self.service_ms += (now - self.last_ns) * self.gpus / (1_000_000 * self.active)
    self.last_ns, self.active = now, self.active + delta
    return now, self.service_ms

  async def run(self, call, charge: Charge):
    start, initial_ms = self._change_active(1)
    try:
      return await call
    finally:
      end, final_ms = self._change_active(-1)
      charge.busy_ms += (end - start) // 1_000_000
      charge.gpu_ms += final_ms - initial_ms
