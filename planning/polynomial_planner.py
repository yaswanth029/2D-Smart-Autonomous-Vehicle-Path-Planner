"""Local quartic-bump polynomial trajectory generator with time parameterization."""

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple
import config
from environment.road import Road


@dataclass
class TrajectoryPoint:
    """Single time-stamped waypoint along a local candidate trajectory."""

    x: float
    y: float
    theta: float
    t: float
    v: float


@dataclass
class CandidateTrajectory:
    """Represents one candidate local path with geometry, timing, and cost metrics."""

    amplitude: float
    points: List[TrajectoryPoint] = field(default_factory=list)
    length: float = 0.0
    duration: float = 0.0
    smoothness: float = 0.0


class PolynomialLocalPlanner:
    """Generates time-parameterized quartic bump candidate paths around obstacles."""

    def __init__(
        self,
        road: Road,
        lookahead_distance: float = 10.0,
        num_samples: int = 40,
        max_amplitude: float = 7.5,
        amplitude_step: float = 0.75,
        vehicle_margin: float = config.VEHICLE_WIDTH / 2.0,
    ) -> None:
        self.road = road
        self.lookahead_distance = float(lookahead_distance)
        self.num_samples = int(num_samples)
        self.max_amplitude = float(max_amplitude)
        self.amplitude_step = float(amplitude_step)
        self.vehicle_margin = float(vehicle_margin)

    def _get_candidate_amplitudes(self) -> List[float]:
        """Generate symmetric lateral bump amplitudes centered at 0.0."""
        amplitudes: List[float] = []
        steps = int(round(self.max_amplitude / self.amplitude_step))
        for i in range(-steps, steps + 1):
            amplitudes.append(round(i * self.amplitude_step, 4))
        return amplitudes

    def generate_candidates(
        self,
        current_x: float,
        current_y: float,
        target_y: float,
        speed: float,
        horizon_x: Optional[float] = None,
    ) -> List[CandidateTrajectory]:
        """Generate drivable, time-parameterized local candidate trajectories.

        Uses the quartic bump profile:
            y(u) = baseline_y(u) + A * 16 * u^2 * (1 - u)^2   for u in [0, 1]
        """
        end_x = (
            min(self.road.width, current_x + self.lookahead_distance)
            if horizon_x is None
            else min(self.road.width, float(horizon_x))
        )
        dx_total = end_x - current_x
        if dx_total <= 0.5:
            return []

        effective_speed = max(float(speed), 1.0)
        candidates: List[CandidateTrajectory] = []

        for amp in self._get_candidate_amplitudes():
            points: List[TrajectoryPoint] = []
            valid = True
            total_length = 0.0
            elapsed_time = 0.0
            smoothness_cost = 0.0

            prev_x, prev_y, prev_theta = current_x, current_y, 0.0

            for i in range(self.num_samples + 1):
                u = i / self.num_samples
                x = current_x + u * dx_total
                baseline_y = current_y + u * (target_y - current_y)
                bump = amp * 16.0 * (u ** 2) * ((1.0 - u) ** 2)
                y = baseline_y + bump

                if not self.road.is_drivable(x, y, margin=self.vehicle_margin):
                    valid = False
                    break

                if i == 0:
                    theta = 0.0
                else:
                    seg_dx = x - prev_x
                    seg_dy = y - prev_y
                    seg_len = math.hypot(seg_dx, seg_dy)
                    theta = math.atan2(seg_dy, seg_dx)
                    total_length += seg_len
                    elapsed_time += seg_len / effective_speed
                    if i > 1:
                        dtheta = (theta - prev_theta + math.pi) % (2.0 * math.pi) - math.pi
                        smoothness_cost += dtheta ** 2

                points.append(
                    TrajectoryPoint(
                        x=x, y=y, theta=theta, t=elapsed_time, v=effective_speed
                    )
                )
                prev_x, prev_y, prev_theta = x, y, theta

            if valid and len(points) > 1:
                candidates.append(
                    CandidateTrajectory(
                        amplitude=amp,
                        points=points,
                        length=total_length,
                        duration=elapsed_time,
                        smoothness=smoothness_cost,
                    )
                )

        return candidates


if __name__ == "__main__":
    road = Road()
    local_planner = PolynomialLocalPlanner(road)

    candidates = local_planner.generate_candidates(
        current_x=10.0, current_y=20.0, target_y=20.0, speed=5.0
    )

    print(f"Generated {len(candidates)} drivable candidate trajectories from (10, 20).")
    assert len(candidates) > 5

    straight = [c for c in candidates if c.amplitude == 0.0][0]
    print(
        f"  Straight path: length={straight.length:.2f}m, "
        f"duration={straight.duration:.2f}s, points={len(straight.points)}"
    )
    assert abs(straight.length - 10.0) < 1e-6
    assert abs(straight.duration - 2.0) < 1e-6

    print("Module 3.3 (planning/polynomial_planner.py) tests passed successfully!")