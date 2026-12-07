"""Performance metrics tracking and summary reporting for the simulation."""

import math
from typing import Any, Dict, List, Optional, Tuple
import config
from control.vehicle_controller import VehicleState
from environment.obstacles import ObstacleManager
from safety.emergency_braking import VehicleSafetyState


class SimulationMetrics:
    """Collects runtime telemetry and evaluates path planning performance."""

    def __init__(
        self, vehicle_radius: float = config.VEHICLE_WIDTH / 2.0
    ) -> None:
        self.vehicle_radius = float(vehicle_radius)
        self.total_distance: float = 0.0
        self.total_time: float = 0.0
        self.collision_count: int = 0
        self.braking_events: int = 0
        self.min_clearance: float = float("inf")
        self.trajectory_history: List[Tuple[float, float]] = []

        self._prev_pos: Optional[Tuple[float, float]] = None
        self._prev_safety_state: VehicleSafetyState = VehicleSafetyState.NORMAL

    def record_step(
        self,
        state: VehicleState,
        obstacle_manager: ObstacleManager,
        dt: float,
    ) -> None:
        """Record metrics for a single simulation step."""
        curr_pos = (state.x, state.y)
        self.trajectory_history.append(curr_pos)

        if self._prev_pos is not None:
            self.total_distance += math.hypot(
                curr_pos[0] - self._prev_pos[0],
                curr_pos[1] - self._prev_pos[1],
            )
            self.total_time += dt

        self._prev_pos = curr_pos

        # Count transitions into BRAKING state as emergency braking events
        if (
            state.safety_state == VehicleSafetyState.BRAKING
            and self._prev_safety_state != VehicleSafetyState.BRAKING
        ):
            self.braking_events += 1
        self._prev_safety_state = state.safety_state

        # Measure edge-to-edge clearance against all current obstacles
        for obs in obstacle_manager.get_predicted_obstacles(dt=0.0):
            dist = math.hypot(state.x - obs["x"], state.y - obs["y"])
            clearance = dist - (obs["radius"] + self.vehicle_radius)
            if clearance < self.min_clearance:
                self.min_clearance = clearance
            if clearance <= 0.0:
                self.collision_count += 1

    def get_summary(
        self,
        goal_reached: bool,
        global_replans: int = 0,
        local_replans: int = 0,
    ) -> Dict[str, Any]:
        """Return a formatted summary dictionary of all recorded metrics."""
        avg_speed = (
            self.total_distance / self.total_time if self.total_time > 0.0 else 0.0
        )
        return {
            "goal_reached": goal_reached,
            "total_distance_m": round(self.total_distance, 2),
            "total_time_s": round(self.total_time, 2),
            "average_speed_mps": round(avg_speed, 2),
            "collision_count": self.collision_count,
            "braking_events": self.braking_events,
            "min_clearance_m": (
                round(self.min_clearance, 2)
                if self.min_clearance != float("inf")
                else None
            ),
            "global_replans": global_replans,
            "local_replans": local_replans,
        }


if __name__ == "__main__":
    from environment.obstacles import StaticObstacle

    manager = ObstacleManager()
    manager.add_static(StaticObstacle(x=10.0, y=24.0, radius=1.0))

    metrics = SimulationMetrics()
    s1 = VehicleState(x=4.0, y=20.0, theta=0.0, speed=5.0, safety_state=VehicleSafetyState.NORMAL)
    s2 = VehicleState(x=9.0, y=20.0, theta=0.0, speed=5.0, safety_state=VehicleSafetyState.NORMAL)
    s3 = VehicleState(x=11.0, y=20.0, theta=0.0, speed=2.0, safety_state=VehicleSafetyState.BRAKING)

    metrics.record_step(s1, manager, dt=0.0)
    metrics.record_step(s2, manager, dt=1.0)
    metrics.record_step(s3, manager, dt=0.5)

    summary = metrics.get_summary(goal_reached=True, global_replans=1, local_replans=3)
    print("Metrics Summary:", summary)

    assert summary["total_distance_m"] == 7.0
    assert summary["total_time_s"] == 1.5
    assert summary["collision_count"] == 0
    assert summary["braking_events"] == 1
    assert abs(summary["min_clearance_m"] - 2.12) < 0.05

    print("Module 6.1 (evaluation/metrics.py) tests passed successfully!")