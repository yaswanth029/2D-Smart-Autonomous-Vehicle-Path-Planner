"""Ego vehicle motion controller for trajectory tracking and speed control."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import config
from planning.polynomial_planner import CandidateTrajectory
from safety.emergency_braking import EmergencyBrakingSystem, VehicleSafetyState


@dataclass
class VehicleState:
    """Current kinematic state of the ego vehicle."""

    x: float
    y: float
    theta: float  # radians
    speed: float  # m/s
    safety_state: VehicleSafetyState = VehicleSafetyState.NORMAL


class VehicleController:
    """Tracks the selected local trajectory and updates ego vehicle state."""

    def __init__(
        self,
        emergency_braking: EmergencyBrakingSystem,
        target_speed: float = 5.0,
        acceleration: float = 2.5,
        lookahead_dist: float = 2.0,
    ) -> None:
        self.emergency_braking = emergency_braking
        self.target_speed = min(float(target_speed), float(config.MAX_SPEED))
        self.acceleration = float(acceleration)
        self.lookahead_dist = float(lookahead_dist)

        start_x, start_y, start_deg = config.START_POSITION
        self.state = VehicleState(
            x=float(start_x),
            y=float(start_y),
            theta=math.radians(float(start_deg)),
            speed=self.target_speed,
            safety_state=VehicleSafetyState.NORMAL,
        )

    def reset(
        self,
        start: Tuple[float, float, float] = config.START_POSITION,
        initial_speed: Optional[float] = None,
    ) -> None:
        """Reset ego vehicle to start state."""
        self.state = VehicleState(
            x=float(start[0]),
            y=float(start[1]),
            theta=math.radians(float(start[2])),
            speed=self.target_speed if initial_speed is None else float(initial_speed),
            safety_state=VehicleSafetyState.NORMAL,
        )

    def _find_target_point(
        self, trajectory: CandidateTrajectory
    ) -> Tuple[float, float]:
        """Select a lookahead waypoint along the active candidate trajectory."""
        for pt in trajectory.points:
            dist = math.hypot(pt.x - self.state.x, pt.y - self.state.y)
            if dist >= self.lookahead_dist and pt.x >= self.state.x:
                return (pt.x, pt.y)
        last_pt = trajectory.points[-1]
        return (last_pt.x, last_pt.y)

    def step(
        self,
        trajectory: Optional[CandidateTrajectory],
        dt: float,
    ) -> VehicleState:
        """Advance vehicle position and speed by dt seconds."""
        has_safe_traj = trajectory is not None and len(trajectory.points) > 1

        safety_state, updated_speed = self.emergency_braking.evaluate_and_update(
            x=self.state.x,
            y=self.state.y,
            current_speed=self.state.speed,
            has_safe_trajectory=has_safe_traj,
            dt=dt,
        )
        self.state.safety_state = safety_state

        if safety_state == VehicleSafetyState.NORMAL:
            # Smoothly accelerate back to cruise target_speed if resuming from a stop
            if updated_speed < self.target_speed:
                updated_speed = min(
                    self.target_speed, updated_speed + self.acceleration * dt
                )
        self.state.speed = updated_speed

        if self.state.speed <= 0.0 or not has_safe_traj:
            return self.state

        assert trajectory is not None
        tx, ty = self._find_target_point(trajectory)
        desired_theta = math.atan2(ty - self.state.y, tx - self.state.x)

        # Smooth heading update toward lookahead point
        angle_diff = (desired_theta - self.state.theta + math.pi) % (2.0 * math.pi) - math.pi
        max_turn = math.radians(45.0) * dt
        turn = max(-max_turn, min(max_turn, angle_diff))
        self.state.theta = (self.state.theta + turn + math.pi) % (2.0 * math.pi) - math.pi

        self.state.x += self.state.speed * math.cos(self.state.theta) * dt
        self.state.y += self.state.speed * math.sin(self.state.theta) * dt
        return self.state

    def has_reached_goal(
        self,
        goal: Tuple[float, float, float] = config.GOAL_POSITION,
        tolerance: float = 2.0,
    ) -> bool:
        """Check whether the ego vehicle has arrived within tolerance of the goal."""
        return math.hypot(self.state.x - goal[0], self.state.y - goal[1]) <= tolerance


if __name__ == "__main__":
    from environment.road import Road
    from environment.obstacles import ObstacleManager
    from planning.polynomial_planner import PolynomialLocalPlanner

    road = Road()
    manager = ObstacleManager()
    ebs = EmergencyBrakingSystem(manager)
    controller = VehicleController(ebs, target_speed=5.0)

    planner = PolynomialLocalPlanner(road)
    candidates = planner.generate_candidates(
        current_x=controller.state.x,
        current_y=controller.state.y,
        target_y=20.0,
        speed=controller.state.speed,
    )
    straight_traj = [c for c in candidates if c.amplitude == 0.0][0]

    # Step 4 times with dt = 0.5s (2.0s total -> should advance ~10.0m along X)
    for _ in range(4):
        state = controller.step(straight_traj, dt=0.5)

    print(
        f"After 2.0s tracking: x={state.x:.2f}, y={state.y:.2f}, "
        f"speed={state.speed:.2f}, state={state.safety_state.value}"
    )
    assert abs(state.x - 14.0) < 0.2
    assert abs(state.y - 20.0) < 0.2
    assert state.safety_state == VehicleSafetyState.NORMAL

    print("Module 5.1 (control/vehicle_controller.py) tests passed successfully!")