"""Emergency braking controller and vehicle safety state machine."""

from enum import Enum
import math
from typing import Tuple
import config
from environment.obstacles import ObstacleManager


class VehicleSafetyState(Enum):
    """Operational safety states for the simulated ego vehicle."""

    NORMAL = "NORMAL"
    BRAKING = "BRAKING"
    STOPPED = "STOPPED"


class EmergencyBrakingSystem:
    """Computes required stopping distance and transitions vehicle safety states."""

    def __init__(
        self,
        obstacle_manager: ObstacleManager,
        reaction_time: float = 0.3,
        max_deceleration: float = 6.0,
        vehicle_radius: float = config.VEHICLE_WIDTH / 2.0,
        safety_buffer: float = 1.0,
        lateral_corridor: float = 2.2,
    ) -> None:
        self.obstacle_manager = obstacle_manager
        self.reaction_time = float(reaction_time)          # tau (seconds)
        self.max_deceleration = float(max_deceleration)    # a (m/s^2)
        self.vehicle_radius = float(vehicle_radius)
        self.safety_buffer = float(safety_buffer)
        self.lateral_corridor = float(lateral_corridor)
        self.state = VehicleSafetyState.NORMAL

    def compute_required_stopping_distance(self, speed: float) -> float:
        """Compute d_required = v * tau + v^2 / (2 * a) + safety_buffer."""
        v = max(0.0, float(speed))
        if v == 0.0:
            return self.safety_buffer
        reaction_dist = v * self.reaction_time
        braking_dist = (v ** 2) / (2.0 * self.max_deceleration)
        return reaction_dist + braking_dist + self.safety_buffer

    def get_forward_obstacle_distance(self, x: float, y: float) -> float:
        """Return edge-to-edge longitudinal distance to the closest obstacle directly ahead."""
        min_forward_dist = float("inf")

        for obs in self.obstacle_manager.get_predicted_obstacles(dt=0.0):
            dx = obs["x"] - x
            dy = abs(obs["y"] - y)

            # Check obstacles ahead within our immediate lane corridor
            if dx > 0.0 and dy <= (obs["radius"] + self.lateral_corridor):
                edge_dist = dx - (obs["radius"] + self.vehicle_radius)
                if edge_dist < min_forward_dist:
                    min_forward_dist = edge_dist

        return min_forward_dist

    def evaluate_and_update(
        self,
        x: float,
        y: float,
        current_speed: float,
        has_safe_trajectory: bool,
        dt: float,
    ) -> Tuple[VehicleSafetyState, float]:
        """Update safety state and compute updated vehicle speed after dt seconds.

        Triggers BRAKING if no safe trajectory exists or if a forward obstacle
        enters the required stopping distance. Resumes NORMAL once safe.
        """
        v = max(0.0, float(current_speed))
        d_required = self.compute_required_stopping_distance(v)
        d_obstacle = self.get_forward_obstacle_distance(x, y)

        hazard_present = (not has_safe_trajectory) or (d_obstacle <= d_required)

        if hazard_present:
            new_speed = max(0.0, v - self.max_deceleration * dt)
            if new_speed <= 0.05:
                new_speed = 0.0
                self.state = VehicleSafetyState.STOPPED
            else:
                self.state = VehicleSafetyState.BRAKING
            return (self.state, new_speed)

        # Path is clear and safe trajectory exists -> resume normal driving
        self.state = VehicleSafetyState.NORMAL
        return (self.state, v)


if __name__ == "__main__":
    from environment.obstacles import DynamicObstacle

    manager = ObstacleManager()
    ebs = EmergencyBrakingSystem(manager, reaction_time=0.3, max_deceleration=6.0)

    # Check stopping distance formula at v = 6.0 m/s:
    # d_req = 6.0*0.3 + 36/(2*6.0) + 1.0 = 1.8 + 3.0 + 1.0 = 5.8m
    d_req = ebs.compute_required_stopping_distance(speed=6.0)
    print(f"Required stopping distance at 6.0 m/s: {d_req:.2f} m")
    assert abs(d_req - 5.8) < 1e-6

    # Scenario 1: Pedestrian suddenly crosses 4.5m ahead with no safe swerve path
    ped = DynamicObstacle("ped_sudden", x=24.5, y=20.0, vx=0.0, vy=0.0, radius=0.6, obstacle_type="pedestrian")
    manager.add_dynamic(ped)

    speed = 6.0
    state, speed = ebs.evaluate_and_update(x=20.0, y=20.0, current_speed=speed, has_safe_trajectory=False, dt=0.5)
    print(f"After 0.5s braking: state={state.value}, speed={speed:.2f} m/s")
    assert state == VehicleSafetyState.BRAKING
    assert abs(speed - 3.0) < 1e-6

    state, speed = ebs.evaluate_and_update(x=20.0, y=20.0, current_speed=speed, has_safe_trajectory=False, dt=0.5)
    print(f"After 1.0s braking: state={state.value}, speed={speed:.2f} m/s")
    assert state == VehicleSafetyState.STOPPED
    assert speed == 0.0

    # Scenario 2: Pedestrian clears the road and a safe trajectory is available -> resume NORMAL
    manager.clear()
    state, speed = ebs.evaluate_and_update(x=20.0, y=20.0, current_speed=speed, has_safe_trajectory=True, dt=0.5)
    print(f"After hazard clears: state={state.value}, speed={speed:.2f} m/s")
    assert state == VehicleSafetyState.NORMAL

    print("Module 4.3 (safety/emergency_braking.py) tests passed successfully!")