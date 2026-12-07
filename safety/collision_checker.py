"""Time-aware hard collision detection for static and moving obstacles."""

import math
from typing import List, Tuple
import config
from environment.obstacles import ObstacleManager
from planning.polynomial_planner import CandidateTrajectory


class CollisionChecker:
    """Performs hard collision filtering against static and predicted dynamic obstacles."""

    def __init__(
        self,
        obstacle_manager: ObstacleManager,
        vehicle_radius: float = config.VEHICLE_WIDTH / 2.0,
        safety_margin: float = 0.5,
    ) -> None:
        self.obstacle_manager = obstacle_manager
        self.vehicle_radius = float(vehicle_radius)
        self.safety_margin = float(safety_margin)

    def check_trajectory(
        self, trajectory: CandidateTrajectory
    ) -> Tuple[bool, float]:
        """Check whether a candidate trajectory is collision-free across its timestamps.

        Returns:
            (is_safe, min_clearance):
                is_safe is True iff no point collides with any static or predicted
                dynamic obstacle. min_clearance is the smallest edge-to-edge buffer
                observed along the trajectory (negative if colliding).
        """
        min_clearance = float("inf")

        for pt in trajectory.points:
            predicted_obstacles = self.obstacle_manager.get_predicted_obstacles(dt=pt.t)
            for obs in predicted_obstacles:
                dist = math.hypot(pt.x - obs["x"], pt.y - obs["y"])
                required_dist = obs["radius"] + self.vehicle_radius + self.safety_margin
                clearance = dist - required_dist

                if clearance < min_clearance:
                    min_clearance = clearance

                if clearance <= 0.0:
                    return (False, clearance)

        return (True, min_clearance)

    def filter_safe_trajectories(
        self, candidates: List[CandidateTrajectory]
    ) -> List[Tuple[CandidateTrajectory, float]]:
        """Filter out any colliding trajectories and return (trajectory, min_clearance) pairs."""
        safe_candidates: List[Tuple[CandidateTrajectory, float]] = []
        for candidate in candidates:
            is_safe, min_clearance = self.check_trajectory(candidate)
            if is_safe:
                safe_candidates.append((candidate, min_clearance))
        return safe_candidates


if __name__ == "__main__":
    from environment.road import Road
    from environment.obstacles import StaticObstacle, DynamicObstacle
    from planning.polynomial_planner import PolynomialLocalPlanner

    road = Road()
    manager = ObstacleManager()
    # Place a static block directly on the straight path at (18, 20)
    manager.add_static(StaticObstacle(x=18.0, y=20.0, radius=1.5, obstacle_type="roadblock"))
    # Place a moving car ahead in the upper lane
    manager.add_dynamic(
        DynamicObstacle("car_upper", x=14.0, y=23.5, vx=3.0, vy=0.0, radius=1.2, obstacle_type="vehicle")
    )

    planner = PolynomialLocalPlanner(road)
    candidates = planner.generate_candidates(
        current_x=10.0, current_y=20.0, target_y=20.0, speed=5.0
    )

    checker = CollisionChecker(manager)
    safe_list = checker.filter_safe_trajectories(candidates)

    print(f"Total candidates: {len(candidates)} | Safe candidates: {len(safe_list)}")
    safe_amps = [c.amplitude for c, _ in safe_list]
    print(f"Safe amplitudes: {safe_amps}")

    # Straight path (amplitude 0.0) must be rejected due to static obstacle at (18, 20)
    assert 0.0 not in safe_amps
    assert len(safe_list) > 0

    print("Module 4.1 (safety/collision_checker.py) tests passed successfully!")