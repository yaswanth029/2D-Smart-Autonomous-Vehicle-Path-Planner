"""Adaptive risk assessment and multi-objective scoring for safe local trajectories."""

import math
from typing import List, Optional, Tuple
from planning.polynomial_planner import CandidateTrajectory


class RiskAssessor:
    """Ranks collision-free candidate trajectories using J = w1*L + w2*R + w3*S + w4*D + w5*T."""

    def __init__(
        self,
        w_length: float = 1.0,
        w_risk: float = 4.0,
        w_smoothness: float = 2.5,
        w_deviation: float = 1.5,
        w_time: float = 1.0,
    ) -> None:
        self.w_length = float(w_length)
        self.w_risk = float(w_risk)
        self.w_smoothness = float(w_smoothness)
        self.w_deviation = float(w_deviation)
        self.w_time = float(w_time)

    @staticmethod
    def _compute_proximity_risk(min_clearance: float) -> float:
        """Convert minimum obstacle clearance into an inverse-clearance risk score."""
        if min_clearance == float("inf"):
            return 0.0
        # Higher penalty as clearance approaches 0; caps smoothly at large distances
        safe_buffer = max(min_clearance, 0.05)
        return 1.0 / safe_buffer

    @staticmethod
    def _compute_global_deviation(
        trajectory: CandidateTrajectory,
        global_path: Optional[List[Tuple[float, float, float]]],
    ) -> float:
        """Compute average Euclidean distance from trajectory points to the global route."""
        if not global_path or not trajectory.points:
            return 0.0

        total_dev = 0.0
        for pt in trajectory.points:
            min_dist = min(
                math.hypot(pt.x - gx, pt.y - gy) for gx, gy, _ in global_path
            )
            total_dev += min_dist
        return total_dev / len(trajectory.points)

    def score_trajectory(
        self,
        trajectory: CandidateTrajectory,
        min_clearance: float,
        global_path: Optional[List[Tuple[float, float, float]]] = None,
    ) -> float:
        """Calculate total weighted cost J for a single safe candidate trajectory."""
        L = trajectory.length
        R = self._compute_proximity_risk(min_clearance)
        S = trajectory.smoothness
        D = self._compute_global_deviation(trajectory, global_path)
        T = trajectory.duration

        return (
            self.w_length * L
            + self.w_risk * R
            + self.w_smoothness * S
            + self.w_deviation * D
            + self.w_time * T
        )

    def select_best_trajectory(
        self,
        safe_candidates: List[Tuple[CandidateTrajectory, float]],
        global_path: Optional[List[Tuple[float, float, float]]] = None,
    ) -> Optional[Tuple[CandidateTrajectory, float]]:
        """Select the safe candidate trajectory with the minimum total cost J.

        Returns:
            (best_trajectory, best_score) or None if no safe candidates exist.
        """
        if not safe_candidates:
            return None

        best_traj: Optional[CandidateTrajectory] = None
        best_score = float("inf")

        for traj, clearance in safe_candidates:
            score = self.score_trajectory(traj, clearance, global_path)
            if score < best_score:
                best_score = score
                best_traj = traj

        assert best_traj is not None
        return (best_traj, best_score)


if __name__ == "__main__":
    from environment.road import Road
    from environment.obstacles import ObstacleManager, StaticObstacle, DynamicObstacle
    from planning.polynomial_planner import PolynomialLocalPlanner
    from safety.collision_checker import CollisionChecker

    road = Road()
    manager = ObstacleManager()
    manager.add_static(StaticObstacle(x=18.0, y=20.0, radius=1.5, obstacle_type="roadblock"))
    manager.add_dynamic(
        DynamicObstacle("car_upper", x=14.0, y=23.5, vx=3.0, vy=0.0, radius=1.2, obstacle_type="vehicle")
    )

    planner = PolynomialLocalPlanner(road)
    candidates = planner.generate_candidates(
        current_x=10.0, current_y=20.0, target_y=20.0, speed=5.0
    )

    checker = CollisionChecker(manager)
    safe_list = checker.filter_safe_trajectories(candidates)

    # Mock straight global path along y = 20
    mock_global_path = [(float(x), 20.0, 0.0) for x in range(4, 57)]

    assessor = RiskAssessor()
    result = assessor.select_best_trajectory(safe_list, mock_global_path)
    assert result is not None

    best_traj, best_score = result
    print(f"Selected best safe amplitude: {best_traj.amplitude} (cost J = {best_score:.2f})")

    # Among [-7.0, -6.0, -5.0, -4.0], -5.0 or -6.0 balances obstacle clearance vs. global route deviation
    assert best_traj.amplitude in [-6.0, -5.0, -4.0]
    assert assessor.select_best_trajectory([], mock_global_path) is None

    print("Module 4.2 (safety/risk_assessment.py) tests passed successfully!")