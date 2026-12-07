"""Hierarchical global and local replanning coordinator."""

import math
from typing import List, Optional, Tuple
import config
from control.vehicle_controller import VehicleState
from planning.hybrid_astar import HybridAStarPlanner
from planning.polynomial_planner import CandidateTrajectory, PolynomialLocalPlanner
from safety.collision_checker import CollisionChecker
from safety.emergency_braking import VehicleSafetyState
from safety.risk_assessment import RiskAssessor


class ReplanningManager:
    """Coordinates global Hybrid A* routing and reactive local polynomial replanning."""

    def __init__(
        self,
        global_planner: HybridAStarPlanner,
        local_planner: PolynomialLocalPlanner,
        collision_checker: CollisionChecker,
        risk_assessor: RiskAssessor,
        deviation_threshold: float = 6.0,
    ) -> None:
        self.global_planner = global_planner
        self.local_planner = local_planner
        self.collision_checker = collision_checker
        self.risk_assessor = risk_assessor
        self.deviation_threshold = float(deviation_threshold)

        self.global_path: Optional[List[Tuple[float, float, float]]] = None
        self.active_trajectory: Optional[CandidateTrajectory] = None
        self.last_candidates: List[CandidateTrajectory] = []
        self.global_replan_count: int = 0
        self.local_replan_count: int = 0

    def compute_global_path(
        self,
        start: Tuple[float, float, float] = config.START_POSITION,
        goal: Tuple[float, float, float] = config.GOAL_POSITION,
    ) -> Optional[List[Tuple[float, float, float]]]:
        """Compute or refresh the global Hybrid A* route."""
        self.global_path = self.global_planner.plan(start=start, goal=goal)
        if self.global_path is not None:
            self.global_replan_count += 1
        return self.global_path

    def _distance_to_global_path(self, x: float, y: float) -> float:
        """Compute shortest Euclidean distance from (x, y) to the global path."""
        if not self.global_path:
            return float("inf")
        return min(math.hypot(x - gx, y - gy) for gx, gy, _ in self.global_path)

    def get_local_target(
        self,
        x: float,
        y: float,
        goal: Tuple[float, float, float] = config.GOAL_POSITION,
    ) -> Tuple[float, float]:
        """Find target (horizon_x, target_y) ahead on the global path."""
        lookahead = self.local_planner.lookahead_distance
        target_x = min(float(goal[0]), x + lookahead)

        if not self.global_path:
            return (target_x, float(goal[1]))

        # Find the global waypoint closest to target_x ahead of current x
        best_wp = self.global_path[-1]
        best_diff = float("inf")
        for gx, gy, _ in self.global_path:
            if gx >= x:
                diff = abs(gx - target_x)
                if diff < best_diff:
                    best_diff = diff
                    best_wp = (gx, gy, 0.0)

        return (max(x + 1.0, best_wp[0]), best_wp[1])

    def update_plan(
        self,
        vehicle_state: VehicleState,
        goal: Tuple[float, float, float] = config.GOAL_POSITION,
    ) -> Optional[CandidateTrajectory]:
        """Run reactive local replanning and trigger global replanning if needed."""
        start_pose = (
            vehicle_state.x,
            vehicle_state.y,
            math.degrees(vehicle_state.theta),
        )

        # Recompute global path if missing or if ego vehicle deviated significantly
        if (
            self.global_path is None
            or self._distance_to_global_path(vehicle_state.x, vehicle_state.y)
            > self.deviation_threshold
        ):
            self.compute_global_path(start=start_pose, goal=goal)

        horizon_x, target_y = self.get_local_target(
            vehicle_state.x, vehicle_state.y, goal=goal
        )

        # Generate local polynomial candidates using cruise speed when stopped/braking
        plan_speed = (
            vehicle_state.speed
            if vehicle_state.safety_state == VehicleSafetyState.NORMAL and vehicle_state.speed > 0.5
            else 5.0
        )

        candidates = self.local_planner.generate_candidates(
            current_x=vehicle_state.x,
            current_y=vehicle_state.y,
            target_y=target_y,
            speed=plan_speed,
            horizon_x=horizon_x,
        )
        self.last_candidates = candidates
        self.local_replan_count += 1

        safe_candidates = self.collision_checker.filter_safe_trajectories(candidates)
        best_result = self.risk_assessor.select_best_trajectory(
            safe_candidates, self.global_path
        )

        if best_result is None:
            self.active_trajectory = None
            return None

        self.active_trajectory = best_result[0]
        return self.active_trajectory


if __name__ == "__main__":
    from environment.road import Road
    from environment.obstacles import ObstacleManager
    from environment.traffic import TrafficSimulator
    from planning.traffic_cost import TrafficCostEvaluator
    from safety.emergency_braking import EmergencyBrakingSystem

    road = Road()
    manager = ObstacleManager()
    sim = TrafficSimulator(road, manager)
    sim.load_default_scenario()

    traffic_eval = TrafficCostEvaluator(sim)
    global_planner = HybridAStarPlanner(road, manager, traffic_evaluator=traffic_eval)
    local_planner = PolynomialLocalPlanner(road)
    checker = CollisionChecker(manager)
    assessor = RiskAssessor()
    ebs = EmergencyBrakingSystem(manager)

    replanner = ReplanningManager(
        global_planner, local_planner, checker, assessor
    )

    state = VehicleState(x=4.0, y=20.0, theta=0.0, speed=5.0)
    chosen = replanner.update_plan(state)

    assert replanner.global_path is not None
    assert chosen is not None
    print(
        f"Global replans: {replanner.global_replan_count} | "
        f"Local replans: {replanner.local_replan_count} | "
        f"Chosen local amplitude: {chosen.amplitude}"
    )

    print("Module 5.2 (control/replanning.py) tests passed successfully!")