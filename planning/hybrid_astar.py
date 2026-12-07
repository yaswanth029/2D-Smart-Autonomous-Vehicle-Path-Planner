"""Global Hybrid A* path planner with bicycle kinematics and traffic-aware cost."""

import heapq
import math
from typing import Dict, List, Optional, Tuple
import config
from environment.road import Road
from environment.obstacles import ObstacleManager
from planning.traffic_cost import TrafficCostEvaluator


class HybridAStarPlanner:
    """Forward-only Hybrid A* global planner matching the 60x40 simulation world."""

    def __init__(
        self,
        road: Road,
        obstacle_manager: ObstacleManager,
        traffic_evaluator: Optional[TrafficCostEvaluator] = None,
        wheelbase: float = 2.5,
        max_steer_deg: float = 28.0,
        step_size: float = 1.0,
        collision_radius: float = 1.2,
        obstacle_margin: float = 0.5,
        xy_resolution: float = 1.0,
        heading_bins: int = 36,
        goal_tolerance: float = 2.0,
        heading_tolerance_deg: float = 25.0,
        max_expansions: int = 100000,
    ) -> None:
        self.road = road
        self.obstacle_manager = obstacle_manager
        self.traffic_evaluator = traffic_evaluator

        self.wheelbase = wheelbase
        self.max_steer = math.radians(max_steer_deg)
        self.step_size = step_size
        self.collision_radius = collision_radius
        self.obstacle_margin = obstacle_margin
        self.xy_resolution = xy_resolution
        self.heading_bins = heading_bins
        self.goal_tolerance = goal_tolerance
        self.heading_tolerance = math.radians(heading_tolerance_deg)
        self.max_expansions = max_expansions

        # 5 discrete steering primitives: full left, half left, straight, half right, full right
        self.steer_angles = [
            -self.max_steer,
            -0.5 * self.max_steer,
            0.0,
            0.5 * self.max_steer,
            self.max_steer,
        ]

    @staticmethod
    def _normalize_angle(theta: float) -> float:
        """Normalize angle to [-pi, pi)."""
        return (theta + math.pi) % (2.0 * math.pi) - math.pi

    def _discretize_state(self, x: float, y: float, theta: float) -> Tuple[int, int, int]:
        """Convert continuous (x, y, theta) into discrete grid indices."""
        ix = int(round(x / self.xy_resolution))
        iy = int(round(y / self.xy_resolution))
        norm_theta = (theta + 2.0 * math.pi) % (2.0 * math.pi)
        bin_size = (2.0 * math.pi) / self.heading_bins
        itheta = int(norm_theta / bin_size) % self.heading_bins
        return (ix, iy, itheta)

    def _is_state_valid(self, x: float, y: float) -> bool:
        """Check road boundaries and static obstacles (moving cars handled locally)."""
        if not self.road.is_drivable(x, y, margin=self.collision_radius):
            return False

        for obs in self.obstacle_manager.static_obstacles:
            dist = math.hypot(x - obs.x, y - obs.y)
            if dist <= (obs.radius + self.collision_radius + self.obstacle_margin):
                return False

        return True

    def _simulate_motion(
        self, x: float, y: float, theta: float, steer: float, substeps: int = 4
    ) -> Optional[Tuple[float, float, float]]:
        """Step forward using bicycle kinematics and check intermediate substeps."""
        sub_step = self.step_size / substeps
        curr_x, curr_y, curr_theta = x, y, theta

        for _ in range(substeps):
            curr_x += sub_step * math.cos(curr_theta)
            curr_y += sub_step * math.sin(curr_theta)
            curr_theta = self._normalize_angle(
                curr_theta + (sub_step / self.wheelbase) * math.tan(steer)
            )
            if not self._is_state_valid(curr_x, curr_y):
                return None

        return (curr_x, curr_y, curr_theta)

    def _is_goal_reached(
        self, x: float, y: float, theta: float, goal: Tuple[float, float, float]
    ) -> bool:
        """Check position and heading tolerance against goal."""
        dist = math.hypot(x - goal[0], y - goal[1])
        if dist > self.goal_tolerance:
            return False
        angle_diff = abs(self._normalize_angle(theta - goal[2]))
        return angle_diff <= self.heading_tolerance

    @staticmethod
    def _reconstruct_path(
        parent_map: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]],
        state_map: Dict[Tuple[int, int, int], Tuple[float, float, float]],
        current_key: Tuple[int, int, int],
    ) -> List[Tuple[float, float, float]]:
        """Trace back from goal node to start node."""
        path: List[Tuple[float, float, float]] = []
        key: Optional[Tuple[int, int, int]] = current_key
        while key is not None:
            path.append(state_map[key])
            key = parent_map[key]
        path.reverse()
        return path

    def plan(
        self,
        start: Tuple[float, float, float] = config.START_POSITION,
        goal: Tuple[float, float, float] = config.GOAL_POSITION,
    ) -> Optional[List[Tuple[float, float, float]]]:
        """Run Hybrid A* search from start to goal."""
        start_state = (float(start[0]), float(start[1]), math.radians(float(start[2])))
        goal_state = (float(goal[0]), float(goal[1]), math.radians(float(goal[2])))

        if not self._is_state_valid(start_state[0], start_state[1]):
            return None

        start_key = self._discretize_state(*start_state)
        open_heap: List[Tuple[float, int, Tuple[int, int, int]]] = []
        counter = 0

        g_score: Dict[Tuple[int, int, int], float] = {start_key: 0.0}
        state_map: Dict[Tuple[int, int, int], Tuple[float, float, float]] = {
            start_key: start_state
        }
        parent_map: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {
            start_key: None
        }

        h0 = math.hypot(goal_state[0] - start_state[0], goal_state[1] - start_state[1])
        heapq.heappush(open_heap, (h0, counter, start_key))

        expansions = 0
        while open_heap and expansions < self.max_expansions:
            _, _, current_key = heapq.heappop(open_heap)
            curr_x, curr_y, curr_theta = state_map[current_key]
            expansions += 1

            if self._is_goal_reached(curr_x, curr_y, curr_theta, goal_state):
                path = self._reconstruct_path(parent_map, state_map, current_key)
                path.append(goal_state)
                return path

            for steer in self.steer_angles:
                next_state = self._simulate_motion(curr_x, curr_y, curr_theta, steer)
                if next_state is None:
                    continue

                nx, ny, ntheta = next_state
                next_key = self._discretize_state(nx, ny, ntheta)

                # Step cost includes optional traffic congestion penalty
                if self.traffic_evaluator is not None:
                    step_cost = self.traffic_evaluator.compute_step_cost(
                        self.step_size, nx, ny
                    )
                else:
                    step_cost = self.step_size

                # Small penalty on sharp steering to encourage smooth global routes
                step_cost += 0.1 * abs(steer)
                tentative_g = g_score[current_key] + step_cost

                if tentative_g < g_score.get(next_key, float("inf")):
                    g_score[next_key] = tentative_g
                    state_map[next_key] = next_state
                    parent_map[next_key] = current_key
                    h_cost = math.hypot(goal_state[0] - nx, goal_state[1] - ny)
                    counter += 1
                    heapq.heappush(open_heap, (tentative_g + h_cost, counter, next_key))

        return None


if __name__ == "__main__":
    from environment.traffic import TrafficSimulator

    road = Road()
    manager = ObstacleManager()
    sim = TrafficSimulator(road, manager)
    sim.load_default_scenario()

    traffic_eval = TrafficCostEvaluator(sim, search_radius=8.0, lambda_weight=1.5)
    planner = HybridAStarPlanner(road, manager, traffic_evaluator=traffic_eval)

    path = planner.plan()
    assert path is not None, "Hybrid A* failed to find a valid path!"

    print(f"Global path found with {len(path)} waypoints.")
    print(f"  Start waypoint: ({path[0][0]:.2f}, {path[0][1]:.2f}, {math.degrees(path[0][2]):.1f} deg)")
    print(f"  End waypoint:   ({path[-1][0]:.2f}, {path[-1][1]:.2f}, {math.degrees(path[-1][2]):.1f} deg)")

    # Verify every waypoint clears static obstacles and stays on the road
    for wx, wy, _ in path:
        assert road.is_drivable(wx, wy, margin=planner.collision_radius)
        for obs in manager.static_obstacles:
            assert math.hypot(wx - obs.x, wy - obs.y) > (
                obs.radius + planner.collision_radius + planner.obstacle_margin
            )

    print("Module 3.2 (planning/hybrid_astar.py) tests passed successfully!")