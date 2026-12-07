"""Dynamic traffic simulation and congestion density queries."""

import math
from environment.road import Road
from environment.obstacles import ObstacleManager, StaticObstacle, DynamicObstacle


class TrafficSimulator:
    """Updates moving vehicles and pedestrians and computes local traffic density."""

    def __init__(self, road: Road, obstacle_manager: ObstacleManager) -> None:
        self.road = road
        self.obstacle_manager = obstacle_manager

    def step(self, dt: float) -> None:
        """Advance all dynamic obstacles by dt seconds and enforce road bounds."""
        bounds = self.road.get_boundaries()

        for obs in self.obstacle_manager.dynamic_obstacles:
            obs.update(dt)

            if obs.obstacle_type == "vehicle":
                # Wrap vehicles smoothly along the X-axis so traffic stays continuous
                if obs.x > bounds["x_max"]:
                    obs.x = bounds["x_min"]
                elif obs.x < bounds["x_min"]:
                    obs.x = bounds["x_max"]
            elif obs.obstacle_type == "pedestrian":
                # Reverse pedestrian crossing direction when reaching road edges
                if obs.y >= bounds["road_y_max"] - obs.radius:
                    obs.y = bounds["road_y_max"] - obs.radius
                    obs.vy = -abs(obs.vy)
                elif obs.y <= bounds["road_y_min"] + obs.radius:
                    obs.y = bounds["road_y_min"] + obs.radius
                    obs.vy = abs(obs.vy)

    def get_local_traffic_density(self, x: float, y: float, radius: float = 8.0) -> float:
        """Estimate normalized traffic congestion around (x, y) within a given radius.

        Used by Hybrid A* to penalize congested areas without treating moving cars
        as permanent static walls.
        """
        if radius <= 0.0:
            return 0.0

        density_score = 0.0
        for obs in self.obstacle_manager.dynamic_obstacles:
            dist = math.hypot(obs.x - x, obs.y - y)
            if dist <= radius:
                # Closer moving obstacles contribute a higher congestion penalty
                density_score += 1.0 - (dist / radius)

        return density_score

    def load_default_scenario(self) -> None:
        """Populate a balanced 60x40 test scenario with static and dynamic obstacles."""
        self.obstacle_manager.clear()

        # Static obstacles (placed so alternative lanes remain open)
        self.obstacle_manager.add_static(StaticObstacle(x=16.0, y=22.5, radius=1.2, obstacle_type="static"))
        self.obstacle_manager.add_static(StaticObstacle(x=28.0, y=17.5, radius=1.2, obstacle_type="static"))
        self.obstacle_manager.add_static(StaticObstacle(x=42.0, y=22.0, radius=1.2, obstacle_type="static"))

        # Moving vehicles
        self.obstacle_manager.add_dynamic(
            DynamicObstacle("veh_slow", x=22.0, y=20.0, vx=2.0, vy=0.0, radius=1.3, obstacle_type="vehicle")
        )
        self.obstacle_manager.add_dynamic(
            DynamicObstacle("veh_fast", x=10.0, y=16.0, vx=4.5, vy=0.0, radius=1.3, obstacle_type="vehicle")
        )

        # Crossing pedestrian near x = 48
        self.obstacle_manager.add_dynamic(
            DynamicObstacle("ped_cross", x=48.0, y=13.0, vx=0.0, vy=1.5, radius=0.6, obstacle_type="pedestrian")
        )


if __name__ == "__main__":
    road = Road()
    manager = ObstacleManager()
    sim = TrafficSimulator(road, manager)
    sim.load_default_scenario()

    initial_density = sim.get_local_traffic_density(22.0, 20.0, radius=8.0)
    print(f"Initial congestion near (22, 20): {initial_density:.2f}")
    assert initial_density >= 1.0

    # Simulate 10 steps of dt = 0.5s (5 seconds total)
    for step_idx in range(10):
        sim.step(dt=0.5)

    print("Positions after 5.0s simulation:")
    for obs in manager.dynamic_obstacles:
        print(f"  {obs.obstacle_id} ({obs.obstacle_type}): x={obs.x:.2f}, y={obs.y:.2f}")

    # Verify movement occurred
    veh_slow = manager.dynamic_obstacles[0]
    ped_cross = manager.dynamic_obstacles[2]
    assert abs(veh_slow.x - 32.0) < 1e-6  # 22.0 + 2.0 * 5.0
    assert abs(ped_cross.y - 20.5) < 1e-6  # 13.0 + 1.5 * 5.0

    print("Module 2.3 (environment/traffic.py) tests passed successfully!")