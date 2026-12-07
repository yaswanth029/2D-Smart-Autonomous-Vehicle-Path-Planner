"""Static and dynamic obstacle models and management for 2D simulation."""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any


@dataclass
class StaticObstacle:
    """Represents a stationary circular obstacle in the 2D environment."""

    x: float
    y: float
    radius: float
    obstacle_type: str = "static"

    def get_position(self) -> Tuple[float, float]:
        """Return the (x, y) center coordinates."""
        return (self.x, self.y)


@dataclass
class DynamicObstacle:
    """Represents a moving circular obstacle (vehicle or pedestrian)."""

    obstacle_id: str
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    heading: float = 0.0
    obstacle_type: str = "vehicle"

    def predict_position(self, dt: float) -> Tuple[float, float]:
        """Predict future (x, y) position after dt seconds assuming constant velocity."""
        return (self.x + self.vx * dt, self.y + self.vy * dt)

    def update(self, dt: float) -> None:
        """Advance the obstacle's current position by dt seconds."""
        self.x += self.vx * dt
        self.y += self.vy * dt


class ObstacleManager:
    """Stores and manages all static and dynamic obstacles in the world."""

    def __init__(self) -> None:
        self.static_obstacles: List[StaticObstacle] = []
        self.dynamic_obstacles: List[DynamicObstacle] = []

    def add_static(self, obstacle: StaticObstacle) -> None:
        """Add a static obstacle to the environment."""
        self.static_obstacles.append(obstacle)

    def add_dynamic(self, obstacle: DynamicObstacle) -> None:
        """Add a dynamic obstacle to the environment."""
        self.dynamic_obstacles.append(obstacle)

    def clear(self) -> None:
        """Remove all static and dynamic obstacles."""
        self.static_obstacles.clear()
        self.dynamic_obstacles.clear()

    def get_predicted_obstacles(self, dt: float = 0.0) -> List[Dict[str, Any]]:
        """Return a unified list of all static and predicted dynamic obstacle states at time +dt."""
        obstacles: List[Dict[str, Any]] = []

        for idx, obs in enumerate(self.static_obstacles):
            obstacles.append(
                {
                    "id": f"static_{idx}",
                    "x": obs.x,
                    "y": obs.y,
                    "radius": obs.radius,
                    "type": obs.obstacle_type,
                    "is_dynamic": False,
                }
            )

        for obs in self.dynamic_obstacles:
            pred_x, pred_y = obs.predict_position(dt)
            obstacles.append(
                {
                    "id": obs.obstacle_id,
                    "x": pred_x,
                    "y": pred_y,
                    "radius": obs.radius,
                    "type": obs.obstacle_type,
                    "is_dynamic": True,
                }
            )

        return obstacles


if __name__ == "__main__":
    manager = ObstacleManager()

    # Add static obstacle matching our 60x40 map scale
    manager.add_static(StaticObstacle(x=20.0, y=20.0, radius=1.5, obstacle_type="roadblock"))

    # Add moving car (vx = 4.0 m/s) and crossing pedestrian (vy = 1.2 m/s)
    car = DynamicObstacle(
        obstacle_id="car_1", x=30.0, y=22.0, vx=4.0, vy=0.0, radius=1.5, obstacle_type="vehicle"
    )
    ped = DynamicObstacle(
        obstacle_id="ped_1", x=40.0, y=13.0, vx=0.0, vy=1.2, radius=0.6, obstacle_type="pedestrian"
    )
    manager.add_dynamic(car)
    manager.add_dynamic(ped)

    # Verify prediction at dt = 0.0 and dt = 2.0 seconds
    snap_0 = manager.get_predicted_obstacles(dt=0.0)
    snap_2 = manager.get_predicted_obstacles(dt=2.0)

    print("At dt=0.0s:", snap_0)
    print("At dt=2.0s:", snap_2)

    assert snap_2[0]["x"] == 20.0 and snap_2[0]["y"] == 20.0  # Static stays put
    assert snap_2[1]["x"] == 38.0 and snap_2[1]["y"] == 22.0  # Car moves +8m in X
    assert abs(snap_2[2]["y"] - 15.4) < 1e-6  # Pedestrian moves +2.4m in Y

    print("Module 2.2 (environment/obstacles.py) tests passed successfully!")