"""Road geometry and drivable area definitions for the 2D simulation."""

from typing import Dict
import config


class Road:
    """Represents a 2D straight road corridor within the simulation world."""

    def __init__(
        self,
        width: float = config.WORLD_WIDTH,
        height: float = config.WORLD_HEIGHT,
        road_center_y: float = config.START_POSITION[1],
        road_width: float = 16.0,
    ) -> None:
        """Initialize road dimensions and drivable corridor bounds.

        Args:
            width: Total world width along X-axis.
            height: Total world height along Y-axis.
            road_center_y: Centerline Y-coordinate of the drivable road.
            road_width: Total drivable width of the road along Y-axis.
        """
        self.width = float(width)
        self.height = float(height)
        self.road_center_y = float(road_center_y)
        self.road_width = float(road_width)

        half_road = self.road_width / 2.0
        self.road_y_min = max(0.0, self.road_center_y - half_road)
        self.road_y_max = min(self.height, self.road_center_y + half_road)

    def is_inside_bounds(self, x: float, y: float) -> bool:
        """Check whether (x, y) lies within the overall world boundaries."""
        return 0.0 <= x <= self.width and 0.0 <= y <= self.height

    def is_drivable(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Check whether (x, y) is inside world bounds and within the drivable road.

        Args:
            x: X-coordinate to check.
            y: Y-coordinate to check.
            margin: Optional safety buffer (e.g., half vehicle width) from road edges.
        """
        if not (0.0 + margin <= x <= self.width - margin):
            return False
        return (self.road_y_min + margin) <= y <= (self.road_y_max - margin)

    def get_boundaries(self) -> Dict[str, float]:
        """Return world limits and drivable road Y boundaries."""
        return {
            "x_min": 0.0,
            "x_max": self.width,
            "y_min": 0.0,
            "y_max": self.height,
            "road_y_min": self.road_y_min,
            "road_y_max": self.road_y_max,
        }

    def get_road_info(self) -> Dict[str, float]:
        """Return summary metadata of the road configuration."""
        return {
            "world_width": self.width,
            "world_height": self.height,
            "road_center_y": self.road_center_y,
            "road_width": self.road_width,
            "road_y_min": self.road_y_min,
            "road_y_max": self.road_y_max,
        }


if __name__ == "__main__":
    road = Road()
    info = road.get_road_info()
    print("Road Info:", info)

    # Test 1: Center of road (drivable)
    assert road.is_inside_bounds(30.0, 20.0) is True
    assert road.is_drivable(30.0, 20.0) is True

    # Test 2: Off-road shoulder (inside world, outside drivable corridor)
    assert road.is_inside_bounds(30.0, 5.0) is True
    assert road.is_drivable(30.0, 5.0) is False

    # Test 3: Boundary edge cases
    assert road.is_drivable(0.0, info["road_y_min"]) is True
    assert road.is_drivable(0.0, info["road_y_min"], margin=config.VEHICLE_WIDTH / 2.0) is False

    # Test 4: Out of world bounds
    assert road.is_inside_bounds(-1.0, 20.0) is False
    assert road.is_drivable(65.0, 20.0) is False

    print("Module 2.1 (environment/road.py) tests passed successfully!")