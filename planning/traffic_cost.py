"""Traffic-aware cost calculations for global Hybrid A* path planning."""

from environment.traffic import TrafficSimulator


class TrafficCostEvaluator:
    """Evaluates congestion penalties along candidate global search steps."""

    def __init__(
        self,
        traffic_sim: TrafficSimulator,
        search_radius: float = 8.0,
        lambda_weight: float = 1.5,
    ) -> None:
        """Initialize the traffic cost evaluator.

        Args:
            traffic_sim: Active TrafficSimulator tracking dynamic agents.
            search_radius: Radius around (x, y) to measure traffic density.
            lambda_weight: Weight multiplier (lambda) applied to congestion cost.
        """
        self.traffic_sim = traffic_sim
        self.search_radius = float(search_radius)
        self.lambda_weight = float(lambda_weight)

    def get_traffic_cost(self, x: float, y: float) -> float:
        """Return raw local congestion cost C_traffic at (x, y)."""
        return self.traffic_sim.get_local_traffic_density(
            x=x, y=y, radius=self.search_radius
        )

    def compute_step_cost(self, step_size: float, x: float, y: float) -> float:
        """Compute total incremental step cost: delta_s + lambda * C_traffic."""
        c_traffic = self.get_traffic_cost(x, y)
        return float(step_size) + (self.lambda_weight * c_traffic)


if __name__ == "__main__":
    from environment.road import Road
    from environment.obstacles import ObstacleManager

    road = Road()
    manager = ObstacleManager()
    sim = TrafficSimulator(road, manager)
    sim.load_default_scenario()

    evaluator = TrafficCostEvaluator(sim, search_radius=8.0, lambda_weight=1.5)

    # Near veh_slow at (22, 20) -> higher cost
    cost_congested = evaluator.compute_step_cost(step_size=1.0, x=22.0, y=20.0)
    # Far from traffic at (50, 26) -> baseline step cost (1.0)
    cost_clear = evaluator.compute_step_cost(step_size=1.0, x=50.0, y=26.0)

    print(f"Step cost in congested zone (22, 20): {cost_congested:.2f}")
    print(f"Step cost in clear zone (50, 26):     {cost_clear:.2f}")

    assert cost_congested > cost_clear
    assert abs(cost_clear - 1.0) < 1e-6

    print("Module 3.1 (planning/traffic_cost.py) tests passed successfully!")