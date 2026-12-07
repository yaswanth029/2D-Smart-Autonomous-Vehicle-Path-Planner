"""Main entry point for the Smart Autonomous Vehicle Path Planner simulation."""

import config
from control.replanning import ReplanningManager
from control.vehicle_controller import VehicleController
from environment.obstacles import ObstacleManager
from environment.road import Road
from environment.traffic import TrafficSimulator
from evaluation.metrics import SimulationMetrics
from planning.hybrid_astar import HybridAStarPlanner
from planning.polynomial_planner import PolynomialLocalPlanner
from planning.traffic_cost import TrafficCostEvaluator
from safety.collision_checker import CollisionChecker
from safety.emergency_braking import EmergencyBrakingSystem
from safety.risk_assessment import RiskAssessor
from visualization.dashboard import SimulationDashboard


def run_simulation(
    dt: float = 0.2,
    max_steps: int = 300,
    enable_visualization: bool = True,
) -> None:
    """Initialize all modules and execute the closed-loop autonomous driving simulation."""
    print(f"=== Starting {config.PROJECT_NAME} ({config.SIMULATION_MODE} Mode) ===")

    # 1. Environment Setup
    road = Road()
    obstacle_manager = ObstacleManager()
    traffic_sim = TrafficSimulator(road, obstacle_manager)
    traffic_sim.load_default_scenario()

    # 2. Global & Local Planners
    traffic_evaluator = TrafficCostEvaluator(
        traffic_sim, search_radius=8.0, lambda_weight=1.5
    )
    global_planner = HybridAStarPlanner(
        road, obstacle_manager, traffic_evaluator=traffic_evaluator
    )
    local_planner = PolynomialLocalPlanner(road)

    # 3. Safety & Risk Systems
    collision_checker = CollisionChecker(obstacle_manager)
    risk_assessor = RiskAssessor()
    emergency_braking = EmergencyBrakingSystem(obstacle_manager)

    # 4. Control & Replanning Coordinator
    controller = VehicleController(emergency_braking, target_speed=5.0)
    replanner = ReplanningManager(
        global_planner=global_planner,
        local_planner=local_planner,
        collision_checker=collision_checker,
        risk_assessor=risk_assessor,
    )

    # 5. Evaluation & Visualization
    metrics = SimulationMetrics()
    dashboard = (
        SimulationDashboard(road, pause_time=0.05) if enable_visualization else None
    )

    # Compute initial global Hybrid A* path
    global_path = replanner.compute_global_path()
    if global_path is None:
        print("ERROR: Global Hybrid A* planner could not find an initial path.")
        return
    print(f"Initial Global Hybrid A* route computed ({len(global_path)} waypoints).")

    # 6. Closed-Loop Simulation Execution
    sim_time = 0.0
    goal_reached = False

    for step in range(max_steps):
        # Record current telemetry
        metrics.record_step(controller.state, obstacle_manager, dt=0.0 if step == 0 else dt)

        # Check goal arrival
        if controller.has_reached_goal(tolerance=2.0):
            goal_reached = True
            print(f"\nGoal reached at t = {sim_time:.1f}s!")
            break

        # Update local trajectory plan (and global path if deviated)
        active_traj = replanner.update_plan(controller.state)

        # Render live dashboard frame
        if dashboard is not None:
            dashboard.update(
                vehicle_state=controller.state,
                obstacle_manager=obstacle_manager,
                global_path=replanner.global_path,
                candidates=replanner.last_candidates,
                active_trajectory=active_traj,
                trajectory_history=metrics.trajectory_history,
                sim_time=sim_time,
            )

        # Advance vehicle motion and dynamic traffic
        controller.step(active_traj, dt=dt)
        traffic_sim.step(dt=dt)
        sim_time += dt

    # Final dashboard frame & summary output
    if dashboard is not None:
        dashboard.update(
            vehicle_state=controller.state,
            obstacle_manager=obstacle_manager,
            global_path=replanner.global_path,
            candidates=replanner.last_candidates,
            active_trajectory=replanner.active_trajectory,
            trajectory_history=metrics.trajectory_history,
            sim_time=sim_time,
        )

    summary = metrics.get_summary(
        goal_reached=goal_reached,
        global_replans=replanner.global_replan_count,
        local_replans=replanner.local_replan_count,
    )

    print("\n=== Simulation Evaluation Summary ===")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    if dashboard is not None:
        print("\nClose the Matplotlib window to exit.")
        dashboard.close()


if __name__ == "__main__":
    run_simulation(dt=0.2, max_steps=300, enable_visualization=True)