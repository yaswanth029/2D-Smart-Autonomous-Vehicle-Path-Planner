"""Lightweight 2D Matplotlib dashboard for live autonomous vehicle simulation."""

import math
from typing import List, Optional, Tuple
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import config
from control.vehicle_controller import VehicleState
from environment.obstacles import ObstacleManager
from environment.road import Road
from planning.polynomial_planner import CandidateTrajectory
from safety.emergency_braking import VehicleSafetyState


class SimulationDashboard:
    """Real-time 2D visualizer for road, traffic, planned paths, and vehicle state."""

    def __init__(self, road: Road, pause_time: float = 0.05) -> None:
        self.road = road
        self.pause_time = float(pause_time)

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(11, 6))
        self.fig.canvas.manager.set_window_title(config.PROJECT_NAME)

    def _get_vehicle_color(self, safety_state: VehicleSafetyState) -> str:
        """Map safety state to a clear visual indicator color."""
        if safety_state == VehicleSafetyState.BRAKING:
            return "#f39c12"  # Orange
        if safety_state == VehicleSafetyState.STOPPED:
            return "#e74c3c"  # Red
        return "#2ecc71"      # Green (NORMAL)

    def update(
        self,
        vehicle_state: VehicleState,
        obstacle_manager: ObstacleManager,
        global_path: Optional[List[Tuple[float, float, float]]] = None,
        candidates: Optional[List[CandidateTrajectory]] = None,
        active_trajectory: Optional[CandidateTrajectory] = None,
        trajectory_history: Optional[List[Tuple[float, float]]] = None,
        sim_time: float = 0.0,
    ) -> None:
        """Redraw a single frame of the 2D simulation dashboard."""
        self.ax.clear()
        bounds = self.road.get_boundaries()

        # 1. Draw off-road background and drivable road corridor
        self.ax.set_facecolor("#dfe6e9")
        road_rect = patches.Rectangle(
            (bounds["x_min"], bounds["road_y_min"]),
            bounds["x_max"] - bounds["x_min"],
            bounds["road_y_max"] - bounds["road_y_min"],
            facecolor="#2d3436",
            edgecolor="none",
            zorder=1,
        )
        self.ax.add_patch(road_rect)

        # Road edge lines and center dashed divider
        self.ax.axhline(bounds["road_y_min"], color="white", linewidth=2.0, zorder=2)
        self.ax.axhline(bounds["road_y_max"], color="white", linewidth=2.0, zorder=2)
        self.ax.axhline(
            self.road.road_center_y,
            color="#ffeaa7",
            linestyle="--",
            linewidth=1.2,
            alpha=0.7,
            zorder=2,
        )

        # 2. Draw Start and Goal markers
        sx, sy, _ = config.START_POSITION
        gx, gy, _ = config.GOAL_POSITION
        self.ax.scatter([sx], [sy], color="#00cec9", s=90, marker="s", label="Start", zorder=4)
        self.ax.scatter([gx], [gy], color="#fdcb6e", s=120, marker="*", label="Goal", zorder=4)

        # 3. Draw Global Hybrid A* path
        if global_path:
            gx_list = [p[0] for p in global_path]
            gy_list = [p[1] for p in global_path]
            self.ax.plot(
                gx_list,
                gy_list,
                color="#74b9ff",
                linestyle="--",
                linewidth=1.5,
                alpha=0.8,
                label="Global Hybrid A*",
                zorder=3,
            )

        # 4. Draw candidate local polynomial trajectories
        if candidates:
            for cand in candidates:
                cx = [pt.x for pt in cand.points]
                cy = [pt.y for pt in cand.points]
                self.ax.plot(
                    cx, cy, color="#b2bec3", linewidth=0.7, alpha=0.35, zorder=3
                )

        # 5. Draw selected safe local trajectory
        if active_trajectory and active_trajectory.points:
            ax_list = [pt.x for pt in active_trajectory.points]
            ay_list = [pt.y for pt in active_trajectory.points]
            self.ax.plot(
                ax_list,
                ay_list,
                color="#55efc4",
                linewidth=2.5,
                label="Selected Local Path",
                zorder=5,
            )

        # 6. Draw driven trajectory trail
        if trajectory_history and len(trajectory_history) > 1:
            hx = [p[0] for p in trajectory_history]
            hy = [p[1] for p in trajectory_history]
            self.ax.plot(
                hx, hy, color="#ffeaa7", linewidth=1.5, alpha=0.9, label="Driven Path", zorder=4
            )

        # 7. Draw static and dynamic obstacles
        for obs in obstacle_manager.static_obstacles:
            circle = patches.Circle(
                (obs.x, obs.y), obs.radius, color="#636e72", ec="black", zorder=6
            )
            self.ax.add_patch(circle)

        for obs in obstacle_manager.dynamic_obstacles:
            color = "#0984e3" if obs.obstacle_type == "vehicle" else "#d63031"
            circle = patches.Circle(
                (obs.x, obs.y), obs.radius, color=color, ec="white", zorder=6
            )
            self.ax.add_patch(circle)
            self.ax.text(
                obs.x,
                obs.y + obs.radius + 0.4,
                obs.obstacle_id,
                color="white",
                fontsize=7,
                ha="center",
                zorder=7,
            )

        # 8. Draw Ego Vehicle
        ego_color = self._get_vehicle_color(vehicle_state.safety_state)
        ego_circle = patches.Circle(
            (vehicle_state.x, vehicle_state.y),
            config.VEHICLE_WIDTH / 2.0,
            color=ego_color,
            ec="white",
            linewidth=1.5,
            zorder=8,
        )
        self.ax.add_patch(ego_circle)

        # Heading arrow
        dx = 2.0 * math.cos(vehicle_state.theta)
        dy = 2.0 * math.sin(vehicle_state.theta)
        self.ax.arrow(
            vehicle_state.x,
            vehicle_state.y,
            dx,
            dy,
            head_width=0.6,
            head_length=0.6,
            fc="white",
            ec="white",
            zorder=9,
        )

        # 9. Formatting & Telemetry HUD
        self.ax.set_xlim(bounds["x_min"], bounds["x_max"])
        self.ax.set_ylim(bounds["y_min"], bounds["y_max"])
        self.ax.set_xlabel("X Position (m)")
        self.ax.set_ylabel("Y Position (m)")
        self.ax.set_title(
            f"{config.PROJECT_NAME} | Time: {sim_time:.1f}s | "
            f"Speed: {vehicle_state.speed:.2f} m/s | State: {vehicle_state.safety_state.value}",
            fontsize=11,
            fontweight="bold",
        )
        self.ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

        plt.draw()
        plt.pause(self.pause_time)

    def close(self) -> None:
        """Keep final frame visible cleanly or close interactive mode."""
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    from environment.traffic import TrafficSimulator

    road = Road()
    manager = ObstacleManager()
    sim = TrafficSimulator(road, manager)
    sim.load_default_scenario()

    dashboard = SimulationDashboard(road, pause_time=0.2)
    test_state = VehicleState(x=8.0, y=20.0, theta=0.0, speed=5.0)
    dashboard.update(
        vehicle_state=test_state,
        obstacle_manager=manager,
        global_path=[(4.0, 20.0, 0.0), (30.0, 20.0, 0.0), (56.0, 20.0, 0.0)],
        sim_time=0.0,
    )
    plt.close(dashboard.fig)
    print("Module 6.2 (visualization/dashboard.py) tests passed successfully!")