# Module-by-Module Technical Documentation
**Project:** 2D Smart Autonomous Vehicle Path Planner  
**Architecture:** Hierarchical Global-Local Motion Planning with Two-Stage Safety Filtering

---

## Project Directory Overview

```text
Smart Autonomous Vehicle Path Planner/
├── config.py                  # Global constants, world dimensions, and vehicle specs
├── main.py                    # Closed-loop simulation runner and integration entry point
├── MODULE_DETAILS.md          # Complete technical reference for all 6 modules
├── environment/
│   ├── road.py                # 2D drivable road boundaries and lane geometry
│   ├── obstacles.py           # Static and dynamic obstacle state + future prediction
│   └── traffic.py             # Dynamic traffic simulation and scenario loader
├── planning/
│   ├── traffic_cost.py        # Spatial traffic density cost evaluation
│   ├── hybrid_astar.py        # Kinematic global path planner (Hybrid A*)
│   └── polynomial_planner.py  # Local quartic-bump trajectory generator
├── safety/
│   ├── collision_checker.py   # Time-parameterized hard collision rejection
│   ├── risk_assessment.py     # Multi-objective trajectory risk ranking
│   └── emergency_braking.py   # Kinematic stopping distance & braking state machine
├── control/
│   ├── vehicle_controller.py  # Lookahead trajectory tracking and speed controller
│   └── replanning.py          # Hierarchical global/local replanning coordinator
├── evaluation/
│   └── metrics.py             # Telemetry logging and performance summary generator
└── visualization/
    └── dashboard.py           # Real-time 2D Matplotlib simulation visualizer