<div align="center">

# 🚗 2D Smart Autonomous Vehicle Path Planner

**A modular, hierarchical motion-planning and dynamic collision-avoidance simulator built from scratch in Python.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Matplotlib](https://img.shields.io/badge/Visualization-Matplotlib-11557c?style=for-the-badge)](https://matplotlib.org/)
[![NumPy](https://img.shields.io/badge/Math-NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Architecture](https://img.shields.io/badge/Architecture-Modular%206--Layer-2ecc71?style=for-the-badge)](#-system-architecture)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yaswanth029/2D-Smart-Autonomous-Vehicle-Path-Planner/blob/main/run_demo.ipynb)
</div>

---

## 🌟 Overview

Navigating dynamic environments requires balancing long-horizon route optimality with split-second reactive safety. This project implements a complete **6-module autonomous driving stack** in a 2D `60m × 40m` road environment populated with stationary roadblocks, moving vehicles, and crossing pedestrians.

### 📸 Simulation Output

![Simulation Output](output_demo.png)

---

## 🧠 System Architecture

The planner operates in a closed-loop hierarchy, separating global kinematic routing from high-frequency local trajectory generation and two-stage safety filtering:

```text
┌───────────────────┐     ┌──────────────────────────┐     ┌─────────────────────────┐
│  1. Environment   │────▶│  2. Hierarchical Planner │────▶│  3. Two-Stage Safety    │
│ • 2-Lane Corridor │     │ • Global: Hybrid A*      │     │ • Stage 1: Hard Filter  │
│ • Static Blocks   │     │ • Local: Quartic Bump    │     │ • Stage 2: Risk Scoring │
│ • Moving Traffic  │     │   Polynomials (10m)      │     │ • Emergency Braking     │
└───────────────────┘     └──────────────────────────┘     └────────────┬────────────┘
                                                                        │
┌───────────────────┐     ┌──────────────────────────┐                  │
│  5. Visualization │◀────│  4. Control & Telemetry  │◀─────────────────┘
│ • Live 2D HUD     │     │ • Lookahead Tracking     │
│ • Path Overlays   │     │ • Auto Global Replanning │
└───────────────────┘     └──────────────────────────┘
