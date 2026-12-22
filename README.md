# Aerodynamic Drag Effects in 2-Point and 3-Point Basketball Shots

**Engineering Mechanics (AS2071) — Major Assignment**  
Ho Chi Minh City University of Technology (HCMUT) — VNU-HCM  
**Class:** `CC01` (`CLC_HK261`) | **Instructor:** Nguyễn Văn Tú | **Group:** Group D

---

## Overview

This repository contains the final LaTeX report, MATLAB simulator, Python verification & plotting pipeline, numerical results, and publication-quality figures analyzing how **quadratic aerodynamic drag** ($F_d = \frac{1}{2}\rho C_d A v^2$) affects projectile trajectories, optimal launch angles, rim entry angles, and mechanical energy dissipation for standardized FIBA Size 7 **2-point** ($D_2 = 4.20\text{ m}$) and **3-point** ($D_3 = 6.75\text{ m}$) basketball shots.

Three core Engineering Mechanics tools are integrated:

1. **Particle Kinematics (Cartesian Coordinates):** Closed-form drag-free parabolic baseline ($v_x(t)$, $v_y(t)$, $y(x)$, required speed $v_{0,\mathrm{id}}(\alpha)$, and minimum-speed angle).
2. **Particle Kinetics (Coupled Nonlinear ODEs & Hodograph Formulation):** Newton's Second Law with quadratic drag solved via 4th-order Runge–Kutta (RK4) and 45-step bisection, cross-checked against the time-eliminated hodograph integral in slope $p = v_y/v_x$.
3. **Principle of Work and Kinetic Energy:** Energy dissipation balance separating conservative gravity from negative drag work $U_{\mathrm{drag}} = -b \int_0^{t_f} v^3\,dt$.

---

## Key Verified Results

Unified input parameters (SI): $g = 9.81\text{ m/s}^2$, $\rho = 1.225\text{ kg/m}^3$, $m = 0.624\text{ kg}$, $d_b = 0.239\text{ m}$, $C_d = 0.50$, $h_0 = 2.00\text{ m}$, $H = 3.05\text{ m}$, $d_r = 0.45\text{ m}$.

| Shot | Min-$v_0$ Launch Angle $\alpha$ | Compensated Speed $v_0$ (vs. Ideal) | Shortfall if Using $v_{0,\mathrm{id}}$ | Mechanical Energy Lost $\Delta E_{\mathrm{lost}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **2-Point ($4.20\text{ m}$)** | $51.25^\circ$ | $7.569\text{ m/s}$ ($+4.16\%$) | $0.403\text{ m}$ | $2.055\text{ J}$ ($6.82\%\,E_1$, $11.50\%\,T_1$) |
| **3-Point ($6.75\text{ m}$)** | $48.50^\circ$ | $9.372\text{ m/s}$ ($+6.55\%$) | $0.846\text{ m}$ | $5.077\text{ J}$ ($12.80\%\,E_1$, $18.53\%\,T_1$) |

**Numerical cross-verification:**
- RK4 vs. semi-analytical hodograph quadrature: max position error $|\Delta y|_{\max} = 1.23 \times 10^{-6}\text{ m}$ ($|\Delta x|_{\max} = 1.07 \times 10^{-11}\text{ m}$).
- Work–energy closure residual: $|\Delta E_{\mathrm{lost}} + U_{\mathrm{drag}}|_{\max} = 5.57 \times 10^{-6}\text{ J}$.

### Preview Figures

![Trajectory Comparison](figures/fig2_trajectories.png)

![Mechanical Energy Evolution](figures/fig4_energy_evolution.png)

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`main.pdf`](main.pdf) | Final compiled A4 report (13 pages: main body pp. 1–10, References p. 11, MATLAB Appendix pp. 12–13) |
| [`main.tex`](main.tex) | XeLaTeX source for the final report |
| [`basketball_drag_sim.m`](basketball_drag_sim.m) | MATLAB RK4 + 45-step bisection simulator (no toolboxes required) |
| [`simulate_and_plot.py`](simulate_and_plot.py) | Python RK4, bisection, hodograph verification, JSON export, and plotting script |
| [`results_summary.json`](results_summary.json) | Structured numerical output from the Python simulation |
| [`figures/`](figures/) | Generated figures (`fig2`–`fig5` in PNG & PDF) and cover logo |

---

## How to Run

### Python Simulation & Figure Generation
Requires Python $\ge 3.10$ with `numpy`, `scipy`, and `matplotlib`:

```bash
pip install numpy scipy matplotlib
python simulate_and_plot.py
```

This regenerates `results_summary.json` and the four plots inside `figures/`, and runs hodograph and energy-closure checks.

### MATLAB Simulation
Requires base MATLAB (R2016b or newer) or GNU Octave:

```matlab
basketball_drag_sim
```

### Rebuild the PDF Report (XeLaTeX)
```bash
xelatex main.tex
xelatex main.tex
```

---

## Authors — Group D

| No. | Full Name | Role & Responsibility |
| :---: | :--- | :--- |
| 1 | **Nguyễn Lê Minh Hùng** | **Group Leader** — Coordination, Introduction, Problem Formulation, Conclusion & Editing |
| 2 | **Hồ Xuân Hãn** | Particle Kinematics (Cartesian Coordinates) & Ideal Baseline Model |
| 3 | **Nguyễn Quang Đăng** | Particle Kinetics (Quadratic-Drag ODEs) & Hodograph Formulation |
| 4 | **Trần Đình Nhật Tiến** | Work–Kinetic Energy Theorem, Energy Dissipation Balance & Discussion |
| 5 | **Hồ Minh Khang** | MATLAB & Python Numerical Simulation (RK4, Bisection), Plots & Code |
