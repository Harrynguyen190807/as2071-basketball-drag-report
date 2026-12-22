# -*- coding: utf-8 -*-
"""
2-Point and 3-Point Basketball Shot Trajectory Simulation with Quadratic Aerodynamic Drag.
Cross-verifies three Engineering Mechanics tools: Cartesian Particle Kinematics,
Particle Kinetics (RK4 + Bisection + Hodograph semi-analytical integral), and the
Principle of Work and Kinetic Energy.
"""

import json
import math
import os
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# 1. UNIFIED INPUT PARAMETERS (FIBA Size 7 & ISA Standard Atmosphere at 15 C)
# ==============================================================================
G = 9.81          # Gravitational acceleration (m/s^2)
RHO = 1.225       # Air density at sea level, 15 C (kg/m^3)
M = 0.624         # Basketball mass, FIBA Size 7 (kg)
D_B = 0.239       # Basketball outer diameter (m)
R_B = D_B / 2.0   # Basketball radius (m)
A = math.pi * R_B**2  # Cross-sectional area (m^2)
C_D = 0.50        # Aerodynamic drag coefficient (pebbled sphere)
B = 0.5 * RHO * C_D * A   # Lumped quadratic drag constant b (kg/m)
K = B / M                 # Mass-normalized drag parameter k = b/m (m^-1)

H0 = 2.00         # Release height (m)
H_RIM = 3.05      # Rim center height (m)
DH = H_RIM - H0   # Vertical elevation gain (m)
D_R = 0.45        # Rim inner diameter (m)

D_2PT = 4.20      # 2-point shot horizontal distance (m)
D_3PT = 6.75      # 3-point shot horizontal distance, FIBA arc (m)
DT = 1e-3         # Classical RK4 time step (s)

THETA_MIN_SWISH = math.degrees(math.asin(D_B / D_R))


# ==============================================================================
# 2. TOOL 1: IDEAL CARTESIAN KINEMATICS MODEL (DRAG-FREE BASELINE)
# ==============================================================================
def ideal_shot(alpha_deg, D, h0=H0, H=H_RIM, g=G):
    """Compute exact drag-free kinematic solution reaching rim (D, H)."""
    a = math.radians(alpha_deg)
    dh = H - h0
    denom = D * math.tan(a) - dh
    if denom <= 0.0:
        return None
    v0 = (D / math.cos(a)) * math.sqrt(g / (2.0 * denom))
    vx = v0 * math.cos(a)
    vy0 = v0 * math.sin(a)
    tf = D / vx
    vy_f = vy0 - g * tf
    if vy_f >= 0.0:
        return None
    theta_D = math.degrees(math.atan2(-vy_f, vx))
    y_max = h0 + (vy0**2) / (2.0 * g)
    return {
        "alpha": alpha_deg,
        "v0": v0,
        "tf": tf,
        "theta_D": theta_D,
        "y_max": y_max,
        "vf": math.hypot(vx, vy_f),
    }


def ideal_trajectory(alpha_deg, v0, tf, n_pts=300, h0=H0, g=G):
    """Generate position and velocity time histories for ideal parabolic flight."""
    a = math.radians(alpha_deg)
    t = np.linspace(0.0, tf, n_pts)
    vx0 = v0 * math.cos(a)
    vy0 = v0 * math.sin(a)
    x = vx0 * t
    y = h0 + vy0 * t - 0.5 * g * t**2
    vx = np.full_like(t, vx0)
    vy = vy0 - g * t
    v = np.hypot(vx, vy)
    return t, x, y, vx, vy, v


def exact_ideal_min_angle(D, dh=DH):
    """Exact launch angle minimizing initial speed in vacuum."""
    return 45.0 + 0.5 * math.degrees(math.atan2(dh, D))


# ==============================================================================
# 3. TOOLS 2 & 3: PARTICLE KINETICS (RK4) & WORK-KINETIC ENERGY BALANCE
# ==============================================================================
def rk4_simulate(alpha_deg, v0, k_val=K, b_val=B, m_val=M, h0=H0, H=H_RIM, g=G, dt=DT, store_history=False):
    """Integrate coupled equations of motion via 4th-order Runge-Kutta (RK4)."""
    a = math.radians(alpha_deg)
    x, y = 0.0, h0
    vx, vy = v0 * math.cos(a), v0 * math.sin(a)
    t = 0.0
    y_max = h0
    drag_int = 0.0

    if store_history:
        hist_t = [0.0]
        hist_x = [x]
        hist_y = [y]
        hist_vx = [vx]
        hist_vy = [vy]

    hdt = 0.5 * dt
    dt6 = dt / 6.0

    for _ in range(20000):
        s1 = math.hypot(vx, vy)
        k1vx, k1vy = -k_val * s1 * vx, -g - k_val * s1 * vy

        vx2, vy2 = vx + hdt * k1vx, vy + hdt * k1vy
        s2 = math.hypot(vx2, vy2)
        k2vx, k2vy = -k_val * s2 * vx2, -g - k_val * s2 * vy2

        vx3, vy3 = vx + hdt * k2vx, vy + hdt * k2vy
        s3 = math.hypot(vx3, vy3)
        k3vx, k3vy = -k_val * s3 * vx3, -g - k_val * s3 * vy3

        vx4, vy4 = vx + dt * k3vx, vy + dt * k3vy
        s4 = math.hypot(vx4, vy4)
        k4vx, k4vy = -k_val * s4 * vx4, -g - k_val * s4 * vy4

        nx = x + dt6 * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
        ny = y + dt6 * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4)
        nvx = vx + dt6 * (k1vx + 2.0 * k2vx + 2.0 * k3vx + k4vx)
        nvy = vy + dt6 * (k1vy + 2.0 * k2vy + 2.0 * k3vy + k4vy)

        if ny > y_max:
            y_max = ny

        # Detect descending crossing of rim plane y = H
        if vy < 0.0 and y >= H and ny < H:
            f = (y - H) / (y - ny)
            fx = x + f * (nx - x)
            fy = H
            fvx = vx + f * (nvx - vx)
            fvy = vy + f * (nvy - vy)
            vf = math.hypot(fvx, fvy)
            drag_int += 0.5 * (s1**3 + vf**3) * (f * dt)
            tf = t + f * dt
            theta_D = math.degrees(math.atan2(-fvy, fvx))

            if store_history:
                hist_t.append(tf)
                hist_x.append(fx)
                hist_y.append(fy)
                hist_vx.append(fvx)
                hist_vy.append(fvy)

            T1 = 0.5 * m_val * v0**2
            V1 = m_val * g * h0
            E1 = T1 + V1
            T2 = 0.5 * m_val * vf**2
            V2 = m_val * g * H
            E2 = T2 + V2
            U_drag = -b_val * drag_int
            dE_lost = E1 - E2
            P_drag0 = b_val * (v0**3)

            res = {
                "x_c": fx,
                "tf": tf,
                "v0": v0,
                "vxf": fvx,
                "vyf": fvy,
                "vf": vf,
                "theta_D": theta_D,
                "y_max": y_max,
                "T1": T1,
                "V1": V1,
                "E1": E1,
                "T2": T2,
                "V2": V2,
                "E2": E2,
                "U_drag": U_drag,
                "dE_lost": dE_lost,
                "energy_closure_err": abs(dE_lost + U_drag),
                "eta_E": 100.0 * dE_lost / E1,
                "eta_T": 100.0 * dE_lost / T1,
                "P_drag0": P_drag0,
                "w_eff": D_R * math.sin(math.radians(theta_D)) - D_B,
            }
            if store_history:
                res["t"] = np.array(hist_t)
                res["x"] = np.array(hist_x)
                res["y"] = np.array(hist_y)
                res["vx"] = np.array(hist_vx)
                res["vy"] = np.array(hist_vy)
                res["v"] = np.hypot(res["vx"], res["vy"])
                res["T"] = 0.5 * m_val * res["v"]**2
                res["V"] = m_val * g * res["y"]
                res["E"] = res["T"] + res["V"]
            return res

        if ny < H and nvy < 0.0:
            return None

        s_next = math.hypot(nvx, nvy)
        drag_int += 0.5 * (s1**3 + s_next**3) * dt
        x, y, vx, vy = nx, ny, nvx, nvy
        t += dt

        if store_history:
            hist_t.append(t)
            hist_x.append(x)
            hist_y.append(y)
            hist_vx.append(vx)
            hist_vy.append(vy)

    return None


def solve_v0_drag(alpha_deg, D, k_val=K, b_val=B, m_val=M, h0=H0, H=H_RIM, g=G, dt=DT, store_history=False):
    """Find required launch speed v0 matching x(tf) = D via 45-step bisection."""
    a = math.radians(alpha_deg)
    dh = H - h0
    lo = math.sqrt(2.0 * g * dh) / math.sin(a) + 0.02
    hi = 25.0
    res_hi = rk4_simulate(alpha_deg, hi, k_val, b_val, m_val, h0, H, g, dt, False)
    if res_hi is None or res_hi["x_c"] < D:
        return None

    for _ in range(45):
        mid = 0.5 * (lo + hi)
        res_mid = rk4_simulate(alpha_deg, mid, k_val, b_val, m_val, h0, H, g, dt, False)
        if res_mid is not None and res_mid["x_c"] > D:
            hi = mid
        else:
            lo = mid

    v0_sol = 0.5 * (lo + hi)
    return rk4_simulate(alpha_deg, v0_sol, k_val, b_val, m_val, h0, H, g, dt, store_history)


# ==============================================================================
# 4. INDEPENDENT CROSS-CHECK VIA HODOGRAPH SEMI-ANALYTICAL INTEGRAL
# ==============================================================================
def J_func(p):
    return 0.5 * (p * math.sqrt(1.0 + p**2) + math.asinh(p))


def hodograph_verify(alpha_deg, v0, theta_D_deg, k_val=K, h0=H0, g=G):
    """Evaluate exact trajectory endpoint by integrating over slope p = vy/vx."""
    a = math.radians(alpha_deg)
    p0 = math.tan(a)
    pD = -math.tan(math.radians(theta_D_deg))
    c0 = 1.0 / (v0 * math.cos(a))**2

    def L_func(p):
        return c0 + (2.0 * k_val / g) * (J_func(p0) - J_func(p))

    ix, _ = quad(lambda p: 1.0 / L_func(p), pD, p0, epsabs=1e-10, epsrel=1e-10)
    iy, _ = quad(lambda p: p / L_func(p), pD, p0, epsabs=1e-10, epsrel=1e-10)
    return ix / g, h0 + iy / g


# ==============================================================================
# 5. RUN PARAMETER SWEEP AND EXPORT VERIFIED RESULTS
# ==============================================================================
def analyze_distance(D, label, k_val=K, b_val=B, m_val=M, cd_val=C_D):
    alphas = np.arange(40.0, 70.01, 0.25)
    sweep = []
    best_id = None
    best_dr = None
    best_dE = None
    max_hodo_err_x = 0.0
    max_hodo_err_y = 0.0
    max_energy_err = 0.0

    for al in alphas:
        al_f = float(round(al, 4))
        ri = ideal_shot(al_f, D)
        rd = solve_v0_drag(al_f, D, k_val=k_val, b_val=b_val, m_val=m_val)
        if ri is None or rd is None:
            continue

        xh, yh = hodograph_verify(al_f, rd["v0"], rd["theta_D"], k_val=k_val)
        ex = abs(xh - D)
        ey = abs(yh - H_RIM)
        max_hodo_err_x = max(max_hodo_err_x, ex)
        max_hodo_err_y = max(max_hodo_err_y, ey)
        max_energy_err = max(max_energy_err, rd["energy_closure_err"])

        assert ex < 1e-4, f"Hodograph x error too large: {ex}"
        assert ey < 1e-4, f"Hodograph y error too large: {ey}"
        assert rd["energy_closure_err"] < 1e-4, f"Energy closure error too large: {rd['energy_closure_err']}"

        row = {
            "alpha": al_f,
            "ideal": ri,
            "drag": rd,
            "hodo_x": xh,
            "hodo_y": yh,
        }
        sweep.append(row)

        if best_id is None or ri["v0"] < best_id["ideal"]["v0"]:
            best_id = row
        if best_dr is None or rd["v0"] < best_dr["drag"]["v0"]:
            best_dr = row
        if best_dE is None or rd["dE_lost"] < best_dE["drag"]["dE_lost"]:
            best_dE = row

    al_opt = best_dr["alpha"]
    v0_id_at_opt = best_dr["ideal"]["v0"]
    shortfall_sim = rk4_simulate(al_opt, v0_id_at_opt, k_val=k_val, b_val=b_val, m_val=m_val, store_history=True)
    dx_short = D - shortfall_sim["x_c"] if shortfall_sim else None

    return {
        "label": label,
        "D": D,
        "Cd": cd_val,
        "exact_ideal_vmin_alpha": exact_ideal_min_angle(D),
        "best_ideal": best_id,
        "best_drag": best_dr,
        "best_min_loss": best_dE,
        "shortfall_at_best_drag_alpha": {
            "alpha": al_opt,
            "v0_ideal": v0_id_at_opt,
            "x_c_in_air": shortfall_sim["x_c"] if shortfall_sim else None,
            "dx_short": dx_short,
        },
        "max_hodo_err_x": max_hodo_err_x,
        "max_hodo_err_y": max_hodo_err_y,
        "max_energy_err": max_energy_err,
        "sweep": sweep,
    }


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    res_2pt = analyze_distance(D_2PT, "2-pt")
    res_3pt = analyze_distance(D_3PT, "3-pt")

    b_47 = 0.5 * RHO * 0.47 * A
    k_47 = b_47 / M
    sens_2pt_cd47 = analyze_distance(D_2PT, "2-pt (Cd=0.47)", k_val=k_47, b_val=b_47, cd_val=0.47)
    sens_3pt_cd47 = analyze_distance(D_3PT, "3-pt (Cd=0.47)", k_val=k_47, b_val=b_47, cd_val=0.47)
    sens_2pt_457 = analyze_distance(4.57, "2-pt (4.57m)")

    def compact_row(r):
        return {
            "alpha": r["alpha"],
            "ideal": r["ideal"],
            "drag": {k: v for k, v in r["drag"].items() if not isinstance(v, np.ndarray)},
            "hodo_x": r["hodo_x"],
            "hodo_y": r["hodo_y"],
        }

    key_angles_2pt = [45.0, 50.0, res_2pt["best_drag"]["alpha"], 55.0, 60.0, 65.0]
    key_angles_3pt = [45.0, res_3pt["best_drag"]["alpha"], 50.0, 52.0, 55.0, 60.0, 65.0]

    summary = {
        "parameters": {
            "g": G, "rho": RHO, "m": M, "d_b": D_B, "r_b": R_B,
            "A": A, "C_d": C_D, "b": B, "k": K,
            "h0": H0, "H_rim": H_RIM, "dh": DH, "d_r": D_R,
            "D_2pt": D_2PT, "D_3pt": D_3PT, "dt": DT,
            "theta_min_swish_deg": THETA_MIN_SWISH,
        },
        "two_point": {
            "exact_ideal_vmin_alpha": res_2pt["exact_ideal_vmin_alpha"],
            "best_ideal": compact_row(res_2pt["best_ideal"]),
            "best_drag": compact_row(res_2pt["best_drag"]),
            "best_min_loss": compact_row(res_2pt["best_min_loss"]),
            "shortfall": res_2pt["shortfall_at_best_drag_alpha"],
            "max_hodo_err_x": res_2pt["max_hodo_err_x"],
            "max_hodo_err_y": res_2pt["max_hodo_err_y"],
            "max_energy_err": res_2pt["max_energy_err"],
            "key_rows": [compact_row(r) for r in res_2pt["sweep"] if r["alpha"] in key_angles_2pt],
        },
        "three_point": {
            "exact_ideal_vmin_alpha": res_3pt["exact_ideal_vmin_alpha"],
            "best_ideal": compact_row(res_3pt["best_ideal"]),
            "best_drag": compact_row(res_3pt["best_drag"]),
            "best_min_loss": compact_row(res_3pt["best_min_loss"]),
            "shortfall": res_3pt["shortfall_at_best_drag_alpha"],
            "max_hodo_err_x": res_3pt["max_hodo_err_x"],
            "max_hodo_err_y": res_3pt["max_hodo_err_y"],
            "max_energy_err": res_3pt["max_energy_err"],
            "key_rows": [compact_row(r) for r in res_3pt["sweep"] if r["alpha"] in key_angles_3pt],
        },
        "sensitivity": {
            "two_pt_cd47_best": compact_row(sens_2pt_cd47["best_drag"]),
            "three_pt_cd47_best": compact_row(sens_3pt_cd47["best_drag"]),
            "two_pt_457_best": compact_row(sens_2pt_457["best_drag"]),
        },
    }

    with open(os.path.join(out_dir, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Saved results_summary.json successfully.")
    print(f"2-pt min v0 (drag): alpha={res_2pt['best_drag']['alpha']} deg, v0={res_2pt['best_drag']['drag']['v0']:.3f} m/s, shortfall={res_2pt['shortfall_at_best_drag_alpha']['dx_short']:.3f} m")
    print(f"3-pt min v0 (drag): alpha={res_3pt['best_drag']['alpha']} deg, v0={res_3pt['best_drag']['drag']['v0']:.3f} m/s, shortfall={res_3pt['shortfall_at_best_drag_alpha']['dx_short']:.3f} m")
    print(f"Max hodograph err: x={max(res_2pt['max_hodo_err_x'], res_3pt['max_hodo_err_x']):.2e} m, y={max(res_2pt['max_hodo_err_y'], res_3pt['max_hodo_err_y']):.2e} m")
    print(f"Max energy closure err: {max(res_2pt['max_energy_err'], res_3pt['max_energy_err']):.2e} J")

    # ==========================================================================
    # 6. GENERATE 4 PUBLICATION-GRADE ENGLISH FIGURES (PDF + 400 DPI PNG)
    # ==========================================================================
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
    })

    BLUE = "#005A9C"
    RED = "#D55E00"
    TEAL = "#009E73"
    GRAY = "#555555"
    BLACK = "#1A1A1A"

    al2 = res_2pt["best_drag"]["alpha"]
    al3 = res_3pt["best_drag"]["alpha"]
    id2 = res_2pt["best_drag"]["ideal"]
    id3 = res_3pt["best_drag"]["ideal"]

    dr2_full = solve_v0_drag(al2, D_2PT, store_history=True)
    dr3_full = solve_v0_drag(al3, D_3PT, store_history=True)
    sf2_full = rk4_simulate(al2, id2["v0"], store_history=True)
    sf3_full = rk4_simulate(al3, id3["v0"], store_history=True)

    _, ix2, iy2, _, _, _ = ideal_trajectory(al2, id2["v0"], id2["tf"])
    _, ix3, iy3, _, _, _ = ideal_trajectory(al3, id3["v0"], id3["tf"])

    # --- FIGURE 2: Ideal vs Aerodynamic Drag Trajectories ---
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.85), layout="constrained")
    panels = [
        (axes[0], f"(a) 2-Point Shot ($D_2 = {D_2PT:.2f}\\,\\mathrm{{m}}$, $\\alpha = {al2:.2f}^\\circ$)",
         D_2PT, ix2, iy2, dr2_full, sf2_full, id2),
        (axes[1], f"(b) 3-Point Shot ($D_3 = {D_3PT:.2f}\\,\\mathrm{{m}}$, $\\alpha = {al3:.1f}^\\circ$)",
         D_3PT, ix3, iy3, dr3_full, sf3_full, id3),
    ]
    handles, labels = [], []
    for idx, (ax, title, D, ix, iy, dr, sf, idm) in enumerate(panels):
        l1, = ax.plot(ix, iy, color=BLUE, ls="--", lw=1.6,
                      label="Ideal (drag-free, hits rim)")
        l2, = ax.plot(dr["x"], dr["y"], color=RED, ls="-", lw=1.9,
                      label="Real (with drag, compensated $v_0$)")
        l3, = ax.plot(sf["x"], sf["y"], color=GRAY, ls=":", lw=1.5,
                      label="With drag using $v_{0,\\mathrm{id}}$ (shortfall)")
        ax.plot([D - D_R/2, D + D_R/2], [H_RIM, H_RIM], color=BLACK, lw=3.0, solid_capstyle="butt")
        l4 = ax.scatter([D], [H_RIM], color=BLACK, s=36, zorder=6, label="Rim center $(D, H)$")
        ax.scatter([0.0], [H0], color=TEAL, s=28, zorder=6)

        dx_s = D - sf["x_c"]
        ax.annotate(
            f"$v_{{0,\\mathrm{{id}}}} = {idm['v0']:.2f}$ m/s\n$v_{{0,\\mathrm{{drag}}}} = {dr['v0']:.2f}$ m/s\nShortfall $\\Delta x = {dx_s:.2f}$ m",
            xy=(sf["x_c"], H_RIM), xytext=(0.08, 0.08),
            textcoords="axes fraction",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9, connectionstyle="arc3,rad=0.15"),
        )
        ax.axhline(H_RIM, color="#94A3B8", ls=":", lw=0.7)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Horizontal Distance $x$ (m)")
        ax.set_ylabel("Vertical Height $y$ (m)")
        ax.set_xlim(-0.25, D + 0.55)
        ax.set_ylim(1.75, max(dr["y_max"], idm["y_max"]) + 0.55)
        if idx == 0:
            handles = [l1, l2, l3, l4]
            labels = [h.get_label() for h in handles]

    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=True,
               facecolor="white", edgecolor="#CBD5E1")
    fig.savefig(os.path.join(fig_dir, "fig2_trajectories.pdf"), dpi=400)
    fig.savefig(os.path.join(fig_dir, "fig2_trajectories.png"), dpi=400)
    plt.close(fig)

    # --- FIGURE 3: Launch Angle Optimization & Rim Entry Angle ---
    al_arr = np.array([r["alpha"] for r in res_2pt["sweep"]])
    v0_id_2 = np.array([r["ideal"]["v0"] for r in res_2pt["sweep"]])
    v0_dr_2 = np.array([r["drag"]["v0"] for r in res_2pt["sweep"]])
    th_id_2 = np.array([r["ideal"]["theta_D"] for r in res_2pt["sweep"]])
    th_dr_2 = np.array([r["drag"]["theta_D"] for r in res_2pt["sweep"]])

    al_arr3 = np.array([r["alpha"] for r in res_3pt["sweep"]])
    v0_id_3 = np.array([r["ideal"]["v0"] for r in res_3pt["sweep"]])
    v0_dr_3 = np.array([r["drag"]["v0"] for r in res_3pt["sweep"]])
    th_id_3 = np.array([r["ideal"]["theta_D"] for r in res_3pt["sweep"]])
    th_dr_3 = np.array([r["drag"]["theta_D"] for r in res_3pt["sweep"]])

    mask2 = (al_arr >= 42.0) & (al_arr <= 68.0)
    mask3 = (al_arr3 >= 42.0) & (al_arr3 <= 68.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.65, 2.95), layout="constrained")

    l2_dr, = ax1.plot(al_arr[mask2], v0_dr_2[mask2], color=BLUE, ls="-", lw=1.9, label="2-pt – With Drag")
    l2_id, = ax1.plot(al_arr[mask2], v0_id_2[mask2], color=BLUE, ls="--", lw=1.4, alpha=0.85, label="2-pt – Ideal")
    l3_dr, = ax1.plot(al_arr3[mask3], v0_dr_3[mask3], color=RED, ls="-", lw=1.9, label="3-pt – With Drag")
    l3_id, = ax1.plot(al_arr3[mask3], v0_id_3[mask3], color=RED, ls="--", lw=1.4, alpha=0.85, label="3-pt – Ideal")

    b2 = res_2pt["best_drag"]
    b3 = res_3pt["best_drag"]
    ax1.scatter([b2["alpha"]], [b2["drag"]["v0"]], color=BLUE, marker="*", s=75, zorder=6)
    ax1.scatter([b3["alpha"]], [b3["drag"]["v0"]], color=RED, marker="*", s=75, zorder=6)
    ax1.annotate(f"Min: {b2['alpha']:.2f}°, {b2['drag']['v0']:.2f} m/s",
                 xy=(b2["alpha"], b2["drag"]["v0"]), xytext=(42.8, 6.68),
                 fontsize=7.3, color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax1.annotate(f"Min: {b3['alpha']:.1f}°, {b3['drag']['v0']:.2f} m/s",
                 xy=(b3["alpha"], b3["drag"]["v0"]), xytext=(42.8, 10.65),
                 fontsize=7.3, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax1.axvspan(51.0, 56.0, color=TEAL, alpha=0.10)
    ax1.set_title("(a) Required Launch Speed $v_0(\\alpha)$", pad=6)
    ax1.set_xlabel("Launch Angle $\\alpha$ (deg)")
    ax1.set_ylabel("Initial Speed $v_0$ (m/s)")
    ax1.set_xlim(42, 68)
    ax1.set_ylim(6.3, 11.4)

    ax2.plot(al_arr[mask2], th_dr_2[mask2], color=BLUE, ls="-", lw=1.9)
    ax2.plot(al_arr[mask2], th_id_2[mask2], color=BLUE, ls="--", lw=1.4, alpha=0.85)
    ax2.plot(al_arr3[mask3], th_dr_3[mask3], color=RED, ls="-", lw=1.9)
    ax2.plot(al_arr3[mask3], th_id_3[mask3], color=RED, ls="--", lw=1.4, alpha=0.85)
    ax2.axhline(THETA_MIN_SWISH, color="#B91C1C", ls=":", lw=1.4)
    ax2.text(67.5, THETA_MIN_SWISH - 3.2,
             f"Min swish angle $\\theta_{{\\min}} = {THETA_MIN_SWISH:.1f}^\\circ$",
             ha="right", fontsize=7.3, color="#B91C1C",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#FCA5A5", lw=0.6))
    zone = ax2.axvspan(51.0, 56.0, color=TEAL, alpha=0.12, label="Practical Optimal Zone ($51^\\circ$–$56^\\circ$)")
    ax2.text(53.5, 60.5, "Practical optimal\nlaunch zone", ha="center", fontsize=7.3, color="#047857",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=TEAL, alpha=0.85, lw=0.7))
    ax2.set_title("(b) Rim Entry Angle $\\theta_D(\\alpha)$ Below Horizontal", pad=6)
    ax2.set_xlabel("Launch Angle $\\alpha$ (deg)")
    ax2.set_ylabel("Entry Angle $\\theta_D$ (deg)")
    ax2.set_xlim(42, 68)
    ax2.set_ylim(20, 68)

    fig.legend([l2_dr, l2_id, l3_dr, l3_id, zone],
               [l2_dr.get_label(), l2_id.get_label(), l3_dr.get_label(), l3_id.get_label(), zone.get_label()],
               loc="outside upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.savefig(os.path.join(fig_dir, "fig3_angle_optimization.pdf"), dpi=400)
    fig.savefig(os.path.join(fig_dir, "fig3_angle_optimization.png"), dpi=400)
    plt.close(fig)

    # --- FIGURE 4: Time Evolution of Mechanical Energy ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.65, 2.80), layout="constrained")
    ep_data = [
        (ax1, f"(a) 2-Point Shot ($\\alpha = {al2:.2f}^\\circ, D_2 = {D_2PT:.2f}$ m)", dr2_full),
        (ax2, f"(b) 3-Point Shot ($\\alpha = {al3:.1f}^\\circ, D_3 = {D_3PT:.2f}$ m)", dr3_full),
    ]
    h_e = []
    for idx, (ax, title, dr) in enumerate(ep_data):
        t = dr["t"]
        E1_line = np.full_like(t, dr["E1"])
        le, = ax.plot(t, dr["E"], color=BLACK, ls="-", lw=2.0, label="Total Mechanical Energy $E(t)$")
        lt, = ax.plot(t, dr["T"], color=BLUE, ls="--", lw=1.6, label="Kinetic Energy $T(t)$")
        lv, = ax.plot(t, dr["V"], color=TEAL, ls="-.", lw=1.6, label="Gravitational Potential $V(t)$")
        lr, = ax.plot(t, E1_line, color=GRAY, ls=":", lw=1.1, label="Initial Energy $E_1$")
        ls = ax.fill_between(t, dr["E"], E1_line, color=RED, alpha=0.18, label="Dissipated $\\Delta E_{\\mathrm{lost}}$")

        ax.annotate(
            f"$\\Delta E_{{\\mathrm{{lost}}}} = {dr['dE_lost']:.2f}$ J\n({dr['eta_E']:.2f}% $E_1$, {dr['eta_T']:.1f}% $T_1$)",
            xy=(t[-1]*0.82, 0.5*(dr["E"][-1] + dr["E1"])),
            xytext=(0.35, 0.85), textcoords="axes fraction",
            fontsize=7.3, color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=RED, lw=0.7),
            arrowprops=dict(arrowstyle="->", color=RED, lw=0.8),
        )
        ax.set_title(title, pad=6)
        ax.set_xlabel("Flight Time $t$ (s)")
        ax.set_ylabel("Energy (J)")
        ax.set_xlim(0.0, t[-1] * 1.03)
        ax.set_ylim(0.0, dr["E1"] * 1.32)
        if idx == 0:
            h_e = [le, lt, lv, lr, ls]

    fig.legend(h_e, [h.get_label() for h in h_e],
               loc="outside upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.savefig(os.path.join(fig_dir, "fig4_energy_evolution.pdf"), dpi=400)
    fig.savefig(os.path.join(fig_dir, "fig4_energy_evolution.png"), dpi=400)
    plt.close(fig)

    # --- FIGURE 5: Velocity Components & Dissipation vs Launch Angle ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.65, 2.85), layout="constrained")

    t3_id = np.linspace(0.0, id3["tf"], 250)
    _, _, _, ivx3_t, ivy3_t, iv3_t = ideal_trajectory(al3, id3["v0"], id3["tf"], n_pts=250)
    t3_dr = dr3_full["t"]
    ax1.plot(t3_dr, dr3_full["v"], color=BLACK, ls="-", lw=1.8, label="$v$ (drag)")
    ax1.plot(t3_id, iv3_t, color=BLACK, ls="--", lw=1.2, alpha=0.55, label="$v$ (ideal)")
    ax1.plot(t3_dr, dr3_full["vx"], color=BLUE, ls="-", lw=1.7, label="$v_x$ (drag)")
    ax1.plot(t3_id, ivx3_t, color=BLUE, ls="--", lw=1.2, alpha=0.55, label="$v_x$ (ideal)")
    ax1.plot(t3_dr, dr3_full["vy"], color=RED, ls="-", lw=1.7, label="$v_y$ (drag)")
    ax1.plot(t3_id, ivy3_t, color=RED, ls="--", lw=1.2, alpha=0.55, label="$v_y$ (ideal)")
    ax1.axhline(0.0, color="#94A3B8", lw=0.8)
    dvx = dr3_full["vx"][0] - dr3_full["vx"][-1]
    ax1.annotate(f"$v_x$ drop: $-{dvx:.2f}$ m/s",
                 xy=(t3_dr[-1]*0.76, dr3_full["vx"][int(0.76*len(t3_dr))]),
                 xytext=(0.30, 0.34), textcoords="axes fraction",
                 fontsize=7.3, color=BLUE,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#BFDBFE", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax1.set_title(f"(a) 3-Point Velocity Components ($\\alpha={al3:.1f}^\\circ$)", pad=6)
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_xlim(0.0, max(t3_dr[-1], t3_id[-1]) * 1.03)
    ax1.set_ylim(-7.5, 10.8)
    ax1.legend(loc="lower left", ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    dE_2 = np.array([r["drag"]["dE_lost"] for r in res_2pt["sweep"]])
    dE_3 = np.array([r["drag"]["dE_lost"] for r in res_3pt["sweep"]])
    ax2.plot(al_arr[mask2], dE_2[mask2], color=BLUE, ls="-", lw=1.9, label="2-Point ($D_2 = 4.20$ m)")
    ax2.plot(al_arr3[mask3], dE_3[mask3], color=RED, ls="-", lw=1.9, label="3-Point ($D_3 = 6.75$ m)")
    m2 = res_2pt["best_min_loss"]
    m3 = res_3pt["best_min_loss"]
    ax2.scatter([m2["alpha"]], [m2["drag"]["dE_lost"]], color=BLUE, s=36, zorder=6)
    ax2.scatter([m3["alpha"]], [m3["drag"]["dE_lost"]], color=RED, s=36, zorder=6)
    ax2.annotate(f"Min 2-pt: {m2['drag']['dE_lost']:.2f} J ({m2['alpha']:.1f}°)",
                 xy=(m2["alpha"], m2["drag"]["dE_lost"]), xytext=(47.5, 1.25),
                 fontsize=7.3, color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax2.annotate(f"Min 3-pt: {m3['drag']['dE_lost']:.2f} J ({m3['alpha']:.2f}°)",
                 xy=(m3["alpha"], m3["drag"]["dE_lost"]), xytext=(52.2, 6.10),
                 fontsize=7.3, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ratio = m3["drag"]["dE_lost"] / m2["drag"]["dE_lost"]
    ax2.text(0.50, 0.42, f"3-pt / 2-pt loss ratio $\\approx {ratio:.2f}\\times$\n(cubic drag power $P \\propto v^3$)",
             transform=ax2.transAxes, ha="center", va="center", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    ax2.set_title("(b) Energy Loss $\\Delta E_{\\mathrm{lost}}(\\alpha)$ vs. Launch Angle", pad=6)
    ax2.set_xlabel("Launch Angle $\\alpha$ (deg)")
    ax2.set_ylabel("Energy Loss $\\Delta E_{\\mathrm{lost}}$ (J)")
    ax2.set_xlim(42, 68)
    ax2.set_ylim(0.8, 8.2)
    ax2.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.savefig(os.path.join(fig_dir, "fig5_velocity_and_loss.pdf"), dpi=400)
    fig.savefig(os.path.join(fig_dir, "fig5_velocity_and_loss.png"), dpi=400)
    plt.close(fig)
    print("Generated all 4 English figures (PDF + 400 DPI PNG).")


if __name__ == "__main__":
    main()
