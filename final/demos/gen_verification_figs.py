"""Run live first-principles verification benchmarks (mirroring dismech-newton/tests)
and generate slide-ready PNG plots comparing simulation directly against analytical theory.

Outputs under final/figs/:
  - verify_1_coupling_momentum.png
  - verify_2_coupling_wrench.png
  - verify_3_hydroelastic_pad.png
  - verify_4_der_and_friction.png
  - verify_all_grid.png
And summary metrics under final/data/verification_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGS_DIR = ROOT / "figs"

sys.path.insert(0, str(ROOT.parent / "dismech-newton" / "examples"))
from dismech_newton import SolverDiSMech, flatten_state  # noqa: E402
from utils.common import pads  # noqa: E402

# Palette matching presentation & IEEE report figures
NAVY = "#1B365D"
HYDRO = "#0077B6"
HYDRO_LIGHT = "#E6F4FA"
TEAL = "#009E73"
RIGID = "#D55E00"
SLATE = "#475569"
INK = "#0F172A"
BORDER = "#CBD5E1"


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "axes.edgecolor": NAVY,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def _simulate_soft(
    model: newton.Model,
    solver: SolverDiSMech,
    steps: int,
    dt: float,
    state=None,
    on_step=None,
):
    s0, s1 = (model.state() if state is None else state), model.state()
    flatten_state(s0)
    flatten_state(s1)
    for k in range(steps):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        if on_step is not None:
            on_step(k, s0)
    return s0


def _build_proxy_scene(builder: newton.ModelBuilder, body: int, rod: newton.Rod, mu: float, rigid_contacts: bool = True):
    SolverDiSMech.add_rod(
        builder,
        rod=rod,
        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=mu),
        stretch_stiffness=1.0e4,
        bend_stiffness=2.0e-3,
        bend_damping=1.0e-4,
    )
    model = builder.finalize()
    child = model.joint_child.numpy()
    box_joints = [j for j in range(model.joint_count) if child[j] == body]
    solver = SolverCoupledProxy(
        model,
        entries=[
            SolverCoupled.Entry(
                name="rigid",
                solver=lambda v: SolverMuJoCo(v, use_mujoco_contacts=rigid_contacts),
                bodies=[body],
                joints=box_joints,
            ),
            SolverCoupled.Entry(
                name="soft",
                solver=SolverDiSMech,
                particles=list(range(model.particle_count)),
                bodies=list(range(body + 1, model.body_count)),
                joints=[j for j in range(model.joint_count) if j not in box_joints],
            ),
        ],
        coupling=SolverCoupledProxy.Config(proxies=[SolverCoupledProxy.Proxy(source="rigid", destination="soft", bodies=[body])]),
    )
    s0, s1 = model.state(), model.state()
    flatten_state(s0)
    flatten_state(s1)
    pipeline = newton.CollisionPipeline(model)
    return model, solver, pipeline, s0, s1


# ---------------------------------------------------------------------------
# Verification 1: Two-Way Proxy Momentum Transfer & Conservation
# ---------------------------------------------------------------------------
def run_v1_coupling_momentum() -> dict:
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.15)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.10, 0.015, 0.0), turn))
    half = np.array([0.04, 0.06, 0.04])
    builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=newton.ModelBuilder.ShapeConfig(density=300.0, mu=0.3))
    n, r = 41, 0.005
    rod = newton.Rod(np.column_stack([np.zeros(n), np.linspace(-0.2, 0.2, n), np.zeros(n)]), radius=r)
    model, solver, pipeline, s0, s1 = _build_proxy_scene(builder, body, rod, 0.3, rigid_contacts=False)
    contacts = pipeline.contacts()

    qd = s0.particle_qd.numpy()
    qd[:, 0] = 1.0
    s0.particle_qd.assign(qd)

    m = model.particle_mass.numpy().astype(np.float64)[:, None]
    mb = float(model.body_mass.numpy()[body])
    dt, steps = 1.0e-3, 300

    p_rod0 = (m * s0.particle_qd.numpy().astype(np.float64)).sum(0)
    p_box0 = mb * s0.body_qd.numpy()[body, :3].astype(np.float64)
    p0 = p_rod0 + p_box0
    p0_norm = float(np.linalg.norm(p0))

    ts, pr_x, pb_x, pt_x, rel_drifts = [0.0], [float(p_rod0[0])], [float(p_box0[0])], [float(p0[0])], [0.0]
    for k in range(steps):
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, None, contacts, dt)
        s0, s1 = s1, s0
        pr = (m * s0.particle_qd.numpy().astype(np.float64)).sum(0)
        pb = mb * s0.body_qd.numpy()[body, :3].astype(np.float64)
        pt = pr + pb
        ts.append((k + 1) * dt)
        pr_x.append(float(pr[0]))
        pb_x.append(float(pb[0]))
        pt_x.append(float(pt[0]))
        rel_drifts.append(float(np.linalg.norm(pt - p0) / p0_norm))

    max_drift = max(rel_drifts)
    box_frac = max(pb_x) / p0_norm
    assert max_drift < 1.0e-4, f"V1 drift too large: {max_drift}"
    assert box_frac > 0.80, f"V1 box transfer too small: {box_frac}"
    print(f"[V1] Momentum transfer OK: max rel drift = {max_drift:.2e}, peak box momentum = {box_frac*100:.1f}%")
    return {
        "t": np.asarray(ts),
        "p_rod_x": np.asarray(pr_x),
        "p_box_x": np.asarray(pb_x),
        "p_tot_x": np.asarray(pt_x),
        "p0_x": float(p0[0]),
        "max_rel_drift": max_drift,
        "peak_box_fraction": box_frac,
    }


# ---------------------------------------------------------------------------
# Verification 2: Two-Way Off-Center Static Wrench Equilibrium
# ---------------------------------------------------------------------------
def run_v2_coupling_wrench() -> dict:
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    hx, a, r, n = 0.05, 0.02, 0.004, 21
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, hx), wp.quat_identity()))
    builder.add_shape_box(body, hx=hx, hy=hx, hz=hx, cfg=newton.ModelBuilder.ShapeConfig(density=50.0, mu=0.5))
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    rod = newton.Rod(np.column_stack([np.full(n, a), np.linspace(-0.04, 0.04, n), np.full(n, 2 * hx + r + 0.002)]), radius=r)
    model, solver, pipeline, s0, s1 = _build_proxy_scene(builder, body, rod, 0.5, rigid_contacts=True)
    contacts = pipeline.contacts()
    feedback = solver._proxy_mappings[0].coupling_forces
    weight = float(model.particle_mass.numpy().sum() * 9.81)
    tau_exact = a * weight
    dt, steps = 2.0e-3, 600

    ts, fz_load, tau_y = [], [], []
    for k in range(steps):
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, None, contacts, dt)
        s0, s1 = s1, s0
        fb = feedback.numpy()[body]
        ts.append((k + 1) * dt)
        fz_load.append(float(-fb[2]))
        tau_y.append(float(fb[4]))

    fz_ss = float(np.mean(fz_load[500:]))
    tau_ss = float(np.mean(tau_y[500:]))
    f_err_pct = 100.0 * abs(fz_ss - weight) / weight
    t_err_pct = 100.0 * abs(tau_ss - tau_exact) / tau_exact
    assert f_err_pct < 0.1, f"V2 force err too large: {f_err_pct}%"
    assert t_err_pct < 0.2, f"V2 torque err too large: {t_err_pct}%"
    print(f"[V2] Off-center wrench OK: force err = {f_err_pct:.4f}%, torque err = {t_err_pct:.4f}%")
    return {
        "t": np.asarray(ts),
        "fz_load": np.asarray(fz_load),
        "tau_y": np.asarray(tau_y),
        "weight_N": weight,
        "tau_exact_Nm": tau_exact,
        "force_err_pct": f_err_pct,
        "torque_err_pct": t_err_pct,
    }


# ---------------------------------------------------------------------------
# Verification 3: Hydroelastic Winkler Indentation & Hunt-Crossley Rebound
# ---------------------------------------------------------------------------
def run_v3_hydroelastic_pad() -> dict:
    # 3a: Winkler cylindrical foundation power law delta vs line load w
    pad_kh, pad_r, pad_top = 3.0e7, 0.005, 0.05
    g_vals = [10.0, 30.0, 98.1, 300.0, 981.0]
    w_list, d_sim_list, d_ex_list = [], [], []
    for g in g_vals:
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -g))
        b.add_shape_box(-1, xform=wp.transform((0.0, 0.0, pad_top / 2), wp.quat_identity()), hx=0.3, hy=0.3, hz=pad_top / 2, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
        pts = np.column_stack([np.linspace(-0.2, 0.2, 21), np.zeros(21), np.full(21, pad_top + pad_r + 1.0e-4)])
        SolverDiSMech.add_rod(b, rod=newton.Rod(pts, radius=pad_r), stretch_stiffness=1.0e5, bend_stiffness=1.0, twist_stiffness=1.0, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5))
        m = b.finalize()
        pads(m, [-1], pad_kh)
        x = _simulate_soft(m, SolverDiSMech(m, iterations=30), 480, 1.0 / 240.0).particle_q.numpy()
        w = float(m.particle_mass.numpy().sum() * g / 0.4)
        d_sim = float(np.mean(pad_top + pad_r - x[:, 2]))
        d_ex = float((3.0 * w / (4.0 * pad_kh * np.sqrt(2.0 * pad_r))) ** (2.0 / 3.0))
        rel = abs(d_sim / d_ex - 1.0)
        assert rel < 1.5e-3, f"V3a Winkler err at g={g}: {rel}"
        w_list.append(w)
        d_sim_list.append(d_sim)
        d_ex_list.append(d_ex)
    max_winkler_err_pct = 100.0 * max(abs(a / b - 1.0) for a, b in zip(d_sim_list, d_ex_list))

    # 3b: Hunt-Crossley nonlinear rebound velocity vo/vi vs damping d
    vi, dt_hc = 0.5, 5.0e-5
    d_vals = [0.0, 0.5, 1.0, 2.0, 4.0]
    vo_sim, vo_ex = [], []
    for d in d_vals:
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        b.add_shape_box(-1, xform=wp.transform((0.0, 0.0, pad_top / 2), wp.quat_identity()), hx=0.3, hy=0.3, hz=pad_top / 2, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
        pts = np.column_stack([np.linspace(-0.2, 0.2, 21), np.zeros(21), np.full(21, pad_top + pad_r + 1.0e-4)])
        SolverDiSMech.add_rod(b, rod=newton.Rod(pts, radius=pad_r), stretch_stiffness=1.0e5, bend_stiffness=1.0, twist_stiffness=1.0, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5))
        m = b.finalize()
        pads(m, [-1], 3.0e6, dissipation=d)
        solver = SolverDiSMech(m, iterations=30)
        s0, s1 = m.state(), m.state()
        s0.particle_qd.assign(np.tile([0.0, 0.0, -vi], (21, 1)).astype(np.float32))
        flatten_state(s0)
        flatten_state(s1)
        vo = 0.0
        for _ in range(1200):
            solver.step(s0, s1, None, None, dt_hc)
            s0, s1 = s1, s0
            vo = max(vo, float(s0.particle_qd.numpy()[:, 2].mean()))
        lhs = d * vi - np.log1p(d * vi)
        ex = vi if d == 0.0 else float(brentq(lambda v: d * v + np.log1p(-d * v) + lhs, 1.0e-9, (1.0 - 1.0e-12) / d))
        assert 0.95 < vo / ex < 0.99, f"V3b HC err at d={d}: {vo / ex}"
        vo_sim.append(vo / vi)
        vo_ex.append(ex / vi)

    d_curve = np.linspace(0.0, 4.2, 120)
    cor_curve = [1.0 if dc == 0.0 else float(brentq(lambda v: dc * v + np.log1p(-dc * v) + (dc * vi - np.log1p(dc * vi)), 1.0e-9, (1.0 - 1.0e-12) / dc)) / vi for dc in d_curve]
    max_cor_err_pct = 100.0 * max(abs(a - b) / b for a, b in zip(vo_sim, vo_ex))
    print(f"[V3] Hydroelastic pad OK: Winkler max err = {max_winkler_err_pct:.3f}%, HC max err = {max_cor_err_pct:.2f}%")
    return {
        "pad_kh": pad_kh,
        "pad_r": pad_r,
        "w": np.asarray(w_list),
        "delta_sim_mm": np.asarray(d_sim_list) * 1e3,
        "delta_exact_mm": np.asarray(d_ex_list) * 1e3,
        "max_winkler_err_pct": max_winkler_err_pct,
        "d_vals": np.asarray(d_vals),
        "cor_sim": np.asarray(vo_sim),
        "cor_exact": np.asarray(vo_ex),
        "d_curve": d_curve,
        "cor_curve": np.asarray(cor_curve),
        "max_cor_err_pct": max_cor_err_pct,
    }


# ---------------------------------------------------------------------------
# Verification 4: DER Cantilever Convergence & Coulomb Inclined Plane
# ---------------------------------------------------------------------------
def run_v4_der_and_coulomb() -> dict:
    # 4a: DER cantilever convergence against Euler-Bernoulli w L_free^4 / (8 EI)
    length, r, rho, E = 0.5, 0.005, 1000.0, 1.0e8
    area, EI = np.pi * r**2, E * np.pi * r**4 / 4.0
    n_vals = [10, 15, 20, 40]
    ratios = []
    for n in n_vals:
        h = length / n
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        rod = newton.Rod.create_straight((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), length, segment_count=n, radius=r)
        bodies, _ = SolverDiSMech.add_rod(
            b, rod=rod, cfg=newton.ModelBuilder.ShapeConfig(density=rho), stretch_stiffness=E * area, bend_stiffness=EI / h, twist_stiffness=EI / h
        )
        SolverDiSMech.fix_segment(b, bodies[0])
        m = b.finalize()
        x = _simulate_soft(m, SolverDiSMech(m, self_contact=False), 200, 0.02).particle_q.numpy()
        tip = float(1.0 - x[-1, 2])
        exact_tip = float(rho * area * 9.81 * (length - h) ** 4 / (8.0 * EI))
        ratios.append(tip / exact_tip)
    assert 1.0 < ratios[-1] < ratios[0] < 1.30, ratios

    # 4b: Coulomb inclined plane stick (18 deg) vs slide (35 deg) at mu = 0.5 (crit = 26.6 deg)
    mu, g, dt, steps = 0.5, 9.81, 2.0e-3, 200
    t_inc = np.arange(steps + 1) * dt
    dx_by_deg = {}
    for deg, sticks in ((18.0, True), (35.0, False)):
        a = np.deg2rad(deg)
        b = newton.ModelBuilder(gravity=(g * np.sin(a), 0.0, -g * np.cos(a)))
        b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
        pts = np.column_stack([np.linspace(-0.08, 0.08, 9), np.zeros(9), np.full(9, 0.005)])
        SolverDiSMech.add_rod(
            b,
            rod=newton.Rod(pts, radius=0.005),
            stretch_stiffness=5.0e3,
            bend_stiffness=0.05,
            twist_stiffness=0.05,
            cfg=newton.ModelBuilder.ShapeConfig(density=600.0, mu=mu),
        )
        m = b.finalize()
        m.set_gravity((0.0, 0.0, -g * np.cos(a)))
        sim = SolverDiSMech(m, iterations=25)
        s0 = _simulate_soft(m, sim, 20, dt)
        s0.particle_qd.zero_()
        x0 = float(s0.particle_q.numpy()[:, 0].mean())
        m.set_gravity((g * np.sin(a), 0.0, -g * np.cos(a)))
        dxs = [0.0]
        _simulate_soft(m, sim, steps, dt, state=s0, on_step=lambda _, s, arr=dxs, ref=x0: arr.append(float(s.particle_q.numpy()[:, 0].mean()) - ref))
        dx_arr = np.asarray(dxs)
        if sticks:
            creep = sim.contact.slip_speed * (1.0 - np.sqrt(1.0 - np.tan(a) / mu)) * steps * dt
            assert abs(dx_arr[-1] / creep - 1.0) < 0.05, (dx_arr[-1], creep)
        else:
            exact_end = 0.5 * g * (np.sin(a) - mu * np.cos(a)) * (steps * dt) ** 2
            assert abs(dx_arr[-1] / exact_end - 1.0) < 0.04, (dx_arr[-1], exact_end)
        dx_by_deg[deg] = dx_arr

    a35 = np.deg2rad(35.0)
    dx_exact_35 = 0.5 * g * (np.sin(a35) - mu * np.cos(a35)) * t_inc**2
    slide_err_pct = 100.0 * abs(dx_by_deg[35.0][-1] / dx_exact_35[-1] - 1.0)
    print(f"[V4] DER & Coulomb OK: cantilever ratios = {[round(r, 4) for r in ratios]}, 35-deg slide err = {slide_err_pct:.2f}%")
    return {
        "n_vals": np.asarray(n_vals),
        "cantilever_ratios": np.asarray(ratios),
        "t_inc": t_inc,
        "dx_18_mm": dx_by_deg[18.0] * 1e3,
        "dx_35_mm": dx_by_deg[35.0] * 1e3,
        "dx_35_exact_mm": dx_exact_35 * 1e3,
        "slide_err_pct": slide_err_pct,
    }


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------
def _plot_v1(ax, v1: dict) -> None:
    t_ms = v1["t"] * 1e3
    scale = 1e3  # g*m/s (mN*s) for clean integer numbers
    ax.plot(t_ms, v1["p_tot_x"] * scale, color=NAVY, lw=2.3, label=f"Total Momentum (drift < {v1['max_rel_drift']*100:.4f}%)")
    ax.plot(t_ms, v1["p_rod_x"] * scale, color=RIGID, lw=1.9, label="DER Rod Momentum")
    ax.plot(t_ms, v1["p_box_x"] * scale, color=HYDRO, lw=2.0, label="MuJoCo Box Momentum")
    ax.axhline(v1["p0_x"] * scale, color=TEAL, ls="--", lw=1.4, label=f"Exact Invariant $p_0$ ({v1['p0_x']*scale:.1f} mN·s)")
    ax.set_title("Two-Way Coupling: Momentum Conservation", loc="left", color=NAVY)
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Linear Momentum $p_x$ [mN·s]")
    ax.set_xlim(0.0, t_ms[-1])
    ax.set_ylim(-2.0, v1["p0_x"] * scale * 1.58)
    ax.grid(alpha=0.28, lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)


def _plot_v2_norm(ax, v2: dict) -> None:
    ax.plot(v2["t"], v2["fz_load"] / v2["weight_N"], color=HYDRO, lw=2.1, label=r"Normal Load $-F_z / mg$" f" (err {v2['force_err_pct']:.4f}%)")
    ax.plot(v2["t"], v2["tau_y"] / v2["tau_exact_Nm"], color=TEAL, lw=2.0, ls="-.", label=r"Torque $\tau_y / (a\,mg)$" f" (err {v2['torque_err_pct']:.3f}%)")
    ax.axhline(1.0, color=NAVY, ls="--", lw=1.4, label="Exact Static Theory (1.000)")
    ax.set_title("Two-Way Coupling: Off-Center Static Wrench", loc="left", color=NAVY)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Normalized Wrench")
    ax.set_xlim(0.0, v2["t"][-1])
    ax.set_ylim(0.0, 1.65)
    ax.grid(alpha=0.28, lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)


def _plot_v3a_winkler(ax, v3: dict) -> None:
    w_dense = np.geomspace(v3["w"].min() * 0.75, v3["w"].max() * 1.35, 120)
    d_dense_mm = ((3.0 * w_dense / (4.0 * v3["pad_kh"] * np.sqrt(2.0 * v3["pad_r"]))) ** (2.0 / 3.0)) * 1e3
    ax.loglog(w_dense, d_dense_mm, color=NAVY, lw=2.0, label=r"Analytical Winkler $\delta \propto w^{2/3}$")
    ax.loglog(v3["w"], v3["delta_sim_mm"], "o", color=HYDRO, ms=7.0, mec="#FFFFFF", mew=1.0, label=f"Hydroelastic Sim (max err {v3['max_winkler_err_pct']:.3f}%)")
    ax.set_title(r"Hydroelastic: Winkler Law ($E_{\mathrm{pad}}=c\delta^{5/2}$)", loc="left", color=NAVY)
    ax.set_xlabel("Line Load $w$ [N/m]")
    ax.set_ylabel(r"Penetration Depth $\delta$ [mm]")
    ax.grid(True, which="both", alpha=0.25, lw=0.55)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)


def _plot_v3b_rebound(ax, v3: dict) -> None:
    ax.plot(v3["d_curve"], v3["cor_curve"], color=NAVY, lw=2.0, label="Analytical Hunt–Crossley")
    ax.plot(v3["d_vals"], v3["cor_sim"], "s", color=TEAL, ms=7.0, mec="#FFFFFF", mew=1.0, label=f"Hydroelastic Sim (err {v3['max_cor_err_pct']:.1f}%)")
    ax.set_title("Hydroelastic Pad: Hunt–Crossley Rebound", loc="left", color=NAVY)
    ax.set_xlabel("Hunt–Crossley Damping $d$ [s/m]")
    ax.set_ylabel("Restitution Ratio $v_{\\mathrm{out}} / v_{\\mathrm{in}}$")
    ax.set_xlim(-0.15, 4.25)
    ax.set_ylim(0.25, 1.08)
    ax.grid(alpha=0.28, lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)


def _plot_v4a_cantilever(ax, v4: dict) -> None:
    ax.plot(v4["n_vals"], v4["cantilever_ratios"], "o-", color=HYDRO, lw=2.1, ms=7.0, label="DER Cantilever Tip Ratio")
    ax.axhline(1.0, color=NAVY, ls="--", lw=1.5, label=r"Euler–Bernoulli Exact $wL^4 / (8EI)$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(v4["n_vals"])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("DER Elasticity: Cantilever Mesh Convergence", loc="left", color=NAVY)
    ax.set_xlabel("Rod Segments $N$")
    ax.set_ylabel("Tip Deflection / Beam Theory")
    ax.set_ylim(0.96, 1.24)
    ax.grid(alpha=0.28, lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)


def _plot_v4b_coulomb(ax, v4: dict) -> None:
    ax.plot(v4["t_inc"], v4["dx_35_exact_mm"], color=NAVY, lw=2.2, ls="--", label="Exact Slide $35^\\circ$ ($> \\arctan\\mu$)")
    ax.plot(v4["t_inc"], v4["dx_35_mm"], color=RIGID, lw=2.0, label=f"DER Slide $35^\\circ$ (err {v4['slide_err_pct']:.1f}%)")
    ax.plot(v4["t_inc"], v4["dx_18_mm"], color=TEAL, lw=2.1, label="DER Stick $18^\\circ$ ($< \\arctan\\mu$)")
    ax.set_title("Coulomb Friction: Critical Angle Stick vs. Slide ($\\mu=0.5$)", loc="left", color=NAVY)
    ax.set_xlabel("Release Time [s]")
    ax.set_ylabel("Down-Slope Displacement [mm]")
    ax.set_xlim(0.0, v4["t_inc"][-1])
    ax.set_ylim(-5.0, v4["dx_35_exact_mm"][-1] * 1.22)
    ax.grid(alpha=0.28, lw=0.6)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)


def generate_all() -> None:
    _set_pub_style()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    v1 = run_v1_coupling_momentum()
    v2 = run_v2_coupling_wrench()
    v3 = run_v3_hydroelastic_pad()
    v4 = run_v4_der_and_coulomb()

    # 1. Verify 1 individual figure
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    _plot_v1(ax, v1)
    fig.savefig(FIGS_DIR / "verify_1_coupling_momentum.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # 2. Verify 2 individual stacked force & torque figure
    fig, (ax_f, ax_t) = plt.subplots(2, 1, figsize=(6.0, 4.4), sharex=True, gridspec_kw={"hspace": 0.28})
    ax_f.plot(v2["t"], v2["fz_load"] * 1e3, color=HYDRO, lw=2.1, label=f"Harvested $-F_z(t)$ (err {v2['force_err_pct']:.4f}%)")
    ax_f.axhline(v2["weight_N"] * 1e3, color=NAVY, ls="--", lw=1.4, label=f"Exact Rod Weight $mg$ ({v2['weight_N']*1e3:.1f} mN)")
    ax_f.set_title("Two-Way Coupling: Off-Center Static Load Feedback", loc="left", color=NAVY)
    ax_f.set_ylabel("Normal Force [mN]")
    ax_f.set_ylim(0.0, v2["weight_N"] * 1e3 * 1.55)
    ax_f.grid(alpha=0.28, lw=0.6)
    ax_f.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)

    ax_t.plot(v2["t"], v2["tau_y"] * 1e3, color=TEAL, lw=2.1, label=f"Harvested Torque $\\tau_y(t)$ (err {v2['torque_err_pct']:.3f}%)")
    ax_t.axhline(v2["tau_exact_Nm"] * 1e3, color=NAVY, ls="--", lw=1.4, label=f"Exact Off-Center Moment $a\\,mg$ ({v2['tau_exact_Nm']*1e3:.2f} mN·m)")
    ax_t.set_xlabel("Time [s]")
    ax_t.set_ylabel("Torque [mN·m]")
    ax_t.set_xlim(0.0, v2["t"][-1])
    ax_t.set_ylim(0.0, v2["tau_exact_Nm"] * 1e3 * 1.60)
    ax_t.grid(alpha=0.28, lw=0.6)
    ax_t.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)
    fig.savefig(FIGS_DIR / "verify_2_coupling_wrench.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # 3. Verify 3 individual hydroelastic figure (1x2)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"wspace": 0.28})
    _plot_v3a_winkler(ax_l, v3)
    _plot_v3b_rebound(ax_r, v3)
    fig.savefig(FIGS_DIR / "verify_3_hydroelastic_pad.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # 4. Verify 4 individual DER + Coulomb figure (1x2)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"wspace": 0.26})
    _plot_v4a_cantilever(ax_l, v4)
    _plot_v4b_coulomb(ax_r, v4)
    fig.savefig(FIGS_DIR / "verify_4_der_and_friction.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # 5. Slide-ready 2x2 verification overview
    fig = plt.figure(figsize=(12.2, 5.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.24)
    _plot_v1(fig.add_subplot(gs[0, 0]), v1)
    _plot_v3b_rebound(fig.add_subplot(gs[0, 1]), v3)
    _plot_v3a_winkler(fig.add_subplot(gs[1, 0]), v3)
    _plot_v4b_coulomb(fig.add_subplot(gs[1, 1]), v4)
    fig.savefig(FIGS_DIR / "verify_all_grid.png", dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # 6. Cache verification arrays for fast re-plotting
    np.savez(
        DATA_DIR / "verification_data.npz",
        v1_t=v1["t"],
        v1_p_rod_x=v1["p_rod_x"],
        v1_p_box_x=v1["p_box_x"],
        v1_p_tot_x=v1["p_tot_x"],
        v1_p0_x=np.array(v1["p0_x"]),
        v1_max_rel_drift=np.array(v1["max_rel_drift"]),
        v2_t=v2["t"],
        v2_fz_load=v2["fz_load"],
        v2_tau_y=v2["tau_y"],
        v2_weight_N=np.array(v2["weight_N"]),
        v2_tau_exact_Nm=np.array(v2["tau_exact_Nm"]),
        v2_force_err_pct=np.array(v2["force_err_pct"]),
        v2_torque_err_pct=np.array(v2["torque_err_pct"]),
        v3_pad_kh=np.array(v3["pad_kh"]),
        v3_pad_r=np.array(v3["pad_r"]),
        v3_w=v3["w"],
        v3_delta_sim_mm=v3["delta_sim_mm"],
        v3_delta_exact_mm=v3["delta_exact_mm"],
        v3_max_winkler_err_pct=np.array(v3["max_winkler_err_pct"]),
        v3_d_vals=v3["d_vals"],
        v3_cor_sim=v3["cor_sim"],
        v3_cor_exact=v3["cor_exact"],
        v3_d_curve=v3["d_curve"],
        v3_cor_curve=v3["cor_curve"],
        v3_max_cor_err_pct=np.array(v3["max_cor_err_pct"]),
        v4_n_vals=v4["n_vals"],
        v4_cantilever_ratios=v4["cantilever_ratios"],
        v4_t_inc=v4["t_inc"],
        v4_dx_18_mm=v4["dx_18_mm"],
        v4_dx_35_mm=v4["dx_35_mm"],
        v4_dx_35_exact_mm=v4["dx_35_exact_mm"],
        v4_slide_err_pct=np.array(v4["slide_err_pct"]),
    )

    # 7. Publication-grade 2x2 verification figure (vector PDF + SVG + PNG)
    make_pub_verification_fig(v1, v3, v4)

    summary = {
        "v1_coupling_momentum": {
            "max_rel_drift": v1["max_rel_drift"],
            "peak_box_fraction": v1["peak_box_fraction"],
        },
        "v2_coupling_static_wrench": {
            "weight_N": v2["weight_N"],
            "tau_exact_Nm": v2["tau_exact_Nm"],
            "force_err_pct": v2["force_err_pct"],
            "torque_err_pct": v2["torque_err_pct"],
        },
        "v3_hydroelastic_pad": {
            "max_winkler_err_pct": v3["max_winkler_err_pct"],
            "max_hc_rebound_err_pct": v3["max_cor_err_pct"],
            "g_vals": [10.0, 30.0, 98.1, 300.0, 981.0],
            "delta_sim_mm": v3["delta_sim_mm"].tolist(),
            "delta_exact_mm": v3["delta_exact_mm"].tolist(),
            "d_vals": v3["d_vals"].tolist(),
            "cor_sim": v3["cor_sim"].tolist(),
            "cor_exact": v3["cor_exact"].tolist(),
        },
        "v4_der_and_coulomb": {
            "n_vals": v4["n_vals"].tolist(),
            "cantilever_ratios": v4["cantilever_ratios"].tolist(),
            "slide_35deg_err_pct": v4["slide_err_pct"],
            "stick_18deg_final_mm": float(v4["dx_18_mm"][-1]),
            "slide_35deg_final_mm": float(v4["dx_35_mm"][-1]),
            "slide_35deg_exact_mm": float(v4["dx_35_exact_mm"][-1]),
        },
    }
    (DATA_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved all verification PNGs, fig_verification.{pdf,svg,png}, and verification_summary.json cleanly.")


def make_pub_verification_fig(v1: dict, v3: dict, v4: dict) -> None:
    pub_rc = {
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 8.5,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.edgecolor": "#1E293B",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }

    def _style_leg(leg) -> None:
        leg.get_frame().set_edgecolor("#1E293B")
        leg.get_frame().set_linewidth(0.65)

    with plt.rc_context(pub_rc):
        fig = plt.figure(figsize=(7.16, 4.45))
        gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.30)

        # (a) Momentum Conservation
        ax_a = fig.add_subplot(gs[0, 0])
        t_ms = v1["t"] * 1e3
        sc = 1e3
        ax_a.plot(t_ms, v1["p_tot_x"] * sc, color=NAVY, lw=1.75, label=f"Total (drift $< {v1['max_rel_drift']*100:.4f}\\%$)")
        ax_a.plot(t_ms, v1["p_rod_x"] * sc, color=RIGID, lw=1.45, label="DER Rod")
        ax_a.plot(t_ms, v1["p_box_x"] * sc, color=HYDRO, lw=1.50, label="MuJoCo Box")
        ax_a.axhline(v1["p0_x"] * sc, color=TEAL, ls="--", lw=1.15, label=f"Exact $p_0$ ({v1['p0_x']*sc:.1f} mN$\\cdot$s)")
        ax_a.set_title("(a) Two-Way Coupling: Momentum Conservation", loc="left", color=NAVY)
        ax_a.set_xlabel(r"Time, $t$ [ms]")
        ax_a.set_ylabel(r"Momentum, $p_x$ [mN$\cdot$s]")
        ax_a.set_xlim(0.0, t_ms[-1])
        ax_a.set_ylim(-2.0, v1["p0_x"] * sc * 1.96)
        _style_leg(ax_a.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=6.6))

        # (b) Hunt-Crossley Rebound
        ax_b = fig.add_subplot(gs[0, 1])
        ax_b.plot(v3["d_curve"], v3["cor_curve"], color=NAVY, lw=1.6, label="Analytical Hunt-Crossley")
        ax_b.plot(v3["d_vals"], v3["cor_sim"], "s", color=TEAL, ms=5.2, mec="#1E293B", mew=0.6, label=f"Hydroelastic Sim (err {v3['max_cor_err_pct']:.1f}%)")
        ax_b.set_title("(b) Hydroelastic Pad: Hunt-Crossley Rebound", loc="left", color=NAVY)
        ax_b.set_xlabel(r"Hunt-Crossley Damping, $d$ [s/m]")
        ax_b.set_ylabel(r"Restitution, $v_{\mathrm{out}} / v_{\mathrm{in}}$")
        ax_b.set_xlim(-0.15, 4.25)
        ax_b.set_ylim(0.28, 1.08)
        _style_leg(ax_b.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=6.8))

        # (c) Winkler Power Law
        ax_c = fig.add_subplot(gs[1, 0])
        w_dense = np.geomspace(v3["w"].min() * 0.75, v3["w"].max() * 1.35, 120)
        d_dense_mm = ((3.0 * w_dense / (4.0 * v3["pad_kh"] * np.sqrt(2.0 * v3["pad_r"]))) ** (2.0 / 3.0)) * 1e3
        ax_c.loglog(w_dense, d_dense_mm, color=NAVY, lw=1.6, label=r"Analytical Winkler $\delta \propto w^{2/3}$")
        ax_c.loglog(v3["w"], v3["delta_sim_mm"], "o", color=HYDRO, ms=5.2, mec="#1E293B", mew=0.6, label=f"Hydroelastic Sim (err {v3['max_winkler_err_pct']:.3f}%)")
        ax_c.set_title(r"(c) Hydroelastic: Winkler Law ($E_{\mathrm{pad}}=c\delta^{5/2}$)", loc="left", color=NAVY)
        ax_c.set_xlabel(r"Line Load, $w$ [N/m]")
        ax_c.set_ylabel(r"Penetration Depth, $\delta$ [mm]")
        _style_leg(ax_c.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=6.8))

        # (d) Coulomb Inclined Plane
        ax_d = fig.add_subplot(gs[1, 1])
        ax_d.plot(v4["t_inc"], v4["dx_35_exact_mm"], color=NAVY, lw=1.7, ls="--", label=r"Exact Slide $35^\circ$ ($> \arctan\mu$)")
        ax_d.plot(v4["t_inc"], v4["dx_35_mm"], color=RIGID, lw=1.55, label=f"DER Slide $35^\\circ$ (err {v4['slide_err_pct']:.1f}%)")
        ax_d.plot(v4["t_inc"], v4["dx_18_mm"], color=TEAL, lw=1.6, label=r"DER Stick $18^\circ$ ($< \arctan\mu$)")
        ax_d.set_title(r"(d) Coulomb Friction: Stick vs. Slide ($\mu=0.5$)", loc="left", color=NAVY)
        ax_d.set_xlabel(r"Release Time, $t$ [s]")
        ax_d.set_ylabel(r"Displacement, $\Delta x$ [mm]")
        ax_d.set_xlim(0.0, v4["t_inc"][-1])
        ax_d.set_ylim(-5.0, v4["dx_35_exact_mm"][-1] * 1.24)
        _style_leg(ax_d.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=6.8))

        for ext in ("pdf", "svg", "png"):
            fig.savefig(FIGS_DIR / f"fig_verification.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        pdf_kb = (FIGS_DIR / "fig_verification.pdf").stat().st_size / 1024.0
        print(f"Saved {FIGS_DIR / 'fig_verification'}.{{pdf,svg,png}} ({pdf_kb:.1f} KB)")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        d = np.load(DATA_DIR / "verification_data.npz")
        v1 = {
            "t": d["v1_t"],
            "p_rod_x": d["v1_p_rod_x"],
            "p_box_x": d["v1_p_box_x"],
            "p_tot_x": d["v1_p_tot_x"],
            "p0_x": float(d["v1_p0_x"]),
            "max_rel_drift": float(d["v1_max_rel_drift"]),
        }
        v3 = {
            "pad_kh": float(d["v3_pad_kh"]),
            "pad_r": float(d["v3_pad_r"]),
            "w": d["v3_w"],
            "delta_sim_mm": d["v3_delta_sim_mm"],
            "delta_exact_mm": d["v3_delta_exact_mm"],
            "max_winkler_err_pct": float(d["v3_max_winkler_err_pct"]),
            "d_vals": d["v3_d_vals"],
            "cor_sim": d["v3_cor_sim"],
            "cor_exact": d["v3_cor_exact"],
            "d_curve": d["v3_d_curve"],
            "cor_curve": d["v3_cor_curve"],
            "max_cor_err_pct": float(d["v3_max_cor_err_pct"]),
        }
        v4 = {
            "n_vals": d["v4_n_vals"],
            "cantilever_ratios": d["v4_cantilever_ratios"],
            "t_inc": d["v4_t_inc"],
            "dx_18_mm": d["v4_dx_18_mm"],
            "dx_35_mm": d["v4_dx_35_mm"],
            "dx_35_exact_mm": d["v4_dx_35_exact_mm"],
            "slide_err_pct": float(d["v4_slide_err_pct"]),
        }
        make_pub_verification_fig(v1, v3, v4)
    else:
        generate_all()
