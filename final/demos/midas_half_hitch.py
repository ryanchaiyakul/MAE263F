"""Experiment 2: MIDAS dexterous hand (with PaXini tactile sensors) starting from an
untied straight monofilament fishing line, physically circling a stepped bollard TWICE
(0 -> 360 -> 720 deg) with minimal-force axial sliding, flattening onto the bollard shoulder
for flat capstan cinching & load hold, and finally pulling until the line slides completely
out of the closed MIDAS fingers.

Demonstrates:
  - 6-DOF two-way coupled contact (`SolverCoupledProxy` + `ProxyArm`, R-S-R scheme)
  - Continuous 4-DOF tangent-ray orbital transport (X, Y, Z, yaw 0 -> 4*pi) with wall fairlead
  - Hydroelastic tactile fingertips (`c * delta^(5/2)` + PaXini 283-taxel readout)
  - 5-stage sequence: Cradle -> 720 deg Slide -> Flat Clinch -> Capstan Hold -> Pull-Out Release
  - Hydroelastic vs. Rigid/Pointwise fingertip ablation on the exact same trajectory

Outputs:
  - final/data/midas_knot.npz
  - final/data/midas_summary.json
  - final/data/midas_hydroelastic.usd
  - final/data/midas_rigid.usd
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import newton
import newton.viewer
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(ROOT.parent / "dismech-newton" / "examples"))

from dismech_newton import SolverDiSMech  # noqa: E402
from utils import tactile  # noqa: E402
from utils.common import CACHE, Drive, close_pairs, pads, segment_dofs, smoothstep  # noqa: E402

COMMIT = "6c7d17f4a8cb5414e81653aa2795acc9610e1730"
FINGERS = ("index", "middle", "ring")
THUMB = ("thumb_cmc_roll_joint", "thumb_cmc_side_joint", "thumb_mcp_joint", "thumb_dip_joint")

# Stepped steel bollard (pole + seating pedestal shoulder) & low-friction tabletop
POLE_POS = (0.0, 0.0, 0.180)
POLE_RADIUS = 0.026
POLE_HALF_LEN = 0.180
POLE_MU = 0.16
PEDESTAL_Z = 0.073
PEDESTAL_HALF_H = 0.073  # top shoulder at z = 0.146 m (2 mm clear of initial rope bottom 0.148 m)
PEDESTAL_RADIUS = 0.052
PEDESTAL_MU = 0.04
TABLE_MU = 0.04

# Untied straight monofilament fishing-line DER parameters (wall-mounted at X0 = -0.520 m)
ROPE_RADIUS = 0.007
ROPE_EA = 2.0e3
ROPE_EI = 3.0e-4
ROPE_GJ = 2.0e-4
ROPE_DENSITY = 280.0
ROPE_MU = 0.14
ROPE_SEG = 0.008
ROPE_Z0 = 0.155
ROPE_X0 = -0.520
ROPE_X1 = +0.700
R_EFF = POLE_RADIUS + ROPE_RADIUS  # 0.033 m effective wrap radius

# Finger-palm tunnel pocket relative to palm_base (verified via midas_axial / probe)
P_GRIP_LOCAL = np.array([0.000, +0.082, -0.031], dtype=np.float64)
Y_GRIP_OFFSET = POLE_RADIUS + 1.15 * ROPE_RADIUS  # 0.03405 m initial radial clearance


def smooth_ramp(t: float, t0: float, t1: float, ease: float = 0.50) -> float:
    """C^1 trapezoid-velocity ramp over [t0, t1] with quadratic ease-in/out."""
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    T = t1 - t0
    e = min(ease, 0.49 * T)
    v = 1.0 / (T - e)
    dt = t - t0
    if dt < e:
        return 0.5 * v / e * dt * dt
    if dt <= T - e:
        return 0.5 * v * e + v * (dt - e)
    rem = t1 - t
    return 1.0 - 0.5 * v / e * rem * rem


def hand_xml() -> Path:
    root = CACHE / f"midas_hand_mujoco-{COMMIT}"
    if not root.exists():
        raise FileNotFoundError(f"Expected cached MIDAS MJCF at {root}")
    return root / "assets" / "midas_description" / "midas_whole_hand.xml"


def build_straight_rope_curve() -> tuple[np.ndarray, dict]:
    """Build a 100% untied straight horizontal rope running along +X in front of the vertical pole."""
    n_seg = int(round((ROPE_X1 - ROPE_X0) / ROPE_SEG))
    xs = np.linspace(ROPE_X0, ROPE_X1, n_seg + 1, dtype=np.float64)
    ys = np.full_like(xs, -Y_GRIP_OFFSET)
    zs = np.full_like(xs, ROPE_Z0)
    pts = np.column_stack((xs, ys, zs))
    seg_len = float((ROPE_X1 - ROPE_X0) / n_seg)
    meta = {
        "n_nodes": len(pts),
        "n_seg": n_seg,
        "seg_len": seg_len,
        "x0": ROPE_X0,
        "x1": ROPE_X1,
        "y0": -Y_GRIP_OFFSET,
        "z0": ROPE_Z0,
    }
    return pts, meta


def compute_wrap_deg(x: np.ndarray) -> float:
    """Cumulative positive unwrapped tangent-heading turn angle [deg] around the vertical pole axis (0,0)."""
    r_xy = np.hypot(x[:, 0], x[:, 1])
    # Focus on rope nodes within collar around pole (exclude straight standing lead and hand lead)
    in_collar = r_xy < (POLE_RADIUS + 5.5 * ROPE_RADIUS)
    if np.sum(in_collar) < 4:
        return 0.0
    idx = np.flatnonzero(in_collar)
    i0, i1 = int(idx[0]), int(idx[-1])
    if i1 - i0 < 2:
        return 0.0
    segs = np.diff(x[i0 : i1 + 1], axis=0)
    h_ang = np.arctan2(segs[:, 1], segs[:, 0])
    d_h = (np.diff(h_ang) + np.pi) % (2.0 * np.pi) - np.pi
    return float(max(0.0, np.degrees(np.sum(d_h))))


def compute_coil_radius_mm(x: np.ndarray) -> float:
    """Mean XY radial distance [mm] of rope nodes inside the pole collar region."""
    r_xy = np.hypot(x[:, 0], x[:, 1])
    collar = x[r_xy < 0.065]
    if len(collar) < 4:
        return float(1e3 * Y_GRIP_OFFSET)
    return float(1e3 * np.hypot(collar[:, 0], collar[:, 1]).mean())


def compute_coil_z_spread_mm(x: np.ndarray) -> float:
    """Vertical Z span [mm] of rope nodes wrapped around the pole collar (r_xy < 0.065 m)."""
    r_xy = np.hypot(x[:, 0], x[:, 1])
    collar = x[r_xy < 0.065]
    if len(collar) < 2:
        return 0.0
    return float(1e3 * (collar[:, 2].max() - collar[:, 2].min()))


def orbit_pose(theta: float, l_tan: float, z_grip: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 3D hand palm target (x, y, z) and finger-pocket world position p_grip for wrap angle ``theta``."""
    c, s = float(np.cos(theta)), float(np.sin(theta))
    t_pole = np.array([R_EFF * s, -R_EFF * c, 0.0], dtype=np.float64)
    u_rope = np.array([c, s, 0.0], dtype=np.float64)
    p_grip = t_pole + float(l_tan) * u_rope + np.array([0.0, 0.0, float(z_grip)], dtype=np.float64)
    R_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    palm_xyz = p_grip - R_z @ P_GRIP_LOCAL
    return palm_xyz, p_grip


class MidasDoubleWrapSim:
    """Untied straight rope + 4-DOF MIDAS hand + PaXini sensors circling a pole twice & clinching."""

    fps = 60.0
    substeps = 6  # 2.78 ms substeps
    lin_ke = 2.5e4
    lin_kd = 320.0
    ang_ke = 2.0e3
    ang_kd = 90.0

    # Finger & thumb servo poses (3-finger tunnel + human-curled opposable thumb)
    ready_cradle = (-1.59, -1.04)
    guide = (-1.63, -1.22)
    clinch = (-1.68, -1.40)
    thumb_ready = (1.10, 0.88, -0.95, -1.10)
    thumb_guide = (1.10, 0.88, -0.95, -1.10)
    thumb_clinch = (1.10, 0.88, -0.95, -1.10)

    def __init__(self, use_pads: bool = True, kh: float = 1.0e8, usd_path: Path | None = None, total_time: float = 9.60):
        self.use_pads = use_pads
        self.kh = float(kh)
        self.pts0, self.meta = build_straight_rope_curve()

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverMuJoCo.register_custom_attributes(builder)
        lin_axes = [
            newton.ModelBuilder.JointDofConfig(axis=ax, target_ke=self.lin_ke, target_kd=self.lin_kd)
            for ax in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ]
        ang_axes = [
            newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, 1.0), target_ke=self.ang_ke, target_kd=self.ang_kd)
        ]
        builder.add_mjcf(
            str(hand_xml()),
            base_joint={"joint_type": newton.JointType.D6, "linear_axes": lin_axes, "angular_axes": ang_axes},
        )
        sensors = tactile.mount(builder)

        labels = [label.split("/")[-1] for label in builder.joint_label]
        self.slide = builder.joint_q_start[0]
        palm0, _ = orbit_pose(0.0, 0.460, ROPE_Z0)
        builder.joint_q[self.slide : self.slide + 4] = [palm0[0], palm0[1], palm0[2], 0.0]
        builder.joint_target_q[self.slide : self.slide + 4] = [palm0[0], palm0[1], palm0[2], 0.0]

        self.servo = {
            f: [builder.joint_q_start[labels.index(f + j)] for j in ("_mcp_pitch_joint", "_pip_joint")] for f in FINGERS
        }
        for f in FINGERS:
            for i, v in zip(self.servo[f], self.ready_cradle):
                builder.joint_q[i] = v
                builder.joint_target_q[i] = v
        self.servo["thumb"] = [builder.joint_q_start[labels.index(j)] for j in THUMB]
        for i, v in zip(self.servo["thumb"], self.thumb_ready):
            builder.joint_q[i] = v
            builder.joint_target_q[i] = v

        rod = newton.Rod(self.pts0, radius=ROPE_RADIUS)
        tau = 0.08
        h = self.meta["seg_len"]
        self.ea = ROPE_EA
        bodies, _ = SolverDiSMech.add_rod(
            builder,
            rod=rod,
            stretch_stiffness=ROPE_EA / h,
            stretch_damping=0.005 * ROPE_EA / h,
            bend_stiffness=ROPE_EI / h,
            bend_damping=tau * ROPE_EI / h,
            twist_stiffness=ROPE_GJ / h,
            twist_damping=tau * ROPE_GJ / h,
            cfg=newton.ModelBuilder.ShapeConfig(density=ROPE_DENSITY, mu=ROPE_MU),
        )
        SolverDiSMech.fix_segment(builder, bodies[0])

        # Stepped steel bollard (upper pole + seating pedestal shoulder) & low-friction tabletop
        builder.add_shape_cylinder(
            -1,
            xform=wp.transform(wp.vec3(*POLE_POS), wp.quat_identity()),
            radius=POLE_RADIUS,
            half_height=POLE_HALF_LEN,
            cfg=newton.ModelBuilder.ShapeConfig(mu=POLE_MU),
        )
        builder.add_shape_cylinder(
            -1,
            xform=wp.transform(wp.vec3(0.0, 0.0, PEDESTAL_Z), wp.quat_identity()),
            radius=PEDESTAL_RADIUS,
            half_height=PEDESTAL_HALF_H,
            cfg=newton.ModelBuilder.ShapeConfig(mu=PEDESTAL_MU),
        )
        builder.add_ground_plane(height=0.0, cfg=newton.ModelBuilder.ShapeConfig(mu=TABLE_MU))

        model = builder.finalize()
        if use_pads:
            hand_bodies = set(range(model.body_count)) - set(model.dismech.edge_body.numpy().tolist())
            pads(model, hand_bodies, kh=self.kh)

        self.model = model
        self.control = model.control()
        self.solver = self._proxy(model)
        self.soft = self.solver.solver("soft")
        self.soft.triplets.rest.zero_()
        self.soft.contact.slip_speed = 0.02
        self.mjc = self.solver.solver("mjc")

        self.tactile = tactile.Tactile(model, self.soft, sensors)
        self.tactile.hook()
        self.taxels = [
            self.tactile.pos.numpy()[a:b] * 1e3 for a, b in zip(self.tactile.start, self.tactile.start[1:])
        ]

        self.stand_drive = Drive(model, segment_dofs(model, bodies[0])[:6])

        self.frame_dt = 1.0 / self.fps
        self.sim_dt = self.frame_dt / self.substeps
        self.total_time = float(total_time)
        self.num_frames = int(np.ceil(self.total_time * self.fps))

        self.viewer = None
        if usd_path is not None:
            usd_path.parent.mkdir(parents=True, exist_ok=True)
            self.viewer = newton.viewer.ViewerUSD(
                output_path=str(usd_path), fps=round(self.fps), up_axis="Z", num_frames=self.num_frames
            )
            self.viewer.set_model(model)

        from dismech_newton import flatten_state

        self.state_0, self.state_1 = model.state(), model.state()
        flatten_state(self.state_0)
        flatten_state(self.state_1)
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_1)
        self.target = self.control.joint_target_q.numpy()

        # Finger / thumb keyframes (stay clinched through Stage 5 so pull-out happens via friction slip)
        self.traj_fingers = (
            (0.00, self.ready_cradle),
            (0.35, self.guide),
            (6.40, self.guide),
            (6.75, self.clinch),
            (9.90, self.clinch),
        )
        self.traj_thumb = (
            (0.00, self.thumb_ready),
            (0.35, self.thumb_guide),
            (6.40, self.thumb_guide),
            (6.75, self.thumb_clinch),
            (9.90, self.thumb_clinch),
        )

    @staticmethod
    def _proxy(model):
        capsules = sorted({int(b) for b in model.dismech.edge_body.numpy() if b >= 0})
        hand = [b for b in range(model.body_count) if b not in capsules]
        child = model.joint_child.numpy()
        joints = [j for j in range(model.joint_count) if child[j] in hand]
        shaped = set(model.shape_body.numpy().tolist())

        def mujoco(view):
            return SolverMuJoCo(
                view,
                solver="newton",
                integrator="implicitfast",
                cone="elliptic",
                iterations=150,
                ls_iterations=20,
                use_mujoco_contacts=True,
                njmax=1024,
                nconmax=640,
            )

        return SolverCoupledProxy(
            model,
            entries=[
                SolverCoupled.Entry(name="mjc", solver=mujoco, bodies=hand, joints=joints),
                SolverCoupled.Entry(
                    name="soft",
                    solver=SolverDiSMech,
                    particles=list(range(model.particle_count)),
                    bodies=capsules,
                    joints=[j for j in range(model.joint_count) if j not in joints],
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="mjc", destination="soft", bodies=[b for b in hand if b in shaped]
                    )
                ]
            ),
        )

    @staticmethod
    def _interp_tuple(keys, t: float) -> np.ndarray:
        ts = np.array([k[0] for k in keys], dtype=np.float64)
        vs = np.array([k[1:] if len(k) > 2 else k[1] for k in keys], dtype=np.float64)
        return np.array([np.interp(t, ts, vs[:, c]) for c in range(vs.shape[1])])

    @staticmethod
    def _orbit_params(t: float) -> tuple[float, float, float]:
        """Return (theta, l_tan, z_grip) along the 9.60 s 5-stage double-wrap & pull-out trajectory."""
        u_orbit = float(smooth_ramp(t, 0.40, 6.40, ease=0.50))
        theta = 4.0 * np.pi * u_orbit
        # Rise early during 0->90 deg to clear the taut horizontal standing lead overhead,
        # then descend cleanly to ROPE_Z0 during Stage 3 cinch so both coils seat flat on the bollard shoulder
        z_grip = (
            ROPE_Z0
            + 0.054 * float(smoothstep(t, 0.40, 1.35))
            + 0.010 * u_orbit
            - 0.064 * float(smoothstep(t, 6.40, 7.00))
        )
        l_tan = (
            0.460
            - 0.330 * u_orbit
            + 0.060 * float(smoothstep(t, 6.75, 7.45))
            + 0.250 * float(smooth_ramp(t, 8.15, 9.55, ease=0.20))
        )
        return theta, l_tan, z_grip

    def run(self) -> dict:
        t_wall0 = time.perf_counter()
        n = self.num_frames
        t_hist, wrap_hist, payout_hist, coil_r_hist, coil_zsp_hist = [], [], [], [], []
        t_stand_hist, t_work_hist, grip_z_hist = [], [], []
        min_self_hist, min_pole_hist, touch_hist, slip_hist = [], [], [], []
        pq_hist, jq_hist, taxel_hist = [], [], []
        balance = 0.0
        peak_taxel = None
        peak_force = -1.0
        grip_node = None
        hand_cinch_ref = 0.0
        x_cinch_ref = None
        cinch_ref_set = False
        init_grip_idx = int(np.argmin(np.abs(self.pts0[:, 0] - 0.460)))
        finite_ok = True

        def stand_disp(t: float) -> float:
            return -0.004 * float(smoothstep(t, 0.05, 0.35)) - 0.020 * float(smoothstep(t, 7.50, 8.10))

        for fr in range(n):
            t0 = fr * self.frame_dt
            t1 = (fr + 1) * self.frame_dt

            theta, l_tan, z_grip = self._orbit_params(t0)
            palm_xyz, p_grip = orbit_pose(theta, l_tan, z_grip)
            self.target[self.slide : self.slide + 4] = [palm_xyz[0], palm_xyz[1], palm_xyz[2], theta]
            f_val = self._interp_tuple(self.traj_fingers, t0)
            for fname in FINGERS:
                for j, idx in enumerate(self.servo[fname]):
                    self.target[idx] = f_val[j]
            th_val = self._interp_tuple(self.traj_thumb, t0)
            for j, idx in enumerate(self.servo["thumb"]):
                self.target[idx] = th_val[j]
            self.control.joint_target_q.assign(self.target)

            d0, d1 = stand_disp(t0), stand_disp(t1)
            self.stand_drive.set(np.array([d0, 0, 0, d0, 0, 0]), np.array([d1, 0, 0, d1, 0, 0]))

            for k in range(self.substeps):
                self.stand_drive(self.state_0, (k + 1) / self.substeps)
                self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
                self.state_0, self.state_1 = self.state_1, self.state_0
                self.tactile.commit(self.sim_dt)
            self.tactile.sample()

            if self.viewer is not None:
                self.viewer.begin_frame(t1)
                self.viewer.log_state(self.state_0)
                self.viewer.end_frame()

            x = self.state_0.particle_q.numpy().astype(np.float64)
            jq = self.state_0.joint_q.numpy().astype(np.float64)
            if not (np.isfinite(x).all() and np.isfinite(jq).all()):
                finite_ok = False
                print(f"  [ABORT t={t1:.2f}s] non-finite state detected", flush=True)
                break
            pq_hist.append(x.astype(np.float32))
            jq_hist.append(jq.astype(np.float32))

            seg = np.linalg.norm(np.diff(x, axis=0), axis=1)
            # Standing tension near -X anchor; working tension in lead between pole & hand grip
            t_stand = self.ea * float(np.maximum(seg[2:12] / self.meta["seg_len"] - 1.0, 0.0).mean())

            # Closest rope node to finger pocket p_grip
            cur_idx = int(np.argmin(np.linalg.norm(x - p_grip, axis=1)))
            payout_m = float((cur_idx - init_grip_idx) * self.meta["seg_len"])
            w_lo = max(14, cur_idx - 10)
            w_hi = max(w_lo + 2, cur_idx - 2)
            t_work = self.ea * float(np.maximum(seg[w_lo:w_hi] / self.meta["seg_len"] - 1.0, 0.0).mean())

            # Stage 3 power clinch axial slip check (captured once at t ~ 6.75 s)
            theta1, l_tan1, _ = self._orbit_params(t1)
            if not cinch_ref_set and (t1 >= 6.75 - 0.5 * self.frame_dt):
                x_cinch_ref = x.copy()
                grip_node = cur_idx
                hand_cinch_ref = l_tan1
                cinch_ref_set = True
            slip = (l_tan1 - hand_cinch_ref) - float(x[grip_node, 0] - x_cinch_ref[grip_node, 0]) if cinch_ref_set else 0.0

            wrap_deg = compute_wrap_deg(x)
            coil_r_mm = compute_coil_radius_mm(x)
            coil_zsp_mm = compute_coil_z_spread_mm(x)
            grip_z_mm = float(1e3 * x[cur_idx, 2])

            _, _, gaps = close_pairs(x, ROPE_RADIUS, exclude=5, reach=5 * ROPE_RADIUS)
            self_g = float(gaps.min()) if len(gaps) else 2.5
            p_clear = float(np.hypot(x[:, 0], x[:, 1]).min() / R_EFF)

            tac = self.tactile
            force, raw, total = tac.force.numpy(), tac.raw.numpy(), tac.total.numpy()
            back = np.einsum("tji,tj->ti", tac.frame.numpy(), force * [1.0, 1.0, -1.0])
            ranges = list(zip(tac.start, tac.start[1:]))
            sums = np.array([back[a:b].sum(0) for a, b in ranges])
            balance = max(balance, float(np.abs(sums - total).max()))
            f_touch = [float(tactile.LSB) * raw[a:b, 2].sum() for a, b in ranges]
            taxel_frame = (float(tactile.LSB) * raw[:, 2]).astype(np.float32)
            taxel_hist.append(taxel_frame)
            if sum(f_touch) > peak_force and 6.70 <= t1 <= 8.60:
                peak_force = sum(f_touch)
                peak_taxel = taxel_frame

            t_hist.append(t1)
            wrap_hist.append(wrap_deg)
            payout_hist.append(payout_m)
            coil_r_hist.append(coil_r_mm)
            coil_zsp_hist.append(coil_zsp_mm)
            t_stand_hist.append(t_stand)
            t_work_hist.append(t_work)
            grip_z_hist.append(grip_z_mm)
            min_self_hist.append(self_g)
            min_pole_hist.append(p_clear)
            touch_hist.append(f_touch)
            slip_hist.append(slip)

            if fr % 36 == 0 or fr == n - 1:
                print(
                    f"  [{'hydro' if self.use_pads else 'rigid'} t={t1:.2f}s] "
                    f"wrap={wrap_deg:5.1f}deg pay={payout_m*1e3:5.1f}mm R={coil_r_mm:4.1f}mm zsp={coil_zsp_mm:4.1f}mm "
                    f"touch={[round(float(v), 1) for v in f_touch]} sum={sum(f_touch):5.1f}N "
                    f"Tw={t_work:5.1f}N Ts={t_stand:5.1f}N z={grip_z_mm:4.1f}mm gap={self_g:.3f}D",
                    flush=True,
                )

        if self.viewer is not None:
            self.viewer.close()

        wall_s = time.perf_counter() - t_wall0
        counts = self.soft.counts.numpy().astype(int).tolist()
        return {
            "t": np.asarray(t_hist, dtype=np.float64),
            "wrap_deg": np.asarray(wrap_hist, dtype=np.float64),
            "axial_payout_m": np.asarray(payout_hist, dtype=np.float64),
            "coil_radius_mm": np.asarray(coil_r_hist, dtype=np.float64),
            "coil_z_spread_mm": np.asarray(coil_zsp_hist, dtype=np.float64),
            "T_stand": np.asarray(t_stand_hist, dtype=np.float64),
            "T_work": np.asarray(t_work_hist, dtype=np.float64),
            "grip_z_mm": np.asarray(grip_z_hist, dtype=np.float64),
            "min_self_gap_D": np.asarray(min_self_hist, dtype=np.float64),
            "min_pole_gap": np.asarray(min_pole_hist, dtype=np.float64),
            "touch": np.asarray(touch_hist, dtype=np.float64),
            "slip": np.asarray(slip_hist, dtype=np.float64),
            "particle_q": np.asarray(pq_hist, dtype=np.float32),
            "joint_q": np.asarray(jq_hist, dtype=np.float32),
            "taxels": np.asarray(taxel_hist, dtype=np.float32),
            "peak_taxels": peak_taxel if peak_taxel is not None else np.zeros(self.tactile.count, dtype=np.float32),
            "taxel_start": self.tactile.start,
            "taxel_pos": self.tactile.pos.numpy(),
            "counts": np.asarray(counts, dtype=np.int32),
            "joint_labels": np.asarray(self.model.joint_label),
            "joint_q_start": self.model.joint_q_start.numpy(),
            "balance": float(balance),
            "wall_s": float(wall_s),
            "finite": bool(finite_ok and len(pq_hist) == n and np.isfinite(pq_hist[-1]).all()),
        }


def render_midas_diag_strip(res: dict, out_path: Path) -> None:
    """Render a 6-panel elevated 3/4 MuJoCo EGL strip across the 5-stage monofilament rollout."""
    spec = mujoco.MjSpec.from_file(str(hand_xml()))
    spec.option.gravity = [0, 0, -9.81]
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720
    wb = spec.worldbody
    wb.add_light(pos=[0.5, -0.8, 0.9], dir=[-0.3, 0.5, -0.6], diffuse=[0.95, 0.95, 0.95], ambient=[0.42, 0.42, 0.42])
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=list(POLE_POS),
        size=[POLE_RADIUS, POLE_HALF_LEN, 0.0],
        rgba=[0.42, 0.50, 0.62, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, PEDESTAL_Z],
        size=[PEDESTAL_RADIUS, PEDESTAL_HALF_H, 0.0],
        rgba=[0.24, 0.31, 0.42, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.08, 0.0, -0.005],
        size=[0.88, 0.72, 0.005],
        rgba=[0.78, 0.82, 0.87, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.575, 0.0, 0.210],
        size=[0.015, 0.680, 0.210],
        rgba=[0.74, 0.78, 0.84, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[-0.538, -Y_GRIP_OFFSET, ROPE_Z0],
        quat=[0.7071068, 0.0, 0.7071068, 0.0],
        size=[0.011, 0.020, 0.0],
        rgba=[0.26, 0.32, 0.42, 1.0],
    )
    base_body = wb.bodies[0]
    for nm, tp, ax in (
        ("slide_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
        ("slide_y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
        ("slide_z", mujoco.mjtJoint.mjJNT_SLIDE, [0, 0, 1]),
        ("yaw_z", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1]),
    ):
        base_body.add_joint(name=nm, type=tp, axis=ax)
    m = spec.compile()
    d = mujoco.MjData(m)

    q_labels = [str(s).split("/")[-1] for s in res["joint_labels"]]
    q_starts = res["joint_q_start"]
    mjc_qidx = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)}

    r = mujoco.Renderer(m, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.02, 0.0, 0.155]
    cam.distance = 1.24
    cam.azimuth = 114.0
    cam.elevation = -26.0

    from PIL import Image, ImageDraw

    t_arr = res["t"]
    target_times = [0.25, 3.40, 6.40, 7.95, 8.70, 9.15]
    panels = []
    for ts in target_times:
        fi = int(np.argmin(np.abs(t_arr - ts)))
        jq = res["joint_q"][fi]
        d.qpos[mjc_qidx["slide_x"]] = float(jq[0])
        d.qpos[mjc_qidx["slide_y"]] = float(jq[1])
        d.qpos[mjc_qidx["slide_z"]] = float(jq[2])
        d.qpos[mjc_qidx["yaw_z"]] = float(jq[3])
        for lbl, qs in zip(q_labels, q_starts):
            if lbl in mjc_qidx and qs < len(jq):
                d.qpos[mjc_qidx[lbl]] = float(jq[qs])
        mujoco.mj_kinematics(m, d)
        r.update_scene(d, camera=cam)
        scn = r.scene
        pts = res["particle_q"][fi]
        n_seg = len(pts) - 1
        for k in range(n_seg):
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            u = k / max(n_seg - 1, 1)
            rgba = np.array([0.88 - 0.65 * u, 0.48 + 0.25 * np.sin(np.pi * u), 0.18 + 0.65 * u, 1.0], dtype=np.float32)
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, ROPE_RADIUS, pts[k], pts[k + 1])
            scn.ngeom += 1

        img = Image.fromarray(r.render())
        draw = ImageDraw.Draw(img)
        fsum = float(res["touch"][fi].sum())
        wdeg = float(res["wrap_deg"][fi])
        tst = float(res["T_stand"][fi])
        zsp = float(res["coil_z_spread_mm"][fi])
        draw.rectangle([8, 8, 465, 36], fill=(255, 255, 255))
        draw.text((14, 14), f"t={t_arr[fi]:.2f}s w={wdeg:.0f}deg F={fsum:.1f}N Ts={tst:.1f}N zsp={zsp:.0f}mm", fill=(20, 30, 50))
        panels.append(img)
    r.close()
    grid = Image.new("RGB", (640 * 3, 480 * 2))
    for i, p in enumerate(panels):
        grid.paste(p, ((i % 3) * 640, (i // 3) * 480))
    grid.save(out_path)
    print(f"[Diag] Saved MIDAS double-wrap MuJoCo render to {out_path}")


def _safe(arr: np.ndarray, mask: np.ndarray, fn) -> float:
    return float(fn(arr[mask])) if np.any(mask) else 0.0


def summarize_midas(res: dict) -> dict:
    t = res["t"]
    touch_sum = res["touch"].sum(axis=1)
    guide_win = (t >= 0.40) & (t <= 6.40)
    cinch_win = (t >= 6.75) & (t <= 7.45)
    cinch_end = (t >= 7.25) & (t <= 7.45)
    hold_win = (t >= 7.60) & (t <= 8.10)
    pullout_win = t >= 8.15
    grip_win = (t >= 6.75) & (t <= 8.60)
    t_c1 = int(np.argmin(np.abs(t - 3.40)))
    t_c2 = int(np.argmin(np.abs(t - 6.40)))
    t_hold_end = int(np.argmin(np.abs(t - 8.10)))
    t_end = len(t) - 1
    touch_cinch_mean = _safe(touch_sum, cinch_win, np.mean)
    touch_cinch_std = _safe(touch_sum, cinch_win, np.std)
    touch_hold_mean = _safe(touch_sum, hold_win, np.mean)
    touch_hold_std = _safe(touch_sum, hold_win, np.std)
    f_grip = touch_sum[grip_win]
    touch_ripple_pct = float(100.0 * np.std(np.diff(f_grip)) / max(np.mean(f_grip), 1e-8)) if len(f_grip) > 2 else 0.0
    t_stand_hold = _safe(res["T_stand"], hold_win, np.mean)
    t_work_hold = _safe(res["T_work"], hold_win, np.mean)
    after_pull = np.flatnonzero((t > 8.15) & (touch_sum < 0.1))
    pullout_time_s = float(t[int(after_pull[0])]) if len(after_pull) else float(t[t_end])
    return {
        "finite": bool(res["finite"]),
        "wrap_init_deg": float(res["wrap_deg"][0]),
        "wrap_circle1_deg": float(res["wrap_deg"][t_c1]),
        "wrap_circle2_deg": float(res["wrap_deg"][t_c2]),
        "wrap_hold_deg": float(res["wrap_deg"][t_hold_end]),
        "wrap_final_deg": float(res["wrap_deg"][t_end]),
        "axial_payout_mm": float(1e3 * res["axial_payout_m"][t_c2]),
        "coil_radius_cinch_mm": float(_safe(res["coil_radius_mm"], cinch_end, np.mean)),
        "coil_radius_hold_mm": float(_safe(res["coil_radius_mm"], hold_win, np.mean)),
        "coil_z_spread_hold_mm": float(_safe(res["coil_z_spread_mm"], hold_win, np.mean)),
        "touch_guide_mean_N": _safe(touch_sum, guide_win, np.mean),
        "touch_guide_std_N": _safe(touch_sum, guide_win, np.std),
        "guide_min_z_mm": _safe(res["grip_z_mm"], guide_win, np.min),
        "touch_per_finger_cinch_N": [
            _safe(res["touch"][:, j], cinch_win, np.mean) for j in range(res["touch"].shape[1])
        ],
        "touch_sum_cinch_mean_N": touch_cinch_mean,
        "touch_sum_cinch_std_N": touch_cinch_std,
        "touch_chatter_pct": float(100.0 * touch_cinch_std / max(touch_cinch_mean, 1e-8)),
        "touch_hold_mean_N": touch_hold_mean,
        "touch_hold_std_N": touch_hold_std,
        "touch_hold_chatter_pct": float(100.0 * touch_hold_std / max(touch_hold_mean, 1e-8)),
        "touch_ripple_pct": touch_ripple_pct,
        "cinch_slip_mm": float(1e3 * _safe(res["slip"], cinch_end, np.mean)),
        "T_work_peak_N": _safe(res["T_work"], t >= 6.75, np.max),
        "T_work_pullout_peak_N": _safe(res["T_work"], pullout_win, np.max),
        "T_stand_cinch_N": _safe(res["T_stand"], cinch_win, np.max),
        "T_stand_load_hold_N": t_stand_hold,
        "T_stand_load_hold_peak_N": _safe(res["T_stand"], hold_win, np.max),
        "T_work_load_hold_N": t_work_hold,
        "capstan_ratio": float(t_stand_hold / max(t_work_hold, 0.1)),
        "pullout_time_s": pullout_time_s,
        "pullout_final_force_N": float(touch_sum[t_end]),
        "pullout_complete": bool(touch_sum[t_end] < 0.1 and res["T_work"][t_end] < 0.5),
        "min_self_gap_D": float(res["min_self_gap_D"].min()),
        "min_pole_gap": float(res["min_pole_gap"].min()),
        "taxel_balance_N": float(res["balance"]),
        "counts_unconv": int(res["counts"][0]),
        "counts_stall": int(res["counts"][1]),
        "counts_fail": int(res["counts"][2]),
        "wall_s": float(res["wall_s"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("hydro", "rigid", "all"), default="all")
    parser.add_argument("--diag", action="store_true", help="Render MuJoCo EGL diagnostic strip for first mode")
    parser.add_argument("--stop_t", type=float, default=9.60, help="Simulation duration in seconds")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    npz_out: dict[str, np.ndarray] = {}
    summary: dict = {}

    modes = ("hydro", "rigid") if args.mode == "all" else (args.mode,)
    for m in modes:
        use_pads = m == "hydro"
        usd_path = DATA_DIR / f"midas_{'hydroelastic' if use_pads else 'rigid'}.usd"
        print(f"\n[MIDAS Straight->Double-Wrap] Running {m} (pads={use_pads}, T={args.stop_t:.2f}s)...")
        sim = MidasDoubleWrapSim(
            use_pads=use_pads,
            kh=1.0e8,
            usd_path=usd_path if args.stop_t >= 8.0 else None,
            total_time=args.stop_t,
        )
        res = sim.run()
        summary[m] = summarize_midas(res)
        print(f"  Summary {m}: {json.dumps(summary[m], indent=2)}")
        if args.diag and m == modes[0]:
            render_midas_diag_strip(res, DATA_DIR / f"midas_diag_{m}.png")
        for k, v in res.items():
            if isinstance(v, np.ndarray):
                npz_out[f"{m}_{k}"] = v
        del sim
        gc.collect()

    if args.mode == "all":
        _, meta = build_straight_rope_curve()
        for k, v in meta.items():
            npz_out[f"meta_{k}"] = np.asarray(v)
        npz_path = DATA_DIR / "midas_knot.npz"
        json_path = DATA_DIR / "midas_summary.json"
        np.savez_compressed(npz_path, **npz_out)
        json_path.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved {npz_path} and {json_path}")


if __name__ == "__main__":
    main()
