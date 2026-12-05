"""Experiment 1: Franka FR3 cable pick-and-place ablation (Rigid/Pointwise vs. Hydroelastic pads)
and grasp-parameter gradient smoothness study.

Outputs:
  - final/data/franka_ablation.npz
  - final/data/franka_summary.json
  - final/data/franka_hydroelastic.usd
  - final/data/franka_rigid.usd
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import newton
import newton.viewer
import numpy as np
import warp as wp
from newton import ik
from newton.examples.multiphysics.example_franka_cable_ik_pick_place import (
    CABLE_CENTER,
    CABLE_LENGTH,
    GRIP_HOLD,
    GRIP_OPEN,
    GRIP_STIFFNESS,
    GRIPPER_DOWN,
)
from newton.solvers import SolverMuJoCo
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(ROOT.parent / "dismech-newton" / "examples"))

from dismech_newton import SolverDiSMech  # noqa: E402
from utils.common import TCP, CableExample, add_franka, pads, set_franka_targets  # noqa: E402


def default_pick_place_keyframes(
    q_hold: float = GRIP_HOLD,
    dz: float = 0.0,
) -> list[tuple[float, float, float, float, float]]:
    """5.5 s (330-frame) pick-and-place keyframes matching Newton's benchmark horizon."""
    cx, cy, cz = (float(c) for c in CABLE_CENTER)
    cz_grasp = cz + float(dz)
    up, (tx, ty) = cz + 0.20, (0.4, 0.25)
    return [
        (1.0, cx, cy, up, GRIP_OPEN),       # 1.0 s: approach above cable
        (0.5, cx, cy, cz_grasp, GRIP_OPEN), # 1.5 s: descend to cable
        (1.0, cx, cy, cz_grasp, q_hold),    # 2.5 s: grasp
        (1.0, cx, cy, up, q_hold),          # 3.5 s: lift
        (1.0, tx, ty, up, q_hold),          # 4.5 s: carry
        (0.5, tx, ty, cz, q_hold),          # 5.0 s: lower
        (0.5, tx, ty, cz, q_hold),          # 5.5 s: settle at target
    ]


def pinch_lift_keyframes(
    q_hold: float = GRIP_HOLD,
    dz: float = 0.0,
) -> tuple[list[tuple[float, float, float, float, float]], tuple[float, float]]:
    """Fast 2.6 s (156-frame) pinch-and-lift trajectory for parameter sweep studies."""
    cx, cy, cz = (float(c) for c in CABLE_CENTER)
    cz_grasp = cz + float(dz)
    up = cz + 0.20
    keys = [
        (0.35, cx, cy, up, GRIP_OPEN),
        (0.35, cx, cy, cz_grasp, GRIP_OPEN),
        (0.70, cx, cy, cz_grasp, q_hold),
        (0.80, cx, cy, up, q_hold),
        (0.40, cx, cy, up, q_hold),
    ]
    return keys, (2.15, 2.60)


class FrankaPickPlaceSim(CableExample):
    """Self-contained Franka FR3 + DER cable simulation with optional hydroelastic finger pads."""

    substeps = 10
    fps = 60
    radius = 0.005
    segments = 19

    def __init__(
        self,
        viewer,
        kh: float | None = 1.0e8,
        keyframes: list[tuple[float, float, float, float, float]] | None = None,
        kp_finger: float = GRIP_STIFFNESS,
        kd_finger: float = 100.0,
        slip_speed: float = 0.1,
        effort_limit_finger: float = 1500.0,
        record_frames: bool = True,
    ):
        self.kh = float(kh) if kh is not None else 0.0
        self.kp_finger = float(kp_finger)
        self.record_frames = record_frames
        self.surface = float(CABLE_CENTER[2]) - self.radius
        self.place = (0.4, 0.25)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverMuJoCo.register_custom_attributes(builder)
        builder.rigid_gap = 0.0
        add_franka(builder, self.surface)

        builder.joint_target_ke[:7] = [400.0] * 7
        builder.joint_target_kd[:7] = [80.0] * 7
        builder.joint_target_ke[7:9] = [self.kp_finger] * 2
        builder.joint_target_kd[7:9] = [float(kd_finger)] * 2
        builder.joint_effort_limit[:4] = [87.0] * 4
        builder.joint_effort_limit[4:7] = [12.0] * 3
        builder.joint_effort_limit[7:9] = [float(effort_limit_finger)] * 2
        builder.joint_armature[:7] = [1.0e-3] * 7
        builder.joint_armature[7:9] = [0.0] * 2
        builder.custom_attributes["mujoco:gravcomp"].values = dict.fromkeys(range(builder.body_count), 1.0)

        n = self.segments + 1
        x = float(CABLE_CENTER[0]) + (np.linspace(0.0, 1.0, n) - 0.5) * CABLE_LENGTH
        points = np.column_stack((x, np.full(n, float(CABLE_CENTER[1])), np.full(n, float(CABLE_CENTER[2]))))
        cfg = newton.ModelBuilder.ShapeConfig(density=100.0, mu=1.0)
        r = self.segments / 19
        SolverDiSMech.add_rod(
            builder,
            rod=newton.Rod(points, radius=self.radius),
            cfg=cfg,
            stretch_stiffness=1.0e2 * r,
            stretch_damping=1.0e-1 * r,
            bend_stiffness=4.0e-4 * r,
            bend_damping=8.0e-7 * r,
            collide=True,
        )
        builder.add_ground_plane(height=self.surface, cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
        model = builder.finalize()

        if self.kh > 0.0:
            pads(model, [b for b, label in enumerate(model.body_label) if "finger" in label], kh=self.kh)

        self.control = model.control()

        def mujoco(m):
            return SolverMuJoCo(
                m,
                solver="newton",
                integrator="implicitfast",
                cone="elliptic",
                iterations=100,
                ls_iterations=20,
                use_mujoco_contacts=True,
                njmax=256,
                nconmax=64,
            )

        solver = self._proxy(model, mujoco)
        self.soft = solver.solver("soft")
        self.soft.contact.slip_speed = float(slip_speed)
        self.fingers = [b for b, label in enumerate(solver.view("soft").body_label) if "finger" in label]
        self.start(viewer, model, solver)

        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_1)
        self._build_ik(model)

        if keyframes is None:
            keyframes = default_pick_place_keyframes()
        self.key_times = np.cumsum([k[0] for k in keyframes])
        self.keys = np.array([k[1:] for k in keyframes], dtype=np.float64)

        mass = float(model.particle_mass.numpy().sum())
        self.weight = 9.81 * mass

        self.t_hist: list[float] = []
        self.fn_left_hist: list[float] = []
        self.fn_right_hist: list[float] = []
        self.fn_mean_hist: list[float] = []
        self.fz_lift_hist: list[float] = []
        self.servo_force_hist: list[float] = []
        self.q_finger_hist: list[np.ndarray] = []
        self.grip_target_hist: list[float] = []
        self.res_norm_hist: list[float] = []
        self.cable_mid_z_hist: list[float] = []
        self.particle_q_hist: list[np.ndarray] = []
        self.joint_q_hist: list[np.ndarray] = []

    @staticmethod
    def _proxy(model, mujoco):
        capsules = sorted({int(b) for b in model.dismech.edge_body.numpy() if b >= 0})
        franka = [b for b in range(model.body_count) if b not in capsules]
        child = model.joint_child.numpy()
        joints = [j for j in range(model.joint_count) if child[j] in franka]
        gripper = [b for b in franka if "hand" in model.body_label[b] or "finger" in model.body_label[b]]
        return SolverCoupledProxy(
            model,
            entries=[
                SolverCoupled.Entry(name="mjc", solver=mujoco, bodies=franka, joints=joints),
                SolverCoupled.Entry(
                    name="soft",
                    solver=SolverDiSMech,
                    particles=list(range(model.particle_count)),
                    bodies=capsules,
                    joints=[j for j in range(model.joint_count) if j not in joints],
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[SolverCoupledProxy.Proxy(source="mjc", destination="soft", bodies=gripper)]
            ),
        )

    def _build_ik(self, model):
        arm = newton.ModelBuilder()
        add_franka(arm, self.surface)
        ik_model = arm.finalize(device=model.device)
        n = self.n_coords = ik_model.joint_coord_count
        self.ik_q = wp.clone(model.joint_q.reshape((1, -1))[:, :n])
        self.target_q = self.control.joint_target_q.reshape((1, -1))
        hand = next(i for i, label in enumerate(ik_model.body_label) if label.endswith("fr3_hand"))
        self.ik_pos = wp.zeros(1, dtype=wp.vec3, device=model.device)
        rot = wp.array([wp.vec4(*GRIPPER_DOWN)], dtype=wp.vec4, device=model.device)
        lower = wp.clone(model.joint_limit_lower.reshape((1, -1))[:, :n]).flatten()
        upper = wp.clone(model.joint_limit_upper.reshape((1, -1))[:, :n]).flatten()
        self.ik = ik.IKSolver(
            model=ik_model,
            n_problems=1,
            objectives=[
                ik.IKObjectivePosition(link_index=hand, link_offset=wp.vec3(0.0, 0.0, TCP), target_positions=self.ik_pos),
                ik.IKObjectiveRotation(link_index=hand, link_offset_rotation=wp.quat_identity(), target_rotations=rot),
                ik.IKObjectiveJointLimit(joint_limit_lower=lower, joint_limit_upper=upper, weight=10.0),
            ],
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.finger = wp.full(1, GRIP_OPEN, dtype=float, device=model.device)
        self._cur_finger_target = float(GRIP_OPEN)

    def drive(self, t0: float, t1: float):
        t = min(t0, float(self.key_times[-1]) - 1.0e-6)
        i = int(np.searchsorted(self.key_times, t))
        start = self.key_times[i - 1] if i > 0 else 0.0
        a = float(np.clip((t - start) / max(self.key_times[i] - start, 1.0e-6), 0.0, 1.0))
        x, y, z, finger = (1.0 - a) * self.keys[max(i - 1, 0)] + a * self.keys[i]
        self.ik_pos.fill_(wp.vec3(x, y, z))
        self.finger.fill_(float(finger))
        self._cur_finger_target = float(finger)

    def simulate(self):
        self.ik.step(self.ik_q, self.ik_q, iterations=24)
        wp.launch(set_franka_targets, dim=self.n_coords, inputs=[self.ik_q, self.finger], outputs=[self.target_q])
        super().simulate()

    def step(self):
        super().step()
        f = self.soft.body_reaction.numpy()[self.fingers, :3]
        jq = self.state_0.joint_q.numpy()
        q_f = jq[7:9]
        pq = self.state_0.particle_q.numpy()
        mid = 0.5 * (pq[self.segments // 2] + pq[self.segments // 2 + 1])

        self.t_hist.append(float(self.sim_time))
        self.fn_left_hist.append(float(abs(f[0, 1])))
        self.fn_right_hist.append(float(abs(f[1, 1])))
        self.fn_mean_hist.append(float(np.mean(np.abs(f[:, 1]))))
        self.fz_lift_hist.append(float(-f[:, 2].sum()))
        self.servo_force_hist.append(float(self.kp_finger * (float(q_f.mean()) - self._cur_finger_target)))
        self.q_finger_hist.append(q_f.copy())
        self.grip_target_hist.append(self._cur_finger_target)
        self.res_norm_hist.append(float(self.soft.residual_norm.numpy()[0]))
        self.cable_mid_z_hist.append(float(mid[2]))
        if self.record_frames:
            self.particle_q_hist.append(pq.copy())
            self.joint_q_hist.append(jq[:9].copy())


def run_rollout(
    kh: float | None,
    keyframes: list[tuple[float, float, float, float, float]],
    kp_finger: float = GRIP_STIFFNESS,
    kd_finger: float = 100.0,
    slip_speed: float = 0.1,
    effort_limit_finger: float = 1500.0,
    usd_path: Path | None = None,
    record_frames: bool = True,
) -> dict:
    total_time = float(sum(k[0] for k in keyframes))
    num_frames = int(round(total_time * FrankaPickPlaceSim.fps))
    if usd_path is not None:
        usd_path.parent.mkdir(parents=True, exist_ok=True)
        viewer = newton.viewer.ViewerUSD(output_path=str(usd_path), fps=FrankaPickPlaceSim.fps, up_axis="Z", num_frames=num_frames)
    else:
        viewer = newton.viewer.ViewerNull(num_frames=num_frames)

    t_wall0 = time.perf_counter()
    sim = FrankaPickPlaceSim(
        viewer,
        kh=kh,
        keyframes=keyframes,
        kp_finger=kp_finger,
        kd_finger=kd_finger,
        slip_speed=slip_speed,
        effort_limit_finger=effort_limit_finger,
        record_frames=record_frames,
    )
    for _ in range(num_frames):
        sim.step()
        if usd_path is not None:
            sim.render()
    wall_s = time.perf_counter() - t_wall0

    if usd_path is not None:
        viewer.close()

    x_final = sim.state_0.particle_q.numpy().copy()
    mid_final = 0.5 * (x_final[sim.segments // 2] + x_final[sim.segments // 2 + 1])
    place_err = float(np.linalg.norm(mid_final[:2] - np.array(sim.place)))
    min_z_clearance = float(x_final[:, 2].min() - sim.surface)
    counts = sim.soft.counts.numpy().astype(int).tolist()
    weight = float(sim.weight)

    out = {
        "t": np.asarray(sim.t_hist, dtype=np.float64),
        "fn_left": np.asarray(sim.fn_left_hist, dtype=np.float64),
        "fn_right": np.asarray(sim.fn_right_hist, dtype=np.float64),
        "fn_mean": np.asarray(sim.fn_mean_hist, dtype=np.float64),
        "fz_lift": np.asarray(sim.fz_lift_hist, dtype=np.float64),
        "servo_force": np.asarray(sim.servo_force_hist, dtype=np.float64),
        "q_finger": np.asarray(sim.q_finger_hist, dtype=np.float64),
        "grip_target": np.asarray(sim.grip_target_hist, dtype=np.float64),
        "res_norm": np.asarray(sim.res_norm_hist, dtype=np.float64),
        "cable_mid_z": np.asarray(sim.cable_mid_z_hist, dtype=np.float64),
        "place_err_m": place_err,
        "min_z_clearance_m": min_z_clearance,
        "counts": np.asarray(counts, dtype=np.int32),
        "wall_s": wall_s,
        "weight_N": weight,
        "surface_z": float(sim.surface),
        "finite": bool(np.isfinite(x_final).all()),
    }
    if record_frames:
        out["particle_q"] = np.asarray(sim.particle_q_hist, dtype=np.float32)
        out["joint_q"] = np.asarray(sim.joint_q_hist, dtype=np.float32)

    del sim, viewer
    gc.collect()
    return out


def compute_hold_metrics(res: dict, t_start: float = 3.25, t_end: float = 4.75) -> dict:
    t = res["t"]
    held = (t > t_start) & (t < t_end)
    fn = res["fn_mean"][held]
    fz = res["fz_lift"][held]
    servo = res["servo_force"][held]
    servo_mean = float(np.mean(servo))
    fn_std = float(np.std(fn))
    fn_p2p = float(np.max(fn) - np.min(fn))
    return {
        "fn_mean_N": float(np.mean(fn)),
        "fn_std_N": fn_std,
        "fn_p2p_N": fn_p2p,
        "chatter_pct": float(100.0 * fn_std / max(abs(servo_mean), 1e-8)),
        "p2p_pct": float(100.0 * fn_p2p / max(abs(servo_mean), 1e-8)),
        "servo_mean_N": servo_mean,
        "grip_servo_rel_err_pct": float(100.0 * np.mean(np.abs(fn - servo)) / max(abs(servo_mean), 1e-8)),
        "fz_mean_N": float(np.mean(fz)),
        "fz_std_N": float(np.std(fz)),
        "fz_p2p_N": float(np.max(fz) - np.min(fz)),
        "weight_N": float(res["weight_N"]),
        "lift_ratio": float(np.mean(fz) / max(res["weight_N"], 1e-8)),
        "place_err_cm": float(100.0 * res["place_err_m"]),
        "min_z_clearance_mm": float(1000.0 * res["min_z_clearance_m"]),
        "counts_unconv": int(res["counts"][0]),
        "counts_stall": int(res["counts"][1]),
        "counts_fail": int(res["counts"][2]),
        "mean_res_norm": float(np.mean(res["res_norm"])),
        "wall_s": float(res["wall_s"]),
        "finite": bool(res["finite"]),
    }


def gradient_smoothness_stats(x: np.ndarray, y: np.ndarray) -> dict:
    """Compute central finite-difference gradient and quantitative smoothness statistics."""
    grad = np.gradient(y, x)
    dgrad = np.diff(grad)
    tv = float(np.sum(np.abs(dgrad)))
    dx = float(np.mean(np.diff(x)))
    d2y = np.diff(y, n=2) / (dx * dx)
    rms_curv = float(np.sqrt(np.mean(d2y * d2y)))
    eps = 1e-3 * max(float(np.max(np.abs(grad))), 1e-8)
    nz = grad[np.abs(grad) > eps]
    flips = int(np.sum(nz[1:] * nz[:-1] < 0.0)) if len(nz) > 1 else 0
    return {
        "grad": grad,
        "grad_tv": tv,
        "rms_d2": rms_curv,
        "sign_flips": flips,
        "grad_std_diff": float(np.std(dgrad)),
    }


def run_part_a() -> tuple[dict, dict]:
    # 1. Baseline regime (kp=1000, ss=0.10, exact Newton pick-place 330 frames)
    # 2. Stress regimes demonstrating chatter under default slip_speed=0.01 and stiff gripper servo kp=20000
    configs = [
        ("rigid", None, 1000.0, 100.0, 0.10, 1500.0, DATA_DIR / "franka_rigid.usd", True),
        ("hydro_1e7", 1.0e7, 1000.0, 100.0, 0.10, 1500.0, None, True),
        ("hydro_1e8", 1.0e8, 1000.0, 100.0, 0.10, 1500.0, DATA_DIR / "franka_hydroelastic.usd", True),
        ("hydro_1e9", 1.0e9, 1000.0, 100.0, 0.10, 1500.0, None, True),
        ("rigid_ss01", None, 1000.0, 100.0, 0.01, 1500.0, None, False),
        ("hydro_ss01", 1.0e8, 1000.0, 100.0, 0.01, 1500.0, None, False),
        ("rigid_kp20k", None, 20000.0, 141.4, 0.10, 5000.0, None, False),
        ("hydro_kp20k", 1.0e8, 20000.0, 141.4, 0.10, 5000.0, None, False),
        ("rigid_kp20k_ss01", None, 20000.0, 141.4, 0.01, 5000.0, None, False),
        ("hydro_kp20k_ss01", 1.0e8, 20000.0, 141.4, 0.01, 5000.0, None, False),
    ]
    npz_data = {}
    summary = {}
    keys = default_pick_place_keyframes()
    for name, kh, kp, kd, ss, elim, usd_path, rec_frames in configs:
        print(f"\n[Part A] Running {name} (kh={kh}, kp={kp:.0f}, ss={ss})...")
        res = run_rollout(
            kh=kh,
            keyframes=keys,
            kp_finger=kp,
            kd_finger=kd,
            slip_speed=ss,
            effort_limit_finger=elim,
            usd_path=usd_path,
            record_frames=rec_frames,
        )
        metrics = compute_hold_metrics(res, 3.25, 4.75)
        summary[name] = metrics
        print(
            f"  {name}: place_err={metrics['place_err_cm']:.3f} cm, "
            f"fn={metrics['fn_mean_N']:.3f}+-{metrics['fn_std_N']:.4f} N (chatter={metrics['chatter_pct']:.3f}%), "
            f"fz={metrics['fz_mean_N']:.4f}+-{metrics['fz_std_N']:.4f} N, "
            f"lift/mg={metrics['lift_ratio']:.3f}, counts={res['counts'].tolist()}, wall={metrics['wall_s']:.2f}s"
        )
        for k, v in res.items():
            if isinstance(v, np.ndarray):
                npz_data[f"{name}_{k}"] = v
    return npz_data, summary


def run_sweep(name: str, param_grid: np.ndarray, param_kind: str) -> tuple[dict, dict]:
    npz_data = {f"{name}_grid": param_grid}
    summary = {}
    z_target = float(CABLE_CENTER[2]) + 0.20

    for label, kh in (("rigid", None), ("hydro", 1.0e8)):
        fn_vals, fn_std_vals, fz_vals, z_vals, loss_vals, chatter_vals, unconv_vals = [], [], [], [], [], [], []
        print(f"\n[Part B - {name}] Sweeping {label} across {len(param_grid)} values (kp=20000, ss=0.01)...")
        for idx, p in enumerate(param_grid):
            if param_kind == "q_hold":
                keys, (h0, h1) = pinch_lift_keyframes(q_hold=float(p), dz=0.0)
            else:
                keys, (h0, h1) = pinch_lift_keyframes(q_hold=GRIP_HOLD, dz=float(p))
            res = run_rollout(
                kh=kh,
                keyframes=keys,
                kp_finger=20000.0,
                kd_finger=141.4,
                slip_speed=0.01,
                effort_limit_finger=5000.0,
                usd_path=None,
                record_frames=False,
            )
            t = res["t"]
            held = (t >= h0) & (t <= h1)
            fn_h = res["fn_mean"][held]
            fz_h = res["fz_lift"][held]
            zm_h = res["cable_mid_z"][held]
            servo_h = res["servo_force"][held]
            z_mean = float(np.mean(zm_h))
            loss = float((z_mean - z_target) ** 2)
            fn_vals.append(float(np.mean(fn_h)))
            fn_std_vals.append(float(np.std(fn_h)))
            fz_vals.append(float(np.mean(fz_h)))
            z_vals.append(z_mean)
            loss_vals.append(loss)
            chatter_vals.append(float(100.0 * np.std(fn_h) / max(abs(float(np.mean(servo_h))), 1e-8)))
            unconv_vals.append(int(res["counts"][0]))
            if (idx + 1) % 5 == 0 or idx == len(param_grid) - 1:
                print(
                    f"  [{idx+1}/{len(param_grid)}] p={p*1e3:.2f} mm: fn={fn_vals[-1]:.3f}+-{fn_std_vals[-1]:.3f} N, "
                    f"z={z_vals[-1]:.4f} m, unconv={unconv_vals[-1]}"
                )

        fn_arr = np.asarray(fn_vals, dtype=np.float64)
        fn_std_arr = np.asarray(fn_std_vals, dtype=np.float64)
        fz_arr = np.asarray(fz_vals, dtype=np.float64)
        z_arr = np.asarray(z_vals, dtype=np.float64)
        loss_arr = np.asarray(loss_vals, dtype=np.float64)
        ch_arr = np.asarray(chatter_vals, dtype=np.float64)
        unc_arr = np.asarray(unconv_vals, dtype=np.int32)

        scale = param_grid * 1e3  # mm
        st_fn = gradient_smoothness_stats(scale, fn_arr)
        st_z = gradient_smoothness_stats(scale, z_arr)
        st_loss = gradient_smoothness_stats(scale, loss_arr)

        prefix = f"{name}_{label}"
        npz_data[f"{prefix}_fn"] = fn_arr
        npz_data[f"{prefix}_fn_std"] = fn_std_arr
        npz_data[f"{prefix}_fz"] = fz_arr
        npz_data[f"{prefix}_zmid"] = z_arr
        npz_data[f"{prefix}_loss"] = loss_arr
        npz_data[f"{prefix}_chatter"] = ch_arr
        npz_data[f"{prefix}_unconv"] = unc_arr
        npz_data[f"{prefix}_dfn"] = st_fn["grad"]
        npz_data[f"{prefix}_dzmid"] = st_z["grad"]
        npz_data[f"{prefix}_dloss"] = st_loss["grad"]

        summary[label] = {
            "fn_grad_tv_N_per_mm": st_fn["grad_tv"],
            "fn_rms_d2_N_per_mm2": st_fn["rms_d2"],
            "fn_sign_flips": st_fn["sign_flips"],
            "fn_grad_std_diff": st_fn["grad_std_diff"],
            "zmid_grad_tv_m_per_mm": st_z["grad_tv"],
            "zmid_rms_d2": st_z["rms_d2"],
            "zmid_sign_flips": st_z["sign_flips"],
            "loss_grad_tv": st_loss["grad_tv"],
            "loss_rms_d2": st_loss["rms_d2"],
            "loss_sign_flips": st_loss["sign_flips"],
            "mean_hold_fn_std_N": float(np.mean(fn_std_arr)),
            "total_unconv_steps": int(np.sum(unc_arr)),
        }
    return npz_data, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("all", "part_a", "part_b"), default="all")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    npz_all: dict[str, np.ndarray] = {}
    summary: dict = {}

    if args.mode in ("all", "part_a"):
        npz_a, sum_a = run_part_a()
        npz_all.update(npz_a)
        summary["part_a"] = sum_a

    if args.mode in ("all", "part_b"):
        q_grid = np.linspace(0.0, 0.0048, 25)  # 0.0 to 4.8 mm step 0.20 mm
        npz_q, sum_q = run_sweep("qhold", q_grid, "q_hold")
        npz_all.update(npz_q)

        dz_grid = np.linspace(-0.0020, 0.0040, 25)  # -2.0 to +4.0 mm step 0.25 mm
        npz_dz, sum_dz = run_sweep("dz", dz_grid, "dz")
        npz_all.update(npz_dz)

        summary["part_b"] = {"q_hold": sum_q, "dz": sum_dz}

    out_prefix = "franka_ablation" if args.mode == "all" else f"franka_{args.mode}"
    npz_path = DATA_DIR / f"{out_prefix}.npz"
    json_path = DATA_DIR / f"{out_prefix}_summary.json" if args.mode != "all" else DATA_DIR / "franka_summary.json"
    np.savez_compressed(npz_path, **npz_all)
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {npz_path} and {json_path}")


if __name__ == "__main__":
    main()
