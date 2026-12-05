"""Render bright studio MuJoCo EGL keyframes for Experiment 1 (Franka FR3) and Experiment 2 (MIDAS Two Half-Hitches).

Outputs under final/data/renders/:
  - franka_k1.png .. franka_k4.png
  - midas_k1.png  .. midas_k6.png
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import collada
import mujoco
import newton
import newton.utils
import numpy as np
from newton.examples.multiphysics.example_franka_cable_ik_pick_place import CABLE_CENTER
from newton.solvers import SolverMuJoCo
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RENDERS_DIR = DATA_DIR / "renders"

sys.path.insert(0, str(ROOT.parent / "dismech-newton" / "examples"))
from utils import tactile  # noqa: E402
from utils.common import add_franka  # noqa: E402

PAXINI_DIR = ROOT.parent / "dismech-newton" / "examples" / "utils" / "paxini"

# Stepped steel bollard (pole + seating pedestal shoulder) & wall fairlead matching midas_half_hitch.py
POLE_POS = (0.0, 0.0, 0.180)
POLE_RADIUS = 0.026
POLE_HALF_LEN = 0.180
PEDESTAL_Z = 0.073
PEDESTAL_HALF_H = 0.073
PEDESTAL_RADIUS = 0.052
ROPE_RADIUS = 0.007
ROPE_Z0 = 0.155
ROPE_X0 = -0.520
Y_GRIP_OFFSET = POLE_RADIUS + 1.15 * ROPE_RADIUS


def _hex_rgba(hex_str: str, alpha: float = 1.0) -> list[float]:
    return [int(hex_str[i : i + 2], 16) / 255.0 for i in (1, 3, 5)] + [alpha]


def _mat_to_quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q.tolist()


def _add_scene_geom(
    scn: mujoco.MjvScene,
    gtype: int,
    size: np.ndarray | list[float],
    pos: np.ndarray | list[float],
    mat: np.ndarray,
    rgba: list[float],
    emission: float = 0.0,
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        gtype,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    g.emission = float(emission)
    scn.ngeom += 1


def _add_capsule_polyline(scn: mujoco.MjvScene, pts: np.ndarray, radius: float, rgba_fn) -> None:
    n_seg = len(pts) - 1
    for k in range(n_seg):
        if scn.ngeom >= scn.maxgeom:
            break
        g = scn.geoms[scn.ngeom]
        rgba = np.asarray(rgba_fn(k, n_seg), dtype=np.float32)
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, pts[k], pts[k + 1])
        scn.ngeom += 1


_FRANKA_DAE_CACHE: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}


def _load_dae_submeshes(dae_path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load triangulated (effect_id, vertices, faces) sub-meshes from a COLLADA file."""
    key = str(dae_path)
    if key in _FRANKA_DAE_CACHE:
        return _FRANKA_DAE_CACHE[key]

    dae = collada.Collada(key)
    submeshes: list[tuple[str, np.ndarray, np.ndarray]] = []
    for bg in dae.scene.objects("geometry"):
        for prim in bg.primitives():
            ts = prim.triangleset() if hasattr(prim, "triangleset") else prim
            if getattr(ts, "vertex", None) is None or len(ts) == 0:
                continue
            vi = np.asarray(ts.vertex_index, dtype=np.int32)
            tri_valid = (vi[:, 0] != vi[:, 1]) & (vi[:, 1] != vi[:, 2]) & (vi[:, 2] != vi[:, 0])
            vi = vi[tri_valid]
            if len(vi) == 0:
                continue
            uniq, inv = np.unique(vi.ravel(), return_inverse=True)
            v_used = np.asarray(ts.vertex, dtype=np.float64)[uniq]
            faces = inv.reshape(-1, 3).astype(np.int32)
            if len(v_used) < 4 or len(faces) == 0:
                continue
            eff_id = getattr(getattr(getattr(prim, "material", None), "effect", None), "id", "") or ""
            submeshes.append((eff_id, v_used, faces))

    _FRANKA_DAE_CACHE[key] = submeshes
    return submeshes


def _franka_material_name(link_key: str, eff_id: str) -> str:
    """Map COLLADA effect IDs to crisp multi-material studio shaders."""
    if link_key == "finger":
        return "franka_pad" if "Part__Feature_007" in eff_id else "franka_metal"
    if link_key == "hand":
        if "009" in eff_id or "001_008" in eff_id:
            return "franka_charcoal"
        if eff_id == "Part__Feature005_001_005-effect":
            return "franka_shell"
        return "franka_offwhite"
    if "color_64_64_64" in eff_id:
        return "franka_charcoal"
    if "color_0_0_0" in eff_id:
        return "franka_jet"
    if "color_192_192_192" in eff_id or "color_210_210_239" in eff_id:
        return "franka_metal"
    if "color_8_159_255" in eff_id or "color_0_174_255" in eff_id:
        return "franka_blue"
    if "color_255_66_6" in eff_id or "color_255_0_0" in eff_id:
        return "franka_red"
    if "color_128_255_128" in eff_id:
        return "franka_green"
    if "color_255_255_255" in eff_id:
        return "franka_white"
    return "franka_shell"


def _build_franka_studio_model(surface: float, use_hydro_color: bool = True) -> tuple[mujoco.MjModel, dict]:
    """Build pure-white studio Franka FR3 MJCF model with multi-material DAE visual CAD meshes."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    SolverMuJoCo.register_custom_attributes(builder)
    add_franka(builder, surface)
    model_ref = builder.finalize()
    sm_ref = SolverMuJoCo(model_ref, iterations=10)
    mjm_ref = sm_ref.mj_model

    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200
    spec.visual.headlight.active = 1
    spec.visual.headlight.ambient[:] = [0.28, 0.29, 0.31]
    spec.visual.headlight.diffuse[:] = [0.54, 0.55, 0.57]
    spec.visual.headlight.specular[:] = [0.22, 0.22, 0.22]

    # Pure-white studio skybox so horizon/corners are always #FFFFFF
    spec.add_texture(
        name="studio_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[1.0, 1.0, 1.0],
        rgb2=[1.0, 1.0, 1.0],
        width=256,
        height=256,
    )

    key_lt = spec.worldbody.add_light()
    key_lt.name = "key"
    key_lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    key_lt.pos = [1.2, 1.4, 2.2]
    key_lt.dir = [-0.4, -0.5, -0.8]
    key_lt.diffuse = [0.65, 0.65, 0.67]
    key_lt.specular = [0.35, 0.35, 0.35]
    key_lt.ambient = [0.0, 0.0, 0.0]
    key_lt.castshadow = False

    fill_lt = spec.worldbody.add_light()
    fill_lt.name = "fill"
    fill_lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill_lt.pos = [-1.0, -0.8, 1.5]
    fill_lt.dir = [0.5, 0.4, -0.7]
    fill_lt.diffuse = [0.34, 0.36, 0.39]
    fill_lt.specular = [0.18, 0.18, 0.18]
    fill_lt.ambient = [0.0, 0.0, 0.0]
    fill_lt.castshadow = False

    floor = spec.worldbody.add_geom()
    floor.name = "studio_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.pos = [0.0, 0.0, surface - 0.002]
    floor.size = [0.0, 0.0, 0.05]
    floor.rgba = [1.0, 1.0, 1.0, 1.0]
    floor.contype = 0
    floor.conaffinity = 0

    pad_rgba = [0.00, 0.47, 0.71, 1.0] if use_hydro_color else [0.84, 0.37, 0.00, 1.0]
    materials = {
        "franka_shell": ([0.90, 0.915, 0.935, 1.0], 0.30, 0.24, 0.0),
        "franka_white": ([0.95, 0.96, 0.975, 1.0], 0.30, 0.24, 0.0),
        "franka_offwhite": ([0.85, 0.875, 0.905, 1.0], 0.32, 0.26, 0.0),
        "franka_charcoal": ([0.20, 0.22, 0.25, 1.0], 0.36, 0.32, 0.0),
        "franka_jet": ([0.10, 0.11, 0.13, 1.0], 0.25, 0.22, 0.0),
        "franka_metal": ([0.74, 0.77, 0.81, 1.0], 0.58, 0.52, 0.0),
        "franka_blue": ([0.04, 0.56, 0.86, 1.0], 0.45, 0.38, 0.20),
        "franka_red": ([0.86, 0.18, 0.12, 1.0], 0.40, 0.32, 0.0),
        "franka_green": ([0.16, 0.78, 0.28, 1.0], 0.40, 0.32, 0.15),
        "franka_pad": (pad_rgba, 0.32, 0.36, 0.0),
    }
    for mname, (rgba, spec_v, shin_v, emis_v) in materials.items():
        mat = spec.add_material()
        mat.name = mname
        mat.rgba = rgba
        mat.specular = spec_v
        mat.shininess = shin_v
        mat.emission = emis_v

    asset_root = Path(newton.utils.download_asset("franka_emika_panda"))
    mesh_sources = {
        **{f"fr3_fr3_link{i}": (f"link{i}", asset_root / f"meshes/robot_arms/fr3/visual/link{i}.dae") for i in range(8)},
        "fr3_fr3_hand": ("hand", asset_root / "meshes/robot_ee/franka_hand_white/visual/hand.dae"),
        "fr3_fr3_leftfinger": ("finger", asset_root / "meshes/robot_ee/franka_hand_white/visual/finger.dae"),
        "fr3_fr3_rightfinger": ("finger", asset_root / "meshes/robot_ee/franka_hand_white/visual/finger.dae"),
    }

    # Register unique DAE sub-meshes once (reusing finger meshes on left & right fingers)
    added_meshes: dict[str, list[tuple[str, str]]] = {}
    for link_key, dae_path in {k: p for k, p in mesh_sources.values()}.items():
        entries: list[tuple[str, str]] = []
        for idx, (eff_id, verts, faces) in enumerate(_load_dae_submeshes(dae_path)):
            msh_name = f"{link_key}_sub{idx}"
            spec.add_mesh(
                name=msh_name,
                uservert=verts.ravel().tolist(),
                userface=faces.ravel().tolist(),
            )
            entries.append((msh_name, _franka_material_name(link_key, eff_id)))
        added_meshes[link_key] = entries

    # Replicate exact kinematic tree & joint order from SolverMuJoCo's parsed URDF
    spec_bodies: dict[int, object] = {0: spec.worldbody}
    for b_idx in range(1, mjm_ref.nbody):
        parent_id = int(mjm_ref.body_parentid[b_idx])
        parent_body = spec_bodies[parent_id]
        bname = mjm_ref.body(b_idx).name
        b = parent_body.add_body()
        b.name = bname
        b.pos = mjm_ref.body_pos[b_idx].tolist()
        b.quat = mjm_ref.body_quat[b_idx].tolist()
        b.explicitinertial = True
        b.mass = float(max(mjm_ref.body_mass[b_idx], 1.0e-3))
        b.inertia = np.maximum(mjm_ref.body_inertia[b_idx], 1.0e-6).tolist()
        b.ipos = mjm_ref.body_ipos[b_idx].tolist()
        b.iquat = mjm_ref.body_iquat[b_idx].tolist()
        spec_bodies[b_idx] = b

        if bname in mesh_sources:
            link_key, _ = mesh_sources[bname]
            for msh_name, mat_name in added_meshes[link_key]:
                g = b.add_geom()
                g.type = mujoco.mjtGeom.mjGEOM_MESH
                g.meshname = msh_name
                g.material = mat_name
                g.contype = 0
                g.conaffinity = 0

    for j_idx in range(mjm_ref.njnt):
        body_id = int(mjm_ref.jnt_bodyid[j_idx])
        b = spec_bodies[body_id]
        j = b.add_joint()
        j.name = mjm_ref.joint(j_idx).name
        j.type = int(mjm_ref.jnt_type[j_idx])
        j.axis = mjm_ref.jnt_axis[j_idx].tolist()
        j.pos = mjm_ref.jnt_pos[j_idx].tolist()

    mjm = spec.compile()
    assert mjm.nq == mjm_ref.nq, f"Expected {mjm_ref.nq} DOFs, compiled {mjm.nq}"
    mjm.vis.rgba.haze[:] = [1.0, 1.0, 1.0, 1.0]

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.27, 0.10, surface + 0.21]
    cam.distance = 1.12
    cam.azimuth = 128.0
    cam.elevation = -24.0

    ctx = {
        "cam": cam,
        "surface": surface,
    }
    return mjm, ctx


def _render_franka_frame(
    mjm: mujoco.MjModel,
    d: mujoco.MjData,
    renderer: mujoco.Renderer,
    ctx: dict,
    jq: np.ndarray,
    pts: np.ndarray,
    pad_rgba: list[float] | None = None,
) -> Image.Image:
    """Update Franka kinematics + pure-white studio tabletop/target/cable and return RGB image."""
    del pad_rgba
    d.qpos[: len(jq)] = jq
    mujoco.mj_kinematics(mjm, d)
    renderer.update_scene(d, camera=ctx["cam"])
    scn = renderer.scene
    scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
    for k in range(scn.ngeom):
        g = scn.geoms[k]
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.rgba[:] = [1.0, 1.0, 1.0, 1.0]
            g.emission = 1.0
    surface = ctx["surface"]
    R_eye = np.eye(3)
    _add_scene_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.044, 0.0005, 0.0], [float(CABLE_CENTER[0]), float(CABLE_CENTER[1]), surface + 0.0002], R_eye, [0.84, 0.87, 0.91, 1.0])
    _add_scene_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.056, 0.0006, 0.0], [0.40, 0.25, surface + 0.0004], R_eye, [0.00, 0.62, 0.45, 1.0])
    _add_scene_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.047, 0.0008, 0.0], [0.40, 0.25, surface + 0.0006], R_eye, [1.0, 1.0, 1.0, 1.0], emission=1.0)
    _add_capsule_polyline(
        scn,
        pts,
        0.0052,
        lambda k, n: [0.88 - 0.10 * (k / max(n - 1, 1)), 0.34, 0.10, 1.0],
    )
    return Image.fromarray(renderer.render())


def render_franka_keyframes(width: int = 960, height: int = 720) -> list[Path]:
    """Render 4 studio keyframes of Franka FR3 hydroelastic cable pick-and-place."""
    npz = np.load(DATA_DIR / "franka_ablation.npz", allow_pickle=False)
    t_arr, pq_arr, jq_arr = npz["hydro_1e8_t"], npz["hydro_1e8_particle_q"], npz["hydro_1e8_joint_q"]
    surface = float(CABLE_CENTER[2]) - 0.005
    mjm, ctx = _build_franka_studio_model(surface, use_hydro_color=True)
    d = mujoco.MjData(mjm)
    renderer = mujoco.Renderer(mjm, height=height, width=width)
    out_paths: list[Path] = []
    for idx, ts in enumerate((0.80, 2.20, 4.00, 5.40), start=1):
        fi = int(np.argmin(np.abs(t_arr - ts)))
        img = _render_franka_frame(mjm, d, renderer, ctx, jq_arr[fi], pq_arr[fi], [0.00, 0.47, 0.71, 1.0])
        out_p = RENDERS_DIR / f"franka_k{idx}.png"
        img.save(out_p)
        out_paths.append(out_p)
        print(f"Rendered {out_p} (t={float(t_arr[fi]):.2f}s)")
    renderer.close()
    return out_paths


def render_franka_gif(stride: int = 3) -> Path:
    """Render web-safe (<1.9 MB) side-by-side Franka Hydroelastic vs. Rigid comparison GIF."""
    npz = np.load(DATA_DIR / "franka_ablation.npz", allow_pickle=False)
    t_h, pq_h, jq_h, fn_h = npz["hydro_1e8_t"], npz["hydro_1e8_particle_q"], npz["hydro_1e8_joint_q"], npz["hydro_1e8_fn_mean"]
    t_r, pq_r, jq_r, fn_r = npz["rigid_t"], npz["rigid_particle_q"], npz["rigid_joint_q"], npz["rigid_fn_mean"]
    surface = float(CABLE_CENTER[2]) - 0.005

    m_h, ctx_h = _build_franka_studio_model(surface, use_hydro_color=True)
    m_r, ctx_r = _build_franka_studio_model(surface, use_hydro_color=False)
    d_h, d_r = mujoco.MjData(m_h), mujoco.MjData(m_r)
    r_h = mujoco.Renderer(m_h, height=360, width=480)
    r_r = mujoco.Renderer(m_r, height=360, width=480)

    indices = list(range(0, len(t_h), stride))
    if indices[-1] != len(t_h) - 1:
        indices.append(len(t_h) - 1)
    dt_frame = float(np.median(np.diff(t_h)))
    frame_ms = max(25, int(round(1e3 * dt_frame * stride)))
    durations = [frame_ms] * len(indices)
    durations[-1] = 1000
    font = _hud_font(11)

    frames: list[Image.Image] = []
    for fi in indices:
        im_l = _render_franka_frame(m_h, d_h, r_h, ctx_h, jq_h[fi], pq_h[fi], [0.00, 0.47, 0.71, 1.0])
        dr_l = ImageDraw.Draw(im_l)
        dr_l.rectangle([0, 0, 480, 24], fill=(15, 23, 42))
        dr_l.rectangle([0, 0, 5, 24], fill=(2, 132, 199))
        dr_l.text((10, 5), f"HYDROELASTIC | t={float(t_h[fi]):.2f}s | Fn={float(fn_h[fi]):.2f}N", fill=(248, 250, 252), font=font)

        fi_r = min(fi, len(t_r) - 1)
        im_r = _render_franka_frame(m_r, d_r, r_r, ctx_r, jq_r[fi_r], pq_r[fi_r], [0.84, 0.37, 0.00, 1.0])
        dr_r = ImageDraw.Draw(im_r)
        dr_r.rectangle([0, 0, 480, 24], fill=(15, 23, 42))
        dr_r.rectangle([0, 0, 5, 24], fill=(194, 65, 12))
        dr_r.text((10, 5), f"RIGID BARRIER | t={float(t_r[fi_r]):.2f}s | Fn={float(fn_r[fi_r]):.2f}N", fill=(248, 250, 252), font=font)

        combo = Image.new("RGB", (960, 360))
        combo.paste(im_l, (0, 0))
        combo.paste(im_r, (480, 0))
        ImageDraw.Draw(combo).rectangle([479, 0, 480, 360], fill=(148, 163, 184))
        frames.append(combo)

    r_h.close()
    r_r.close()
    out_p = RENDERS_DIR / "franka_hydro_vs_rigid.gif"
    sz = _save_web_gif(frames, out_p, durations, colors=128)
    if sz >= 1_900_000 and stride < 5:
        return render_franka_gif(stride=stride + 1)
    assert sz < 1_900_000, f"Franka GIF exceeds 1.9 MB cap: {sz}"
    return out_p


def _build_midas_studio_model() -> tuple[mujoco.MjModel, dict[str, int]]:
    """Build bright-studio MuJoCo model of MIDAS + PaXini fingertip meshes + pole + workbench."""
    from experimental.midas_axial import hand_xml  # noqa: E402

    spec = mujoco.MjSpec.from_file(str(hand_xml()))
    spec.option.gravity = [0, 0, -9.81]
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200

    # Pure-white studio skybox
    spec.add_texture(
        name="studio_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[1.0, 1.0, 1.0],
        rgb2=[1.0, 1.0, 1.0],
        width=256,
        height=256,
    )

    wb = spec.worldbody
    wb.add_light(pos=[0.35, -0.75, 0.75], dir=[-0.2, 0.65, -0.55], diffuse=[0.88, 0.88, 0.88], ambient=[0.42, 0.42, 0.44])
    wb.add_light(pos=[-0.60, 0.55, 0.50], dir=[0.45, -0.45, -0.35], diffuse=[0.55, 0.58, 0.62], ambient=[0.18, 0.18, 0.18])

    # Stepped brushed-steel bollard (pole + pedestal shoulder + base flange) & wall-mounted fairlead
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=list(POLE_POS),
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[POLE_RADIUS, POLE_HALF_LEN, 0.0],
        rgba=[0.32, 0.39, 0.49, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, PEDESTAL_Z],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[PEDESTAL_RADIUS, PEDESTAL_HALF_H, 0.0],
        rgba=[0.24, 0.31, 0.42, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.143],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[0.0535, 0.002, 0.0],
        rgba=[0.14, 0.19, 0.28, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.008],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[0.064, 0.008, 0.0],
        rgba=[0.16, 0.22, 0.31, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.08, 0.0, -0.005],
        size=[0.88, 0.72, 0.005],
        rgba=[1.0, 1.0, 1.0, 1.0],
    )
    # Pure-white architectural bulkhead + wall plate + horizontal fairlead (zero geometry under rope)
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.575, 0.0, 0.210],
        size=[0.015, 0.680, 0.210],
        rgba=[1.0, 1.0, 1.0, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.556, -Y_GRIP_OFFSET, ROPE_Z0],
        size=[0.005, 0.032, 0.032],
        rgba=[0.20, 0.26, 0.36, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[-0.538, -Y_GRIP_OFFSET, ROPE_Z0],
        quat=[0.7071068, 0.0, 0.7071068, 0.0],
        size=[0.011, 0.020, 0.0],
        rgba=[0.28, 0.34, 0.44, 1.0],
    )
    wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[-0.520, -Y_GRIP_OFFSET, ROPE_Z0],
        quat=[0.7071068, 0.0, 0.7071068, 0.0],
        size=[0.015, 0.004, 0.0],
        rgba=[0.14, 0.19, 0.28, 1.0],
    )

    # 4-DOF palm slide + yaw joints
    base_body = wb.bodies[0]
    for nm, tp, ax_vec in (
        ("slide_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
        ("slide_y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
        ("slide_z", mujoco.mjtJoint.mjJNT_SLIDE, [0, 0, 1]),
        ("yaw_z", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1]),
    ):
        base_body.add_joint(name=nm, type=tp, axis=ax_vec)

    # Attach real PaXini tactile meshes onto DIP bodies & hide raw MJCF fingertip capsules
    mount = json.loads((PAXINI_DIR / "mount" / "mount.json").read_text())
    backs = json.loads((PAXINI_DIR / "mount" / "dorsal.json").read_text())
    hide_names = set(tactile.CAPSULES.values())
    for g in spec.geoms:
        if g.group == 2 or g.name in hide_names:
            g.rgba = [0.0, 0.0, 0.0, 0.0]

    loaded_meshes = set()
    for link in tactile.CAPSULES:
        info = mount[link]
        sname = info["sensor"]
        if sname not in loaded_meshes:
            mesh_npz = np.load(PAXINI_DIR / f"{sname}_mesh.npz")
            spec.add_mesh(
                name=f"paxini_{sname}",
                uservert=(mesh_npz["vertices"] * 1.0e-3).astype(np.float32).ravel().tolist(),
                userface=mesh_npz["faces"].astype(np.int32).ravel().tolist(),
            )
            loaded_meshes.add(sname)

    def _visit_bodies(body):
        if body.name in tactile.CAPSULES:
            info = mount[body.name]
            body.add_geom(
                name=f"{body.name}_paxini_vis",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"paxini_{info['sensor']}",
                pos=list(info["t"]),
                quat=_mat_to_quat(np.asarray(info["R"], dtype=np.float64)),
                rgba=_hex_rgba(tactile.COLORS[body.name], 1.0),
            )
            bk = backs[body.name]
            body.add_geom(
                name=f"{body.name}_back_vis",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=list(bk["pos"]),
                quat=list(bk["quat"]),
                size=[bk["radius"], bk["half"], 0.0],
                rgba=[0.24, 0.27, 0.32, 1.0],
            )
        for child in body.bodies:
            _visit_bodies(child)

    _visit_bodies(base_body)

    m = spec.compile()
    if m.tex_data.size:
        m.tex_data[:] = 255
    qidx = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)}
    return m, qidx


def _rope_color(k: int, n_seg: int) -> list[float]:
    """Color rope smoothly by functional role: standing=amber, double-wrap turns=coral, tail=teal-cyan."""
    u = k / max(n_seg - 1, 1)
    # Smooth piecewise palette with gentle 4% cosine transitions
    amber = np.array([0.88, 0.56, 0.12, 1.0])
    coral = np.array([0.86 - 0.08 * np.clip((u - 0.24) / 0.54, 0.0, 1.0), 0.26 + 0.10 * np.sin(np.pi * np.clip((u - 0.24) / 0.54, 0.0, 1.0)), 0.12 + 0.14 * np.clip((u - 0.24) / 0.54, 0.0, 1.0), 1.0])
    teal = np.array([0.06, 0.48 + 0.12 * np.clip((u - 0.78) / 0.22, 0.0, 1.0), 0.74 + 0.10 * np.clip((u - 0.78) / 0.22, 0.0, 1.0), 1.0])
    if u < 0.22:
        return amber.tolist()
    if u < 0.26:
        w = 0.5 - 0.5 * np.cos(np.pi * (u - 0.22) / 0.04)
        return ((1.0 - w) * amber + w * coral).tolist()
    if u < 0.76:
        return coral.tolist()
    if u < 0.80:
        w = 0.5 - 0.5 * np.cos(np.pi * (u - 0.76) / 0.04)
        return ((1.0 - w) * coral + w * teal).tolist()
    return teal.tolist()


def _render_midas_panel(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    qidx: dict[str, int],
    renderer: mujoco.Renderer,
    cam: mujoco.MjvCamera,
    q_labels: list[str],
    q_starts: np.ndarray,
    jq: np.ndarray,
    pts: np.ndarray,
) -> Image.Image:
    """Update MuJoCo kinematics + rope capsules and render one studio RGB frame."""
    d.qpos[qidx["slide_x"]] = float(jq[0])
    d.qpos[qidx["slide_y"]] = float(jq[1])
    d.qpos[qidx["slide_z"]] = float(jq[2])
    d.qpos[qidx["yaw_z"]] = float(jq[3])
    for lbl, qs in zip(q_labels, q_starts):
        if lbl in qidx and qs < len(jq):
            d.qpos[qidx[lbl]] = float(jq[int(qs)])
    mujoco.mj_kinematics(m, d)
    renderer.update_scene(d, camera=cam)
    _add_capsule_polyline(renderer.scene, pts, ROPE_RADIUS, _rope_color)
    return Image.fromarray(renderer.render())


def _hud_font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _midas_stage(t_val: float) -> str:
    if t_val < 0.40:
        return "Cradle Engage"
    if t_val < 3.40:
        return "Circle 1 Slide"
    if t_val < 6.40:
        return "Circle 2 Slide"
    if t_val < 6.75:
        return "Flatten & Flex"
    if t_val < 7.50:
        return "Flat Clinch"
    if t_val < 8.15:
        return "Capstan Hold"
    return "Pull-Out Release"


def render_midas_keyframes(width: int = 1600, height: int = 1200) -> list[Path]:
    """Render 6 studio keyframes (5 hydro trajectory stages + 1 rigid ablation frame) for Experiment 2."""
    npz = np.load(DATA_DIR / "midas_knot.npz", allow_pickle=False)
    t_h, pq_h, jq_h = npz["hydro_t"], npz["hydro_particle_q"], npz["hydro_joint_q"]
    t_r, pq_r, jq_r = npz["rigid_t"], npz["rigid_particle_q"], npz["rigid_joint_q"]
    touch_sum_h = npz["hydro_touch"].sum(axis=1)
    q_labels = [str(s).split("/")[-1] for s in npz["hydro_joint_labels"]]
    q_starts = npz["hydro_joint_q_start"]

    after_pull = np.flatnonzero((t_h > 8.15) & (touch_sum_h < 0.1))
    t_pullout = float(min(float(t_h[int(after_pull[0])]) + 0.06, float(t_h[-1]))) if len(after_pull) else float(t_h[-1])

    m, qidx = _build_midas_studio_model()
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=height, width=width)

    def _cam(lookat, dist, az, el):
        c = mujoco.MjvCamera()
        c.lookat[:] = lookat
        c.distance = dist
        c.azimuth = az
        c.elevation = el
        return c

    cam_k1 = _cam([0.02, 0.0, 0.155], 1.26, 114.0, -26.0)
    cam_k2 = _cam([-0.02, 0.0, 0.165], 0.96, 116.0, -27.0)
    cam_k3 = _cam([0.02, 0.0, 0.170], 0.68, 122.0, -26.0)
    cam_k4 = _cam([-0.01, 0.0, 0.162], 0.56, 126.0, -24.0)
    cam_k5 = _cam([0.12, 0.0, 0.162], 0.68, 116.0, -25.0)
    cam_k6 = _cam([0.02, 0.0, 0.162], 0.58, 122.0, -25.0)

    specs = [
        ("hydro", 0.25, cam_k1, "midas_k1.png"),
        ("hydro", 3.40, cam_k2, "midas_k2.png"),
        ("hydro", 6.40, cam_k3, "midas_k3.png"),
        ("hydro", 7.95, cam_k4, "midas_k4.png"),
        ("hydro", t_pullout, cam_k5, "midas_k5.png"),
        ("rigid", float(min(8.40, float(t_r[-1]))), cam_k6, "midas_k6.png"),
    ]
    out_paths: list[Path] = []
    for mode, ts, cam, fname in specs:
        t_arr = t_h if mode == "hydro" else t_r
        pq_arr = pq_h if mode == "hydro" else pq_r
        jq_arr = jq_h if mode == "hydro" else jq_r
        fi = int(np.argmin(np.abs(t_arr - ts)))
        img = _render_midas_panel(m, d, qidx, renderer, cam, q_labels, q_starts, jq_arr[fi], pq_arr[fi])
        out_p = RENDERS_DIR / fname
        img.save(out_p)
        out_paths.append(out_p)
        print(f"Rendered {out_p} ({mode} t={float(t_arr[fi]):.2f}s)")

    renderer.close()
    return out_paths


def _taxel_rgb(val: float, vmax: float = 2.0) -> tuple[int, int, int]:
    """Map taxel normal force [N] to high-contrast light-slate -> cyan -> cobalt -> crimson."""
    if val <= 0.03:
        return (235, 240, 246)
    u = float(np.clip(val / vmax, 0.0, 1.0))
    if u < 0.35:
        a = u / 0.35
        return (int(56 + (2 - 56) * a), int(189 + (132 - 189) * a), int(248 + (199 - 248) * a))
    if u < 0.72:
        a = (u - 0.35) / 0.37
        return (int(2 + (245 - 2) * a), int(132 + (158 - 132) * a), int(199 + (11 - 199) * a))
    a = (u - 0.72) / 0.28
    return (int(245 + (220 - 245) * a), int(158 + (38 - 158) * a), int(11 + (38 - 11) * a))


def _draw_taxel_inset(
    im: Image.Image,
    taxel_pos_mm: np.ndarray,
    taxel_start: np.ndarray,
    taxel_vals: np.ndarray,
    f_touch: np.ndarray,
) -> None:
    """Composite a live 283-taxel PaXini tactile corner readout onto the bottom-left of a 640x480 frame."""
    dr = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 10, 308, 220, 473
    dr.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(252, 254, 255), outline=(148, 163, 184), width=2)
    f_hdr = _hud_font(11)
    f_sm = _hud_font(9)
    dr.text((x0 + 9, y0 + 5), "PaXini Taxels", fill=(27, 54, 93), font=f_hdr)
    dr.text((x0 + 132, y0 + 5), f"Sum={float(f_touch.sum()):4.1f}N", fill=(0, 119, 182), font=f_hdr)
    dr.line([(x0 + 8, y0 + 21), (x1 - 8, y0 + 21)], fill=(203, 213, 225), width=1)

    sensor_cols = ((57, 135, 229), (56, 173, 122), (168, 50, 101), (201, 133, 0))
    lbls = ("Idx", "Mid", "Rng", "Thm")
    dxs = (-24.0, 0.0, 24.0, 0.0)
    dys = (36.0, 36.0, 36.0, 0.0)
    px0, py0, scale = 96.0, 442.0, 1.65

    for k in range(4):
        a, b = int(taxel_start[k]), int(taxel_start[k + 1])
        pts = taxel_pos_mm[a:b]
        vals = taxel_vals[a:b]
        ec = sensor_cols[k]
        if k < 3:
            lx = int(round(px0 + dxs[k] * scale)) - 8
            dr.text((lx, y0 + 24), lbls[k], fill=ec, font=f_sm)
        else:
            dr.text((x0 + 24, y0 + 114), "Thm", fill=ec, font=f_sm)
        for p, v in zip(pts, vals):
            cx = int(round(px0 + (float(p[0]) + dxs[k]) * scale))
            cy = int(round(py0 - (float(p[1]) + dys[k]) * scale))
            fc = _taxel_rgb(float(v), vmax=2.0)
            rad = 2.4 if float(v) > 0.05 else 1.8
            dr.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=fc, outline=ec if float(v) <= 0.05 else (15, 23, 42))

    # Mini vertical scale bar (0 -> 2N)
    bx0, by0, bx1, by1 = 180, 349, 188, 443
    for yy in range(by0, by1):
        u = 1.0 - (yy - by0) / max(by1 - by0 - 1, 1)
        dr.line([(bx0, yy), (bx1, yy)], fill=_taxel_rgb(2.0 * u, vmax=2.0), width=1)
    dr.rectangle([bx0, by0, bx1, by1], outline=(100, 116, 139), width=1)
    dr.text((bx1 + 3, by0 - 2), "2N", fill=(51, 65, 85), font=f_sm)
    dr.text((bx1 + 3, by1 - 8), "0N", fill=(51, 65, 85), font=f_sm)
    dr.text(
        (x0 + 9, y1 - 16),
        f"I:{f_touch[0]:4.1f} M:{f_touch[1]:4.1f} R:{f_touch[2]:4.1f} T:{f_touch[3]:3.1f}",
        fill=(30, 41, 59),
        font=f_sm,
    )


def _save_web_gif(rgb_frames: list[Image.Image], out_path: Path, durations: list[int], colors: int = 128) -> int:
    """Quantize RGB frames against one shared non-dithered palette for crisp, compact LZW GIF export."""
    w, h = rgb_frames[0].size
    sample_idx = sorted({0, len(rgb_frames) // 2, len(rgb_frames) - 1})
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for k, si in enumerate(sample_idx):
        strip.paste(rgb_frames[si], (0, k * h))
    master_pal = strip.quantize(colors=colors)
    q_frames = [fr.quantize(palette=master_pal, dither=0) for fr in rgb_frames]
    q_frames[0].save(
        out_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_bytes = out_path.stat().st_size
    print(f"Saved {out_path} ({len(q_frames)} frames, {size_bytes / (1024 * 1024):.2f} MiB, {size_bytes} bytes)")
    return size_bytes


def _encode_ffmpeg_videos(rgb_frames: list[Image.Image], fps: float, stem: Path) -> None:
    """Encode exact-cadence looping MP4 (H.264) and WebM (VP9) videos from PNG frames."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Warning: ffmpeg not found, skipping MP4/WebM export")
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for i, fr in enumerate(rgb_frames):
            fr.save(tmp / f"f_{i:04d}.png")
        pat = str(tmp / "f_%04d.png")
        mp4_path = stem.with_suffix(".mp4")
        webm_path = stem.with_suffix(".webm")
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-framerate",
                f"{fps:.6f}",
                "-i",
                pat,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-framerate",
                f"{fps:.6f}",
                "-i",
                pat,
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "30",
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
                str(webm_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Saved {mp4_path} ({mp4_path.stat().st_size} B) and {webm_path} ({webm_path.stat().st_size} B)")


def render_slide1_previews(width: int = 960, height: int = 540) -> list[Path]:
    """Render clean, identically sized (960x540) Slide 1 preview PNGs without HUD bars or tags."""
    out_paths: list[Path] = []

    # 1) Franka FR3 mid-carry frame
    fr_npz = np.load(DATA_DIR / "franka_ablation.npz", allow_pickle=False)
    t_f, pq_f, jq_f = fr_npz["hydro_1e8_t"], fr_npz["hydro_1e8_particle_q"], fr_npz["hydro_1e8_joint_q"]
    surface = float(CABLE_CENTER[2]) - 0.005
    m_f, ctx_f = _build_franka_studio_model(surface, use_hydro_color=True)
    ctx_f["cam"].lookat[:] = [0.25, 0.10, surface + 0.24]
    ctx_f["cam"].distance = 1.32
    ctx_f["cam"].azimuth = 128.0
    ctx_f["cam"].elevation = -24.0
    d_f = mujoco.MjData(m_f)
    r_f = mujoco.Renderer(m_f, height=height, width=width)
    fi_f = int(np.argmin(np.abs(t_f - 3.60)))
    im_f = _render_franka_frame(m_f, d_f, r_f, ctx_f, jq_f[fi_f], pq_f[fi_f], [0.00, 0.47, 0.71, 1.0])
    r_f.close()
    p_f = RENDERS_DIR / "slide1_franka.png"
    im_f.save(p_f)
    out_paths.append(p_f)
    print(f"Rendered {p_f} ({im_f.size[0]}x{im_f.size[1]})")

    # 2) MIDAS 720 flat-wrap hold frame
    mi_npz = np.load(DATA_DIR / "midas_knot.npz", allow_pickle=False)
    t_m, pq_m, jq_m = mi_npz["hydro_t"], mi_npz["hydro_particle_q"], mi_npz["hydro_joint_q"]
    q_labels = [str(s).split("/")[-1] for s in mi_npz["hydro_joint_labels"]]
    q_starts = mi_npz["hydro_joint_q_start"]
    m_m, qidx_m = _build_midas_studio_model()
    d_m = mujoco.MjData(m_m)
    r_m = mujoco.Renderer(m_m, height=height, width=width)
    cam_m = mujoco.MjvCamera()
    cam_m.lookat[:] = [0.00, 0.0, 0.160]
    cam_m.distance = 0.64
    cam_m.azimuth = 124.0
    cam_m.elevation = -24.0
    fi_m = int(np.argmin(np.abs(t_m - 7.95)))
    im_m = _render_midas_panel(m_m, d_m, qidx_m, r_m, cam_m, q_labels, q_starts, jq_m[fi_m], pq_m[fi_m])
    r_m.close()
    p_m = RENDERS_DIR / "slide1_midas.png"
    im_m.save(p_m)
    out_paths.append(p_m)
    print(f"Rendered {p_m} ({im_m.size[0]}x{im_m.size[1]})")
    return out_paths


def render_midas_gifs(stride: int = 3) -> list[Path]:
    """Render web-safe (<1.9 MB) real-time MIDAS GIFs (with 283-taxel corner readout) & synced MP4/WebM."""
    npz = np.load(DATA_DIR / "midas_knot.npz", allow_pickle=False)
    t_h, pq_h, jq_h = npz["hydro_t"], npz["hydro_particle_q"], npz["hydro_joint_q"]
    w_h, touch_h, ts_h = npz["hydro_wrap_deg"], npz["hydro_touch"], npz["hydro_T_stand"]
    t_r, pq_r, jq_r = npz["rigid_t"], npz["rigid_particle_q"], npz["rigid_joint_q"]
    w_r, touch_r, ts_r = npz["rigid_wrap_deg"], npz["rigid_touch"], npz["rigid_T_stand"]
    q_labels = [str(s).split("/")[-1] for s in npz["hydro_joint_labels"]]
    q_starts = npz["hydro_joint_q_start"]
    taxel_pos_mm = npz["hydro_taxel_pos"] * 1.0e3
    taxel_start = npz["hydro_taxel_start"]
    taxels_h = npz["hydro_taxels"] if "hydro_taxels" in npz.files else np.zeros((len(t_h), len(taxel_pos_mm)), dtype=np.float32)

    indices = list(range(0, len(t_h), stride))
    frame_ms = max(20, int(round(1e3 * stride / 60.0 / 10.0)) * 10)  # exact browser 10ms cadence (50ms @ stride=3)
    durations = [frame_ms] * len(indices)

    m, qidx = _build_midas_studio_model()
    d = mujoco.MjData(m)
    r_solo = mujoco.Renderer(m, height=480, width=640)
    r_cmp = mujoco.Renderer(m, height=360, width=480)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.00, 0.0, 0.155]
    cam.distance = 1.28
    cam.azimuth = 114.0
    cam.elevation = -26.0

    font_solo = _hud_font(12)
    font_cmp = _hud_font(11)

    solo_rgb: list[Image.Image] = []
    cmp_rgb: list[Image.Image] = []

    for fi in indices:
        tv = float(t_h[fi])
        st = _midas_stage(tv)
        fh = touch_h[fi]

        im_s = _render_midas_panel(m, d, qidx, r_solo, cam, q_labels, q_starts, jq_h[fi], pq_h[fi])
        dr_s = ImageDraw.Draw(im_s)
        dr_s.rectangle([0, 0, 640, 28], fill=(15, 23, 42))
        dr_s.rectangle([0, 0, 6, 28], fill=(2, 132, 199))
        dr_s.text(
            (12, 6),
            f"Hydro MIDAS | t={tv:.2f}s ({st}) | {w_h[fi]:.0f}° | F={fh.sum():.1f}N [{fh[0]:.0f}/{fh[1]:.0f}/{fh[2]:.0f}] | Ts={ts_h[fi]:.0f}N",
            fill=(248, 250, 252),
            font=font_solo,
        )
        _draw_taxel_inset(im_s, taxel_pos_mm, taxel_start, taxels_h[fi], fh)
        solo_rgb.append(im_s)

        im_l = _render_midas_panel(m, d, qidx, r_cmp, cam, q_labels, q_starts, jq_h[fi], pq_h[fi])
        dr_l = ImageDraw.Draw(im_l)
        dr_l.rectangle([0, 0, 480, 24], fill=(15, 23, 42))
        dr_l.rectangle([0, 0, 5, 24], fill=(2, 132, 199))
        dr_l.text(
            (10, 5),
            f"HYDRO | t={tv:.2f}s | {w_h[fi]:.0f}° | F={fh.sum():.1f}N [{fh[0]:.0f}/{fh[1]:.0f}/{fh[2]:.0f}] | Ts={ts_h[fi]:.0f}N",
            fill=(248, 250, 252),
            font=font_cmp,
        )

        fi_r = min(fi, len(t_r) - 1)
        fr = touch_r[fi_r]
        im_r = _render_midas_panel(m, d, qidx, r_cmp, cam, q_labels, q_starts, jq_r[fi_r], pq_r[fi_r])
        dr_r = ImageDraw.Draw(im_r)
        dr_r.rectangle([0, 0, 480, 24], fill=(15, 23, 42))
        dr_r.rectangle([0, 0, 5, 24], fill=(194, 65, 12))
        dr_r.text(
            (10, 5),
            f"RIGID | t={float(t_r[fi_r]):.2f}s | {w_r[fi_r]:.0f}° | F={fr.sum():.1f}N [{fr[0]:.0f}/{fr[1]:.0f}/{fr[2]:.0f}] | Ts={ts_r[fi_r]:.0f}N",
            fill=(248, 250, 252),
            font=font_cmp,
        )

        combo = Image.new("RGB", (960, 360))
        combo.paste(im_l, (0, 0))
        combo.paste(im_r, (480, 0))
        ImageDraw.Draw(combo).rectangle([479, 0, 480, 360], fill=(148, 163, 184))
        cmp_rgb.append(combo)

    r_solo.close()
    r_cmp.close()

    solo_path = RENDERS_DIR / "midas_double_wrap.gif"
    cmp_path = RENDERS_DIR / "midas_hydro_vs_rigid.gif"
    sz1 = _save_web_gif(solo_rgb, solo_path, durations, colors=128)
    sz2 = _save_web_gif(cmp_rgb, cmp_path, durations, colors=128)
    if (sz1 >= 1_900_000 or sz2 >= 1_900_000) and stride < 5:
        return render_midas_gifs(stride=stride + 1)
    assert sz1 < 1_900_000 and sz2 < 1_900_000, f"GIF exceeds 1.9 MB cap: {sz1}, {sz2}"

    fps_exact = 1000.0 / float(frame_ms)
    _encode_ffmpeg_videos(solo_rgb, fps_exact, solo_path)
    meta = {
        "stride": stride,
        "frame_ms": frame_ms,
        "n_frames": len(indices),
        "total_ms": frame_ms * len(indices),
        "sim_duration_s": float(t_h[-1]),
    }
    (RENDERS_DIR / "midas_gif_meta.json").write_text(json.dumps(meta, indent=2))
    return [solo_path, cmp_path]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("all", "franka", "midas", "gif", "franka_gif", "slide1"), default="all")
    args = parser.parse_args()
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "franka"):
        render_franka_keyframes()
    if args.only in ("all", "franka_gif"):
        render_franka_gif()
    if args.only in ("all", "midas"):
        render_midas_keyframes()
    if args.only in ("all", "gif"):
        render_midas_gifs()
    if args.only in ("all", "slide1"):
        render_slide1_previews()


if __name__ == "__main__":
    main()
