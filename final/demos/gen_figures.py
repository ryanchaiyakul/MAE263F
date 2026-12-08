"""Generate publication figures (vector PDF + 300-DPI PNG) and presentation visuals under final/figs/.

Figures:
  1. fig1_method_overview.(pdf|png)
  2. fig2_franka_keyframes.(pdf|png)
  3. fig3_franka_ablation.(pdf|png)
  4. fig4_midas_knot_keyframes.(pdf|png)
  5. fig5_midas_metrics.(pdf|png)
  6. slide3_contact_cross_section.png
  7. slide4_franka_chatter.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RENDERS_DIR = DATA_DIR / "renders"
FIGS_DIR = ROOT / "figs"

# Unified academic & presentation color palette
NAVY = "#1B365D"
HYDRO = "#0077B6"
HYDRO_LIGHT = "#DDF3FA"
TEAL = "#009E73"
RIGID = "#D55E00"
RIGID_LIGHT = "#FDE8DF"
AMBER = "#C98500"
CRIMSON = "#A83265"
BLUE_IDX = "#3987E5"
SLATE = "#4A5568"
BORDER = "#CBD5E1"
BG_SOFT = "#F8FAFC"

plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.edgecolor": "#1E293B",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        out = FIGS_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    pdf_kb = (FIGS_DIR / f"{stem}.pdf").stat().st_size / 1024.0
    print(f"Saved {FIGS_DIR / stem}.{{pdf,svg,png}} ({pdf_kb:.1f} KB)")


def _box(ax, x, y, w, h, fc="#FFFFFF", ec=NAVY, lw=1.1, r=0.025, zorder=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


# ---------------------------------------------------------------------------
# Figure 1: Method Overview (Slide 2 R-S-R + Slide 3 Cross-Section Contrast)
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig = plt.figure(figsize=(7.16, 3.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.14, 0.96], wspace=0.10)

    # ---- Panel (a): 3-Step R-S-R Predictor-Corrector Coupling (matching Slide 2) ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) R-S-R Predictor-Corrector Step ($\\Delta t$)", pad=6, loc="left", color=NAVY, fontsize=9.0)

    _box(ax, 0.01, 0.02, 0.98, 0.95, fc=BG_SOFT, ec=BORDER, lw=0.9, r=0.025, zorder=1)

    # 1. Rigid Predictor R (top-left)
    _box(ax, 0.035, 0.69, 0.44, 0.24, fc="#FFFFFF", ec=NAVY, lw=1.2, r=0.02, zorder=3)
    ax.text(0.255, 0.875, r"1. Rigid Predictor $R$ ($\Delta t$)", ha="center", va="center", fontweight="bold", color=NAVY, fontsize=7.3)
    ax.text(
        0.255,
        0.795,
        r"MuJoCo servos (lagged $F^{n-1}$)",
        ha="center",
        va="center",
        color=SLATE,
        fontsize=6.0,
    )
    ax.text(
        0.255,
        0.730,
        r"Predicted pose $\mathbf{z}_{\mathrm{pred}}$",
        ha="center",
        va="center",
        color=HYDRO,
        fontweight="bold",
        fontsize=6.4,
    )

    # 3. Rigid Corrector R (top-right)
    _box(ax, 0.525, 0.69, 0.44, 0.24, fc="#FFFFFF", ec=NAVY, lw=1.2, r=0.02, zorder=3)
    ax.text(0.745, 0.875, r"3. Rigid Corrector $R$ ($\Delta t$)", ha="center", va="center", fontweight="bold", color=NAVY, fontsize=7.3)
    ax.text(
        0.745,
        0.795,
        r"Re-solve MuJoCo with $F^n$",
        ha="center",
        va="center",
        color=SLATE,
        fontsize=6.0,
    )
    ax.text(
        0.745,
        0.730,
        "Same-step state (no lag)",
        ha="center",
        va="center",
        color=TEAL,
        fontweight="bold",
        fontsize=6.4,
    )

    # Down arrow (R -> S)
    ax.add_patch(
        FancyArrowPatch((0.255, 0.69), (0.255, 0.42), arrowstyle="-|>,head_length=5,head_width=3.0", color=NAVY, lw=1.5, zorder=4)
    )
    _box(ax, 0.035, 0.495, 0.44, 0.135, fc="#FFFFFF", ec=NAVY, lw=0.85, r=0.016, zorder=5)
    ax.text(0.255, 0.585, r"Sync & Rewind $F^{n-1}$ ($R \to S$)", ha="center", va="center", fontweight="bold", fontsize=6.0, color=NAVY, zorder=6)
    ax.text(0.255, 0.530, r"Pose, $\mathbf{v}^*$, $\mathbf{M}_b \to$ 6-DOF Proxy", ha="center", va="center", fontsize=5.9, color=SLATE, zorder=6)

    # Up arrow (S -> R)
    ax.add_patch(
        FancyArrowPatch((0.745, 0.42), (0.745, 0.69), arrowstyle="-|>,head_length=5,head_width=3.0", color=TEAL, lw=1.5, zorder=4)
    )
    _box(ax, 0.525, 0.495, 0.44, 0.135, fc="#FFFFFF", ec=TEAL, lw=0.85, r=0.016, zorder=5)
    ax.text(0.745, 0.585, r"Harvest Wrench ($S \to R$)", ha="center", va="center", fontweight="bold", fontsize=6.0, color="#065F46", zorder=6)
    ax.text(0.745, 0.530, r"$F^n = \mathbf{M}_b(\mathbf{z}_b - \mathbf{z}_{\mathrm{pred}})/\Delta t^2$", ha="center", va="center", fontsize=5.8, color=SLATE, zorder=6)

    # 2. Implicit Soft Step S (bottom)
    _box(ax, 0.04, 0.06, 0.92, 0.36, fc=HYDRO_LIGHT, ec=HYDRO, lw=1.3, r=0.02, zorder=3)
    ax.text(0.50, 0.365, r"2. Implicit Soft Step $S$ ($\Delta t$)", ha="center", va="center", fontweight="bold", color=NAVY, fontsize=8.0, zorder=4)
    _box(ax, 0.08, 0.21, 0.84, 0.11, fc="#FFFFFF", ec=HYDRO, lw=0.95, r=0.015, zorder=4)
    ax.text(0.50, 0.265, "DER  +  Contact  +  Friction", ha="center", va="center", fontweight="bold", color="#0F172A", fontsize=7.6, zorder=5)
    p_dash = _box(ax, 0.08, 0.085, 0.84, 0.10, fc="#E0F2FE", ec=HYDRO, lw=0.85, r=0.015, zorder=4)
    p_dash.set_linestyle("--")
    ax.text(0.50, 0.135, "Solved jointly with 6-DOF proxy & hydroelastic pads", ha="center", va="center", fontweight="bold", color=NAVY, fontsize=6.5, zorder=5)

    # ---- Panel (b): Decluttered Cross-Section (matching Slide 3) ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("(b) Rigid vs. Hydroelastic Contact", pad=6, loc="left", color=NAVY, fontsize=9.0)

    # Top half: Rigid Contact
    _box(ax2, 0.01, 0.53, 0.98, 0.44, fc="#FFF6F2", ec=RIGID, lw=1.1, r=0.025, zorder=1)
    ax2.text(0.50, 0.92, "Rigid Contact", ha="center", va="center", fontweight="bold", color=RIGID, fontsize=8.5)
    _box(ax2, 0.12, 0.575, 0.76, 0.10, fc="#475569", ec="#1E293B", lw=0.95, r=0.014, zorder=2)
    ax2.text(0.50, 0.625, "Rigid Fingertip", ha="center", va="center", color="#FFFFFF", fontsize=7.4, fontweight="bold", zorder=3)

    # Keep circle circular in display coordinates using figure/axes aspect
    ax_aspect = (3.25 / (7.16 * (0.96 / 2.10)))  # height / width in inches
    from matplotlib.patches import Ellipse

    r_y = 0.036
    r_x = r_y * ax_aspect
    cy_r = 0.675 + r_y
    ax2.add_patch(Ellipse((0.50, cy_r), 2 * r_x, 2 * r_y, facecolor="#FB923C", edgecolor="#9A3412", lw=1.2, zorder=4))
    ax2.scatter([0.50], [0.675], color="#DC2626", s=26, zorder=6)
    ax2.add_patch(
        FancyArrowPatch((0.50, 0.675), (0.50, 0.875), arrowstyle="-|>,head_length=5.5,head_width=3.2", color="#DC2626", lw=1.9, zorder=5)
    )
    ax2.text(0.455, 0.835, r"$F_{\mathrm{point}}$", ha="right", va="center", fontsize=8.2, fontweight="bold", color="#DC2626")

    # Bottom half: Hydroelastic Pad
    _box(ax2, 0.01, 0.02, 0.98, 0.47, fc="#EFF9FD", ec=HYDRO, lw=1.1, r=0.025, zorder=1)
    ax2.text(0.50, 0.44, "Hydroelastic Pad", ha="center", va="center", fontweight="bold", color=HYDRO, fontsize=8.5)
    _box(ax2, 0.12, 0.055, 0.76, 0.062, fc="#334155", ec="#1E293B", lw=0.9, r=0.012, zorder=2)
    ax2.text(0.50, 0.086, "Rigid Core", ha="center", va="center", color="#E2E8F0", fontsize=7.0, fontweight="bold", zorder=3)

    y_pad_top = 0.240
    px = np.linspace(0.12, 0.88, 220)
    indent = np.exp(-((px - 0.50) / 0.072) ** 2) * 0.048
    py_pad = y_pad_top - indent
    ax2.fill_between(px, 0.117, py_pad, color="#7DD3FC", edgecolor=HYDRO, lw=1.05, zorder=2)
    ax2.plot([0.12, 0.88], [y_pad_top, y_pad_top], "--", color=HYDRO, lw=0.95, zorder=3)
    ax2.plot([0.12, 0.88], [0.117, 0.117], "--", color="#DC2626", lw=0.85, zorder=3)
    ax2.text(0.24, 0.178, "Soft Pad", ha="center", va="center", color="#0C4A6E", fontsize=7.2, fontweight="bold", zorder=3)

    cy_h = y_pad_top - 0.047 + r_y
    ax2.add_patch(Ellipse((0.50, cy_h), 2 * r_x, 2 * r_y, facecolor="#FB923C", edgecolor="#9A3412", lw=1.2, zorder=4))

    for ox in np.linspace(-0.042, 0.042, 5):
        bx = 0.50 + ox
        by = y_pad_top - np.exp(-(ox / 0.072) ** 2) * 0.048
        ax2.add_patch(
            FancyArrowPatch(
                (bx, by),
                (bx, y_pad_top),
                arrowstyle="-|>,head_length=3.2,head_width=2.0",
                shrinkA=0,
                shrinkB=0,
                color=HYDRO,
                lw=1.25,
                zorder=5,
            )
        )
    ax2.text(0.50, 0.345, r"$p = k_h\,\delta$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=HYDRO)

    _save(fig, "fig1_method_overview")


# ---------------------------------------------------------------------------
# Slide 3 Presentation Visual: Bottom Pad vs. Dramatically Thinner DLO Cross-Section
# ---------------------------------------------------------------------------
def make_slide3_contact_fig() -> None:
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"]}):
        fig = plt.figure(figsize=(12.6, 4.7))
        gs = gridspec.GridSpec(1, 2, wspace=0.10)

        # ---- Left: Rigid Contact ----
        ax_l = fig.add_subplot(gs[0, 0])
        ax_l.set_xlim(0, 1)
        ax_l.set_ylim(0, 0.64)
        ax_l.set_aspect("equal")
        ax_l.axis("off")

        _box(ax_l, 0.01, 0.02, 0.98, 0.60, fc="#FFF6F2", ec=RIGID, lw=1.8, r=0.03, zorder=1)
        ax_l.text(0.50, 0.565, "Rigid Contact", ha="center", va="center", fontsize=16, fontweight="bold", color=RIGID)

        # Wide rigid fingertip surface on bottom
        _box(ax_l, 0.12, 0.08, 0.76, 0.14, fc="#475569", ec="#1E293B", lw=1.5, r=0.015, zorder=2)
        ax_l.text(0.50, 0.150, "Rigid Fingertip", ha="center", va="center", color="#FFFFFF", fontsize=12, fontweight="bold", zorder=3)

        # Dramatically thinner circular DLO cross-section on top
        r_dlo = 0.040
        cy = 0.22 + r_dlo
        ax_l.add_patch(Circle((0.50, cy), r_dlo, facecolor="#FB923C", edgecolor="#9A3412", lw=1.8, zorder=4))

        # Sharp single-point spike
        ax_l.scatter([0.50], [0.22], color="#DC2626", s=75, zorder=6)
        ax_l.add_patch(FancyArrowPatch((0.50, 0.22), (0.50, 0.49), arrowstyle="-|>,head_length=8,head_width=5", color="#DC2626", lw=2.8, zorder=5))
        ax_l.text(0.47, 0.445, r"$F_{\mathrm{point}}$", ha="right", va="center", fontsize=13.5, fontweight="bold", color="#DC2626")

        # ---- Right: Hydroelastic Pad on Bottom ----
        ax_r = fig.add_subplot(gs[0, 1])
        ax_r.set_xlim(0, 1)
        ax_r.set_ylim(0, 0.64)
        ax_r.set_aspect("equal")
        ax_r.axis("off")

        _box(ax_r, 0.01, 0.02, 0.98, 0.60, fc="#EFF9FD", ec=HYDRO, lw=1.8, r=0.03, zorder=1)
        ax_r.text(0.50, 0.565, "Hydroelastic Pad", ha="center", va="center", fontsize=16, fontweight="bold", color=HYDRO)

        # Bottom rigid backing core + soft compliant pad layer above it
        _box(ax_r, 0.12, 0.08, 0.76, 0.070, fc="#334155", ec="#1E293B", lw=1.3, r=0.012, zorder=2)
        ax_r.text(0.50, 0.115, "Rigid Core", ha="center", va="center", color="#E2E8F0", fontsize=11, fontweight="bold", zorder=3)

        y_pad_top = 0.290
        px = np.linspace(0.12, 0.88, 220)
        indent = np.exp(-((px - 0.50) / 0.072) ** 2) * 0.056
        py_pad = y_pad_top - indent
        ax_r.fill_between(px, 0.150, py_pad, color="#7DD3FC", edgecolor=HYDRO, lw=1.6, zorder=2)
        ax_r.plot([0.12, 0.88], [y_pad_top, y_pad_top], "--", color=HYDRO, lw=1.3, zorder=3)
        ax_r.plot([0.12, 0.88], [0.150, 0.150], "--", color="#DC2626", lw=1.1, zorder=3)
        ax_r.text(0.24, 0.220, "Soft Pad", ha="center", va="center", color="#0C4A6E", fontsize=11.5, fontweight="bold", zorder=3)

        # Identical thin DLO cross-section smoothly cradling inside pad depression
        cy_h = y_pad_top - 0.055 + r_dlo
        ax_r.add_patch(Circle((0.50, cy_h), r_dlo, facecolor="#FB923C", edgecolor="#9A3412", lw=1.8, zorder=4))

        # Distributed Winkler pressure arrows strictly capped at the dashed undeformed pad surface
        for ox in np.linspace(-0.044, 0.044, 5):
            bx = 0.50 + ox
            by = y_pad_top - np.exp(-(ox / 0.072) ** 2) * 0.056
            ax_r.add_patch(
                FancyArrowPatch(
                    (bx, by),
                    (bx, y_pad_top),
                    arrowstyle="-|>,head_length=4.0,head_width=2.6",
                    shrinkA=0,
                    shrinkB=0,
                    color=HYDRO,
                    lw=1.8,
                    zorder=5,
                )
            )
        ax_r.text(0.50, 0.415, r"$p = k_h\,\delta$", ha="center", va="center", fontsize=13.5, fontweight="bold", color=HYDRO)

        FIGS_DIR.mkdir(parents=True, exist_ok=True)
        out = FIGS_DIR / "slide3_contact_cross_section.png"
        fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: Franka Keyframes Filmstrip
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    frames = [
        ("franka_k1.png", "(a) Approach (0.8 s)", r"Open TCP $\to$ cable mid-span", NAVY),
        ("franka_k2.png", "(b) Hydro. Pinch (2.2 s)", r"$F_n=4.37$ N, $0.005\%$ chatter", HYDRO),
        ("franka_k3.png", "(c) Lift & Carry (4.0 s)", r"Lift $F_z \approx mg$, zero slip", HYDRO),
        ("franka_k4.png", "(d) Target Place (5.4 s)", r"Err $= 0.13$ cm, $5.5\times$ calmer", TEAL),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.15), gridspec_kw={"wspace": 0.05})
    for ax, (fname, title, badge, col) in zip(axes, frames):
        img = np.asarray(Image.open(RENDERS_DIR / fname))
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(col)
            sp.set_linewidth(1.1)
        ax.set_title(title, fontsize=7.1, fontweight="bold", color=col, pad=4)
        ax.set_xlabel(badge, fontsize=6.4, color="#1E293B", labelpad=3)
    _save(fig, "fig2_franka_keyframes")


# ---------------------------------------------------------------------------
# Figure 3: Franka Baseline Force Chatter, Carry Lift, & Pad Modulus Sweep
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    npz = np.load(DATA_DIR / "franka_ablation.npz", allow_pickle=False)
    summary = json.loads((DATA_DIR / "franka_summary.json").read_text())
    pa = summary["part_a"]

    fig = plt.figure(figsize=(7.16, 2.38))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.12, 0.96], wspace=0.40)

    t = npz["hydro_1e8_t"]
    mh = (t >= 3.30) & (t <= 4.70)

    def _style_leg(leg) -> None:
        leg.get_frame().set_edgecolor("#1E293B")
        leg.get_frame().set_linewidth(0.65)

    # ---- Panel (a): Hold Grip Force Chatter (Baseline Servo, matching Slide 4) ----
    ax_a = fig.add_subplot(gs[0, 0])
    dfn_r = (npz["rigid_fn_mean"][mh] - pa["rigid"]["fn_mean_N"]) * 1e3
    dfn_h = (npz["hydro_1e8_fn_mean"][mh] - pa["hydro_1e8"]["fn_mean_N"]) * 1e3
    ax_a.plot(t[mh], dfn_r, color=RIGID, lw=1.15, label="Rigid (6.8 mN p2p)")
    ax_a.plot(t[mh], dfn_h, color=HYDRO, lw=1.45, label="Hydro. (1.8 mN p2p)")
    ax_a.axhline(0.0, color="#64748B", lw=0.6, ls=":")
    ax_a.set_title("(a) Hold Grip Force Chatter", loc="left", color=NAVY, fontsize=8.5)
    ax_a.set_xlabel(r"Hold Time, $t$ [s]")
    ax_a.set_ylabel(r"Force Ripple, $\Delta F_n$ [mN]")
    ax_a.set_xlim(3.30, 4.70)
    ax_a.set_ylim(-3.6, 6.4)
    leg_a = ax_a.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=6.8)
    _style_leg(leg_a)

    # ---- Panel (b): Carry Vertical Lift Force (Baseline Servo, matching Slide 4) ----
    ax_b = fig.add_subplot(gs[0, 1])
    fz_r = npz["rigid_fz_lift"][mh] * 1e3
    fz_h = npz["hydro_1e8_fz_lift"][mh] * 1e3
    mg_mn = pa["hydro_1e8"]["weight_N"] * 1e3
    ax_b.plot(t[mh], fz_r, color=RIGID, lw=1.10, alpha=0.92, label="Rigid (11.1 mN p2p)")
    ax_b.plot(t[mh], fz_h, color=HYDRO, lw=1.45, label="Hydro. (11.6 mN p2p)")
    ax_b.axhline(mg_mn, color=TEAL, ls="--", lw=1.15, label=f"$mg = {mg_mn:.1f}$ mN")
    ax_b.set_title(r"(b) Carry Lift Force $F_z$", loc="left", color=NAVY, fontsize=8.5)
    ax_b.set_xlabel(r"Hold Time, $t$ [s]")
    ax_b.set_ylabel(r"Vertical Lift, $F_z$ [mN]")
    ax_b.set_xlim(3.30, 4.70)
    ax_b.set_ylim(18.0, 44.0)
    leg_b = ax_b.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=6.6)
    _style_leg(leg_b)

    # ---- Panel (c): Foundation Modulus Sweep (Baseline Servo) ----
    ax_c = fig.add_subplot(gs[0, 2])
    cats = ["Rigid", r"$10^7$", r"$10^8$", r"$10^9$"]
    chats = [pa["rigid"]["chatter_pct"], pa["hydro_1e7"]["chatter_pct"], pa["hydro_1e8"]["chatter_pct"], pa["hydro_1e9"]["chatter_pct"]]
    cols = [RIGID, "#7DD3FC", HYDRO, NAVY]
    xb = np.arange(len(cats))
    bars = ax_c.bar(xb, chats, width=0.56, color=cols, edgecolor="#1E293B", lw=0.65)
    ax_c.set_xticks(xb)
    ax_c.set_xticklabels(cats, fontsize=7.5)
    ax_c.tick_params(axis="x", top=False)
    ax_c.set_title(r"(c) Pad Modulus Sweep ($k_h$)", loc="left", color=NAVY, fontsize=8.5)
    ax_c.set_xlabel(r"Model / $k_h$ [$\mathrm{N/m^3}$]")
    ax_c.set_ylabel("Hold Chatter [%]")
    ax_c.set_ylim(0.0, 0.168)
    for rect, val in zip(bars, chats):
        ax_c.text(rect.get_x() + rect.get_width() / 2, val + 0.004, f"{val:.4f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax_c.text(
        0.73,
        0.58,
        "$k_h=10^8$:\n5.5$\\times$ calmer\nthan Rigid",
        transform=ax_c.transAxes,
        ha="center",
        va="center",
        fontsize=6.5,
        color=HYDRO,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": HYDRO_LIGHT, "edgecolor": HYDRO, "lw": 0.65},
    )

    _save(fig, "fig3_franka_ablation")


# ---------------------------------------------------------------------------
# Slide 4 Presentation Visual: Franka Force Chatter & Carry Ripple (2x1 Stacked)
# ---------------------------------------------------------------------------
def make_slide4_franka_chatter() -> None:
    npz = np.load(DATA_DIR / "franka_ablation.npz", allow_pickle=False)
    summary = json.loads((DATA_DIR / "franka_summary.json").read_text())
    pa = summary["part_a"]
    t = npz["hydro_1e8_t"]

    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"]}):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.4, 5.4), sharex=True, gridspec_kw={"hspace": 0.30})

        mh = (t >= 3.30) & (t <= 4.70)
        dfn_r = (npz["rigid_fn_mean"][mh] - pa["rigid"]["fn_mean_N"]) * 1e3
        dfn_h = (npz["hydro_1e8_fn_mean"][mh] - pa["hydro_1e8"]["fn_mean_N"]) * 1e3
        ax1.plot(t[mh], dfn_r, color=RIGID, lw=1.7, label="Rigid (6.8 mN p2p)")
        ax1.plot(t[mh], dfn_h, color=HYDRO, lw=2.1, label="Hydroelastic (1.8 mN p2p)")
        ax1.axhline(0.0, color="#64748B", lw=0.8, ls=":")
        ax1.set_title("Hold Grip Force Chatter $\\Delta F_n(t)$", loc="left", fontsize=11.0, fontweight="bold", color=NAVY)
        ax1.set_ylabel("Force Ripple [mN]", fontsize=9.5)
        ax1.set_ylim(-3.6, 5.8)
        ax1.grid(alpha=0.28, lw=0.6)
        ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.5)

        fz_r = npz["rigid_fz_lift"][mh] * 1e3
        fz_h = npz["hydro_1e8_fz_lift"][mh] * 1e3
        mg_mn = pa["hydro_1e8"]["weight_N"] * 1e3
        ax2.plot(t[mh], fz_r, color=RIGID, lw=1.6, alpha=0.92, label="Rigid (11.1 mN p2p)")
        ax2.plot(t[mh], fz_h, color=HYDRO, lw=2.1, label="Hydroelastic (11.6 mN p2p)")
        ax2.axhline(mg_mn, color=TEAL, ls="--", lw=1.5, label=f"Cable Weight ({mg_mn:.1f} mN)")
        ax2.set_title("Carry Vertical Lift Force $F_z(t)$", loc="left", fontsize=11.0, fontweight="bold", color=NAVY)
        ax2.set_xlabel("Hold Window Time [s]", fontsize=9.5)
        ax2.set_ylabel("Lift Force [mN]", fontsize=9.5)
        ax2.set_xlim(3.30, 4.70)
        ax2.set_ylim(18.0, 44.0)
        ax2.grid(alpha=0.28, lw=0.6)
        ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.2)

        FIGS_DIR.mkdir(parents=True, exist_ok=True)
        out = FIGS_DIR / "slide4_franka_chatter.png"
        fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
        print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 4: MIDAS Double-Wrap Keyframes Filmstrip (2x3)
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    npz = np.load(DATA_DIR / "midas_knot.npz", allow_pickle=False)
    summary = json.loads((DATA_DIR / "midas_summary.json").read_text())
    h_m, r_m = summary["hydro"], summary["rigid"]
    t_h, t_r = npz["hydro_t"], npz["rigid_t"]
    touch_sum_h = npz["hydro_touch"].sum(axis=1)
    after_pull = np.flatnonzero((t_h > 8.15) & (touch_sum_h < 0.1))
    t_pullout = float(min(float(t_h[int(after_pull[0])]) + 0.06, float(t_h[-1]))) if len(after_pull) else float(t_h[-1])

    def _stat(mode: str, ts: float) -> tuple[float, float, float, float]:
        ta = t_h if mode == "hydro" else t_r
        fi = int(np.argmin(np.abs(ta - ts)))
        return (
            float(npz[f"{mode}_wrap_deg"][fi]),
            float(npz[f"{mode}_axial_payout_m"][fi] * 1e3),
            float(npz[f"{mode}_touch"][fi].sum()),
            float(npz[f"{mode}_T_stand"][fi]),
        )

    r_ts = float(min(8.40, float(t_r[-1])))
    panels = [
        ("midas_k1.png", "(a) Straight Line Start (0.25 s)", "hydro", 0.25, NAVY),
        ("midas_k2.png", "(b) Circle 1 Slide (3.40 s)", "hydro", 3.40, TEAL),
        ("midas_k3.png", "(c) Circle 2 Wrap (6.40 s)", "hydro", 6.40, BLUE_IDX),
        ("midas_k4.png", "(d) Flat Clinch & Hold (7.95 s)", "hydro", 7.95, HYDRO),
        ("midas_k5.png", f"(e) Pull-Out Release ({t_pullout:.2f} s)", "hydro", t_pullout, HYDRO),
        ("midas_k6.png", f"(f) Rigid Ablation ({r_ts:.2f} s)", "rigid", r_ts, RIGID),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.88), gridspec_kw={"wspace": 0.08, "hspace": 0.19})
    for ax, (fname, title, mode, ts, col) in zip(axes.flat, panels):
        img = np.asarray(Image.open(RENDERS_DIR / fname))
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(col)
            sp.set_linewidth(1.1)
        ax.set_title(title, fontsize=6.6, fontweight="bold", color=col, pad=4)
        wdeg, pay, fsum, tst = _stat(mode, ts)
        if fname == "midas_k1.png":
            txt = f"wrap ${wdeg:.0f}^\\circ$, $F = {fsum:.1f}$ N (light)"
        elif fname in ("midas_k2.png", "midas_k3.png"):
            txt = f"wrap ${wdeg:.0f}^\\circ$, slide {pay:.0f} mm, {fsum:.1f} N"
        elif fname == "midas_k4.png":
            txt = f"$R={h_m['coil_radius_hold_mm']:.1f}$ mm, $z={h_m['coil_z_spread_hold_mm']:.0f}$ mm, $T_s={tst:.1f}$ N"
        elif fname == "midas_k5.png":
            txt = f"$F = {fsum:.1f}$ N, tail free ($t={h_m['pullout_time_s']:.2f}$ s)"
        else:
            txt = f"$F={fsum:.1f}$ N ($1.9\\times$), {r_m['touch_hold_chatter_pct']:.1f}% chat."
        ax.text(
            0.03,
            0.04,
            txt,
            transform=ax.transAxes,
            fontsize=5.5,
            va="bottom",
            ha="left",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFFFF", "edgecolor": col, "alpha": 0.90, "linewidth": 0.65},
        )
    _save(fig, "fig4_midas_knot_keyframes")


# ---------------------------------------------------------------------------
# Figure 5: MIDAS Double-Wrap, Tactile Balance & Hydro vs. Rigid Metrics
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    npz = np.load(DATA_DIR / "midas_knot.npz", allow_pickle=False)
    summary = json.loads((DATA_DIR / "midas_summary.json").read_text())
    h_m, r_m = summary["hydro"], summary["rigid"]

    fig = plt.figure(figsize=(7.16, 4.78))
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.42)

    th = npz["hydro_t"]
    tr = npz["rigid_t"]
    tend = float(th[-1])

    def _bands(ax) -> None:
        ax.axvspan(0.40, 6.40, color="#E0F2FE", alpha=0.45)
        ax.axvspan(6.75, 7.45, color="#FEF3C7", alpha=0.48)
        ax.axvspan(7.50, 8.10, color="#DCFCE7", alpha=0.48)
        ax.axvspan(8.15, tend, color="#FCE7F3", alpha=0.42)

    # ---- Panel (a): Cumulative Wrap Angle & Axial Sliding Payout ----
    ax_a = fig.add_subplot(gs[0, 0])
    _bands(ax_a)
    l1 = ax_a.plot(th, npz["hydro_wrap_deg"], color=HYDRO, lw=1.55, label="Wrap $\\theta$ [deg]")
    ax_a.axhline(360.0, color="#64748B", ls=":", lw=0.8)
    ax_a.axhline(720.0, color="#64748B", ls=":", lw=0.8)
    ax_a.text(0.18, 376.0, r"$360^\circ$ (1 turn)", fontsize=6.5, color="#64748B")
    ax_a.text(0.18, 736.0, r"$720^\circ$ (2 turns)", fontsize=6.5, color="#64748B")
    ax_a.set_title("(a) Double-Wrap, Flat Seat & Pull-Out", loc="left", color=NAVY, fontsize=7.8)
    ax_a.set_xlabel("Time [s]")
    ax_a.set_ylabel("Wrap Angle [deg]", color=HYDRO)
    ax_a.set_xlim(0.0, tend)
    ax_a.set_ylim(-25.0, 825.0)
    ax_a.grid(alpha=0.25, lw=0.5)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    grip_mask = th <= h_m["pullout_time_s"]
    l2 = ax_a2.plot(
        th[grip_mask],
        npz["hydro_axial_payout_m"][grip_mask] * 1e3,
        "--",
        color=CRIMSON,
        lw=1.35,
        label="Slide [mm]",
    )
    ax_a2.set_ylabel("Axial Slide [mm]", color=CRIMSON, labelpad=3)
    ax_a2.tick_params(axis="y", colors=CRIMSON, labelsize=6.8)
    ax_a2.set_ylim(-15.0, 275.0)
    lines_a = l1 + l2
    ax_a.legend(
        lines_a,
        [ln.get_label() for ln in lines_a],
        loc="lower right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=BORDER,
        fontsize=5.5,
    )

    # ---- Panel (b): PaXini Total Force Hydro vs. Rigid + Finger-Sharing Inset ----
    ax_b = fig.add_subplot(gs[0, 1])
    _bands(ax_b)
    fsum_h = npz["hydro_touch"].sum(axis=1)
    fsum_r = npz["rigid_touch"].sum(axis=1)
    ax_b.plot(tr, fsum_r, color=RIGID, lw=1.20, alpha=0.92, label=f"Rigid ({r_m['touch_ripple_pct']:.1f}% ripple)")
    ax_b.plot(th, fsum_h, color=HYDRO, lw=1.50, label=f"Hydro. ({h_m['touch_ripple_pct']:.1f}% ripple)")
    ax_b.set_title("(b) PaXini Sum Force & Pull-Out Release", loc="left", color=NAVY, fontsize=7.8)
    ax_b.set_xlabel("Time [s]")
    ax_b.set_ylabel("Sum Normal Force $\\Sigma F_n$ [N]", labelpad=3)
    ax_b.set_xlim(0.0, tend)
    ax_b.set_ylim(-2.0, 62.0)
    ax_b.grid(alpha=0.25, lw=0.5)
    ax_b.legend(loc="upper left", ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=5.6)

    ax_f = ax_b.inset_axes([0.10, 0.35, 0.42, 0.34])
    xf = np.arange(3)
    fh = h_m["touch_per_finger_cinch_N"][:3]
    fr = r_m["touch_per_finger_cinch_N"][:3]
    ax_f.bar(xf - 0.18, fh, 0.34, color=HYDRO, label="Hydro")
    ax_f.bar(xf + 0.18, fr, 0.34, color=RIGID, label="Rigid")
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(["Idx", "Mid", "Rng"], fontsize=5.5)
    ax_f.set_ylim(0, max(fh + fr) * 1.28)
    ax_f.set_title("Cinch/Finger [N]", fontsize=5.6, pad=2)
    ax_f.tick_params(labelsize=5.2)
    ax_f.grid(axis="y", alpha=0.25, lw=0.4)

    # ---- Panel (c): Standing vs. Working Capstan Tension & Coulomb Breakaway ----
    ax_c = fig.add_subplot(gs[1, 0])
    _bands(ax_c)
    ax_c.plot(th, npz["hydro_T_stand"], color=NAVY, lw=1.50, label="$T_{\\mathrm{stand}}$ (Wall Anchor)")
    ax_c.plot(th, npz["hydro_T_work"], color=HYDRO, lw=1.35, label="$T_{\\mathrm{work}}$ (MIDAS Grip)")
    ax_c.set_title("(c) Flat Capstan Hold & Coulomb Breakaway", loc="left", color=NAVY, fontsize=7.8)
    ax_c.set_xlabel("Time [s]")
    ax_c.set_ylabel("Axial Tension $T$ [N]")
    ax_c.set_xlim(0.0, tend)
    ax_c.set_ylim(-2.5, 92.0)
    ax_c.grid(alpha=0.25, lw=0.5)
    ax_c.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=5.6)
    ax_c.text(
        0.34,
        0.48,
        f"Hold $T_{{\\mathrm{{st}}}}$: {h_m['T_stand_load_hold_N']:.1f} N (pk {h_m['T_stand_load_hold_peak_N']:.1f})\n"
        f"Ratio: {h_m['capstan_ratio']:.2f}$\\times$, Z-span: {h_m['coil_z_spread_hold_mm']:.1f} mm\n"
        f"Pull-Out: {h_m['pullout_time_s']:.2f} s ($T_w$ pk {h_m['T_work_pullout_peak_N']:.1f} N)",
        transform=ax_c.transAxes,
        ha="center",
        va="center",
        fontsize=6.0,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": BG_SOFT, "edgecolor": BORDER, "lw": 0.65},
    )

    # ---- Panel (d): Log-Scale Hydroelastic vs. Rigid Physical Summary ----
    ax_d = fig.add_subplot(gs[1, 1])
    cats = ["Guide\nDrag [N]", "Hold\nChat. [%]", "Tactile\nRipple [%]", "Breakaway\nPeak [N]"]
    h_vals = [h_m["touch_guide_mean_N"], h_m["touch_hold_chatter_pct"], h_m["touch_ripple_pct"], h_m["T_work_pullout_peak_N"]]
    r_vals = [r_m["touch_guide_mean_N"], r_m["touch_hold_chatter_pct"], r_m["touch_ripple_pct"], r_m["T_work_pullout_peak_N"]]
    xb = np.arange(len(cats))
    w = 0.36
    b1 = ax_d.bar(xb - w / 2, h_vals, w, color=HYDRO, label="Hydroelastic")
    b2 = ax_d.bar(xb + w / 2, r_vals, w, color=RIGID, label="Rigid")
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.35, 220.0)
    ax_d.set_xticks(xb)
    ax_d.set_xticklabels(cats, fontsize=6.4)
    ax_d.set_ylabel("Metric Value [N or %]", labelpad=3)
    ax_d.set_title("(d) Hydro vs. Rigid Physical Metrics", loc="left", color=NAVY, fontsize=7.8)
    ax_d.grid(axis="y", alpha=0.25, lw=0.5)
    for rect in list(b1) + list(b2):
        val = rect.get_height()
        lbl = f"{val:.2f}" if val < 1.0 else f"{val:.1f}"
        ax_d.text(rect.get_x() + rect.get_width() / 2, val * 1.15, lbl, ha="center", va="bottom", fontsize=5.7)
    ax_d.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=5.6)
    ax_d.text(
        0.54,
        0.95,
        f"self $\\geq {h_m['min_self_gap_D']:.3f}D$\n(rigid ${r_m['min_self_gap_D']:.3f}D$)",
        transform=ax_d.transAxes,
        ha="center",
        va="top",
        fontsize=6.0,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": BG_SOFT, "edgecolor": BORDER, "lw": 0.65},
    )

    _save(fig, "fig5_midas_metrics")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("all", "pre_midas", "midas"), default="all")
    args = parser.parse_args()
    if args.only in ("all", "pre_midas"):
        make_fig1()
        make_slide3_contact_fig()
        make_fig2()
        make_fig3()
        make_slide4_franka_chatter()
    if args.only in ("all", "midas"):
        make_fig4()
        make_fig5()


if __name__ == "__main__":
    main()
