# Engineering & Research Handoff: MAE 263F Final Report & Presentation
## Two-Way Coupled Contact of Discrete Elastic Rods with Articulated Rigid Robots via Hydroelastic Pads

> [!IMPORTANT]
> **Core Thesis & Hard Constraints**
> - **Central Question:** How do we achieve stable, physically accurate, and smooth two-way coupled contact between slender Discrete Elastic Rods (DER) and articulated rigid robots?
> - **Proposed Answer:** Contrast **rigid/pointwise barrier contact** against **hydroelastic (elastic-foundation) contact pads** (adapted from rigid–rigid hydroelastic contact, Elandt et al. 2019, to 1D DER segments via Winkler-cylinder quadrature $E_\text{pad} = c\,\delta^{5/2}$). While implicit barrier contact + smoothed Coulomb friction excels for rod self-contact and ground contact, hydroelastic pads on robot grippers/fingertips eliminate high-frequency impulse chatter on thin DLOs and provide **smooth, meaningful force gradients** for grasping, manipulation, and differentiable optimization/control.
> - **Frozen Dependency Rule (STRICT):** **DO NOT modify any file inside `dismech-newton/`** (symlinked to `../dismech-newton`), and **DO NOT read `dismech-newton/scratch/` or any handoffs inside `dismech-newton/`** (they are unrelated to this project). Verify `git -C dismech-newton status` remains clean at every breakpoint. All new simulation scripts, ablations, figures, LaTeX sources, and HTML slides live strictly under `final/`.

---

## 1. Environment & Toolchain (Verified)

- **Workspace:** `/home/rchaiyak/dev/MAE263F`
- **Frozen Solver Repo:** `/home/rchaiyak/dev/MAE263F/dismech-newton` (symlink to `../dismech-newton`)
  - Python venv: `dismech-newton/.venv/bin/python` (Python 3.14)
  - Run downstream scripts using the `dismech-newton` environment:
    ```bash
    export PATH="$HOME/.local/bin:$PATH"
    uv run --project dismech-newton --extra mujoco python final/demos/<script>.py
    ```
    *(If a script imports `utils.common` or `utils.tactile` from `dismech-newton/examples`, add `sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dismech-newton" / "examples"))` inside the script — never edit `dismech-newton/`.)*
- **Hardware:** 4× NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM each).
- **LaTeX Compiler:** `tectonic` at `/home/rchaiyak/.local/bin/tectonic` (handles BibTeX automatically in one pass: `tectonic -X compile final_report.tex` or `tectonic final_report.tex`).
- **HTML Slide Renderer:** Render 1920×1080 PNGs per slide using Playwright Chromium via `uvx --with playwright` (or install `playwright` + `chromium` into a local tool cache if not yet cached). Never use low-res screenshots.
- **Reuse from Midterm:** IEEE conference class `midterm/ieeeconf.cls` and bibliography `midterm/midterm.bib` (copy into `final/report/` and extend `final.bib` with Elandt et al. 2019 hydroelastic contact, Hunt & Crossley 1975, Johnson 1985, Li et al. 2020 IPC, MIDAS hand, etc.).

---

## 2. Target Repository Layout & Deliverables

```text
final/
├── HANDOFF.md                          # This plan & orchestrator handoff
├── demos/
│   ├── franka_ablation.py              # Exp 1: Franka pick-and-place (Rigid vs. Hydroelastic + gradient study)
│   ├── midas_half_hitch.py             # Exp 2: New downstream MIDAS hand tying/cinching two half-hitches on a pole
│   ├── render_frames.py                # High-res headless/matplotlib/viewer keyframe & video-strip renderer
│   └── gen_figures.py                  # Generates all publication PDF/PNG figures from cached .npz/.json data
├── data/                               # Cached numerical results (.npz / .json) so figures & slides rebuild fast
├── figs/                               # Publication-ready vector PDFs (for LaTeX) & high-DPI PNGs (for HTML)
├── report/
│   ├── ieeeconf.cls                    # Copied from midterm/ieeeconf.cls
│   ├── final.bib                       # Extended bibliography
│   ├── final_report.tex                # Super targeted IEEE-format final report (~4–6 pages)
│   └── final_report.pdf                # Compiled PDF (0 errors, 0 overfull/layout defects)
└── presentation/
    ├── slides.html                     # Self-contained 16:9 HTML presentation (keyboard nav, KaTeX, embedded figs)
    ├── render_slides.py                # Playwright script capturing each slide at 1920x1080 to renders/
    ├── renders/
    │   ├── slide_01.png
    │   ├── slide_02.png
    │   └── ...
    └── slides_review.md                # Markdown doc embedding every slide PNG + notes for Antigravity Web UI review
```

---

## 3. Technical Architecture Summary (What the Report & Slides Cover)

Keep the methodology **laser-focused** on three tightly integrated pillars (no cloth/shell detour, no SPH fluid detour):

1. **Projected Strain-Space Gauss–Newton DER (`SolverDiSMech`)**
   - Discrete Elastic Rods (Bergou et al. 2008, 2010): $4N - 1$ DOFs $\mathbf{q} = [\mathbf{x}_0, \theta^0, \dots, \mathbf{x}_{N-1}]$, quadratic stretching/bending/twisting strain energy $E_\text{el}(\mathbf{q})$.
   - Implicit Euler step solved via global sparse SPD projected Gauss–Newton (`cuDSS` on GPU) + impact-capped backtracking line search.
2. **Implicit Energy-Based Contact & Friction (Self-Contact & Ground/Environment)**
   - Offset Geometric Contact (OGC) barrier $E_\text{bar}(d)$ on segment–segment and segment–rigid gaps $d$ with rigid non-penetration guarantee (log barrier below $\tau$).
   - Lagged IPC-style smoothed Coulomb friction $\mu \lambda f_0(\|\mathbf{s}\|)$ for stick–slip on table, pole, and rod self-contact (crucial for knot capstan friction).
3. **Hydroelastic Contact Pads + 6-DOF Two-Way Proxy Coupling (Robot Grasping & Manipulation)**
   - **Two-way coupling (`SolverCoupledProxy` + `ProxyArm`, R-S-R scheme):** Articulated robot simulated in `SolverMuJoCo` (`implicitfast`, elliptic cone); gripper/hand links appear as 6-DOF `BodyFlags.PROXY` bodies in `SolverDiSMech` with inertia $\mathrm{diag}(m, \mathbf{R}\mathbf{I}\mathbf{R}^\top)$; momentum harvest $\mathbf{F}^n = \mathbf{M}(\mathbf{z} - \tilde{\mathbf{z}})/h^2$ feeds back to MuJoCo's rigid corrector pass.
   - **Why Rigid/Pointwise Contact Fails on Thin DLOs:** Pointwise barrier on a thin rod ($r \sim 5\text{–}12\text{ mm}$) produces single-point impulse spikes, normal-force chatter under stiff PD finger servos, discontinuous contact-point switching, and noisy/vanishing gradients with respect to grasp pose or closure.
   - **Hydroelastic Pad Formulation (`ShapeFlags.HYDROELASTIC`, `pad_energy`):** Linear pressure field $p = k_h \delta$ over pad depth $h$ backed by a rigid core barrier; integrated analytically over the circular rod cross-section along fixed quadrature points per edge (`_pad_points` in `collide.py`, Johnson 1985 Winkler cylinder):
     $$E_\text{pad}(\delta) = c\,\delta^{5/2}, \qquad c = k_h \frac{\ell_e}{n_q} \frac{8}{15}\sqrt{2R}, \qquad \delta = (r + h - d)_+$$
     paired with lagged Hunt–Crossley dissipation (`pad_damping`). Because quadrature points are fixed along the rod edge and enter at zero pressure ($C^1$ energy, continuous force), normal/tangential forces distribute smoothly across the patch and yield clean, well-conditioned gradients.

---

## 4. Phased Execution Roadmap & `[BREAKPOINT]` Gates

```mermaid
flowchart LR
    P0["Phase 0: Env & Baseline Check"] --> P1["Phase 1: Exp 1 Franka Ablation + Gradients"]
    P1 --> P2["Phase 2: Exp 2 MIDAS Two Half-Hitch Demo"]
    P2 --> P3["Phase 3: Publication Figs & Keyframe Strips"]
    P3 --> P4["Phase 4: Targeted Final Report (LaTeX->PDF)"]
    P4 --> P5["Phase 5: HTML Deck + Slide PNGs + Review MD"]
    P5 --> P6["Phase 6: Final QA & Cleanliness Audit"]
```

---

### Phase 0: Environment Verification & Scaffolding

- **Goal:** Create `final/` directory skeleton, verify frozen `dismech-newton` runs both existing Franka and MIDAS examples cleanly on GPU, and verify `tectonic` + Playwright/Chromium availability.
- **Tasks:**
  1. Create `final/{demos,data,figs,report,presentation/renders}`.
  2. Run existing `dismech-newton/examples/newton/franka_cable_ik_pick_place.py --viewer null --test` to confirm baseline passes.
  3. Confirm MIDAS MJCF cache exists (or let `midas_axial.py`'s asset helper download it once into `dismech-newton/.cache/examples/`) and `midas_axial.py --viewer null --test` passes.
  4. Verify `tectonic --version` and test Playwright Chromium screenshot capture (install via `uvx --with playwright playwright install chromium` if needed).
- **`[BREAKPOINT 0]` Verification Gate:**
  - Both upstream examples pass `--viewer null --test`.
  - `git -C dismech-newton status --short` is empty (no edits to `dismech-newton`).
  - `tectonic` and headless Chromium screenshot capture both succeed on a hello-world test.

---

### Phase 1: Experiment 1 — Franka FR3 Pick-and-Place (Rigid/Pointwise vs. Hydroelastic + Gradients)

- **Goal:** Build `final/demos/franka_ablation.py` as a clean downstream script wrapping the Franka FR3 cable pick-and-place task to quantitatively prove why hydroelastic pads outperform rigid/pointwise barrier contact on thin DLOs and provide meaningful gradients.
- **Experiments to Run & Save to `final/data/franka_ablation.npz`:**
  1. **Head-to-Head Pick-and-Place Comparison (same cable $r=5\text{ mm}$, same IK trajectory, same MuJoCo gains):**
     - **Hydroelastic (`pads` ON, $k_h \in \{10^7, 10^8, 10^9\}\text{ N/m}^3$, default $10^8$):** Measure finger grip force $F_n(t)$ vs. servo force $k_p(q - q_\text{target})$, lift force $F_z(t)$ vs. $mg$, grip chatter ($\sigma(F_n) / \bar{F}_n$ during hold $t \in [3.25, 4.75]\text{ s}$), final placement error $\|\mathbf{x}_\text{mid} - \mathbf{x}_\text{target}\|$, and solver iteration counts / wall time.
     - **Rigid/Pointwise (`pads` OFF, $k_h = 0$, pure barrier contact):** Run the exact same pick-and-place and record the same metrics (chatter, force spikes, slip/drop or placement error, Newton iteration count / line-search cuts).
  2. **Meaningful Gradients / Smoothness Landscape Study:**
     - Sweep a physical control/grasp parameter across a fine grid (e.g., 21–31 values):
       - **(a) Grasp vertical offset $\Delta z \in [-6, +6]\text{ mm}$** or **finger closure target $q_\text{hold}$** during pinch & lift.
       - Measure scalar objective (e.g., steady grip force $F_n$, lift impulse, or final cable height/placement loss $L(\theta)$) and compute finite-difference gradients $\partial L / \partial \theta$ (and optionally `StepAdjoint` gradient check on a short pinch window if clean).
     - Show quantitatively: **Rigid/pointwise** exhibits high-variance / noisy / discontinuous $\partial L / \partial \theta$ (unusable for gradient-based grasp optimization), whereas **Hydroelastic** yields a smooth, monotonic, low-variance gradient landscape.
  3. **Save trajectories (`particle_q`, `body_q`, finger openings, forces)** for keyframe rendering in Phase 3.
- **`[BREAKPOINT 1]` Verification Gate:**
  - `final/demos/franka_ablation.py` runs end-to-end reproducibly and saves `final/data/franka_ablation.npz` + `final/data/franka_summary.json`.
  - Hydroelastic baseline satisfies placement error $< 1\text{ cm}$, grip chatter $< 1\%$ of servo force, and lift $\approx mg$.
  - Clear, quantitative contrast recorded between Rigid/Pointwise and Hydroelastic in both pick-and-place stability/chatter and gradient smoothness (e.g., total variation / sign flips / FD variance of $\partial L / \partial \theta$).

---

### Phase 2: Experiment 2 — MIDAS Hand Wrapping & Tying a Two Half-Hitch Knot on a Pole

- **Goal:** Build a **new, standalone downstream Python demo** `final/demos/midas_half_hitch.py` (zero edits to `dismech-newton`) where the articulated **MIDAS hand** with PaXini tactile fingertips manipulates a DER rope around a fixed rigid pole to **wrap and tie/cinch a two half-hitch knot** (demonstrating multi-fingered two-way coupled grasping, rod–pole contact, rod–rod self-contact, and contact-driven knot cinching).
- **Physical Scene & Design Strategy (Make it Physically Rock-Solid & Visually Unmistakable):**
  - **Setup:**
    - A fixed horizontal or vertical rigid cylindrical pole (e.g., radius $R_\text{pole} = 18\text{–}25\text{ mm}$, $\mu_\text{pole} = 0.4\text{–}0.5$).
    - A compliant DER rope ($r = 5\text{–}8\text{ mm}$, $N = 80\text{–}120$ segments, realistic bending/twisting stiffness $E$, $\mu_\text{rod} = 0.4\text{–}0.6$) with its standing end anchored/tensioned and its working end routed around the pole.
    - The articulated **MIDAS hand** mounted on a 6-DOF (3 linear + 3 angular, or planar + wrist roll) servo carriage in `SolverMuJoCo`, coupled two-way to `SolverDiSMech` via `SolverCoupledProxy`, with **hydroelastic pads** on the hand/fingertips and **PaXini tactile taxels** (`utils.tactile`) active.
  - **Execution Strategy (Two-Tier Milestone Design so the Trace Never Gets Stuck):**
    - **Primary Target (Full Two Half-Hitch Tie & Cinch):**
      - Initialize the rope with its standing part anchored and working end draped/pre-routed around the pole (or start with the first turn around the pole), then use the MIDAS hand to:
        1. **Grasp** the working end (multi-finger curl + thumb opposition on hydroelastic tactile pads),
        2. **Wrap & pass** the working end around the standing part to form the **first half-hitch** and pull to seat it against the pole,
        3. **Re-grasp / continue routing** to form the **second half-hitch** around the standing part,
        4. **Cinch tight** by pulling the working end with controlled servo force until contact friction + self-contact lock the knot under tension,
        5. **Release & Load Test:** Open the MIDAS hand and apply a pull/weight load on the standing/working end (or verify the cinched knot holds without slipping/unraveling!).
    - **Kinematic Pragmatism Note:** Dexterous full-topology knot tying from a straight line with a single 4-finger hand can be geometrically tight. If single-hand threading of both half-hitches from a straight line proves unreliable after focused iteration, use a **physically honest staged initialization**: e.g., initialize the rope loosely routed in the open two half-hitch topology around the pole (or wrap 1st turn + thread 2nd hitch with the hand), and have the MIDAS hand **actively grasp, pull through, dress/seat, and cinch both half-hitches tight onto the pole**, followed by **release + tension-holding verification**! Even better if the hand physically wraps at least one full loop/hitch and cinches both. Be 100% transparent in the report/slides about the exact initial configuration and hand trajectory.
  - **Rigid/Pointwise vs. Hydroelastic Mini-Ablation on MIDAS:**
    - Run the exact same MIDAS grasp-and-cinch trajectory with `pads` ON (hydroelastic) vs. `pads` OFF (rigid/pointwise barrier) and log: fingertip tactile force distribution, normal force chatter, whether the hand slips off the thin rope during cinching, and final cinch tension achieved.
- **Quantitative Metrics to Save to `final/data/midas_knot.npz` & `final/data/midas_summary.json`:**
  - Rope tension $T(t)$ (standing part vs. working end, compared with capstan / friction hold),
  - Knot compactness / cinch metric (distance of hitch crossings to pole surface, loop radius reduction over time),
  - Minimum rod–rod self-contact gap $d_\text{min} / (2r) \ge 0.99$ (zero interpenetration),
  - PaXini per-finger tactile normal force sums & spatial taxel maps during grasp & cinch,
  - Rigid vs. hydroelastic cinch tension & slip comparison,
  - Full recorded frames (`particle_q`, `body_q`, pole pose, taxel readings) for high-res multi-angle rendering.
- **`[BREAKPOINT 2]` Verification Gate:**
  - `final/demos/midas_half_hitch.py` runs deterministically without NaNs, explosions, or interpenetration ($d_\text{min} \ge 0.95\,D$ on self-contact and pole contact).
  - Visually verified (via rendered keyframe PNGs inspected by the agent!) that the MIDAS hand genuinely grasps the rope with its fingers, pulls/cinches the two half-hitch knot cleanly onto the pole, and the knot holds geometry upon cinch/release.
  - `final/data/midas_knot.npz` and `final/data/midas_summary.json` saved; `git -C dismech-newton status --short` still empty.

---

### Phase 3: Publication Figures, Diagrams & Keyframe Strips

- **Goal:** Generate clean, cohesive, publication-grade figures (vector PDFs for LaTeX + 300-DPI PNGs for HTML slides) using a unified color palette and typography (`final/demos/gen_figures.py` and `final/demos/render_frames.py`).
- **Required Figures (`final/figs/`):**
  1. `fig1_method_overview.(pdf|png)` — **Conceptual + Mathematical Schematic:**
     - Left: Two-way R-S-R `SolverCoupledProxy` loop between `SolverMuJoCo` (articulated robot) and `SolverDiSMech` (DER + 6-DOF `ProxyArm`).
     - Right: **Rigid/Pointwise Barrier vs. Hydroelastic Pad** on a thin rod cross-section — showing single-point impulse spike vs. Winkler-cylinder distributed pressure $p = k_h\delta$ ($E_\text{pad} = c\delta^{5/2}$) along fixed quadrature points + rigid core barrier.
  2. `fig2_franka_keyframes.(pdf|png)` — **Franka Pick-and-Place Filmstrip:** 4–5 clean rendered frames (approach, pinch, lift/carry, place) with overlay annotations.
  3. `fig3_franka_ablation.(pdf|png)` — **Rigid vs. Hydroelastic Quantitative Comparison & Gradient Smoothness:**
     - Panel (a): Finger normal force $F_n(t)$ vs. servo force (showing chatter-free hydroelastic vs. noisy/spiky rigid pointwise).
     - Panel (b): Lift force $F_z(t)$ vs. $mg$ and placement error bar/table.
     - Panel (c): Objective $L(\theta)$ and gradient $\partial L / \partial \theta$ across grasp offset / closure sweep — visually proving smooth, meaningful gradients for hydroelastic vs. jagged/degenerate gradients for rigid pointwise.
  4. `fig4_midas_knot_keyframes.(pdf|png)` — **MIDAS Two Half-Hitch Knot Filmstrip:** 4–6 clean rendered frames (initial/approach, multi-finger grasp, wrapping/pull-through, cinching onto pole, released tight knot + zoomed inset of the two half-hitches).
  5. `fig5_midas_metrics.(pdf|png)` — **MIDAS Cinching Physics & Tactile Analysis:**
     - Panel (a): PaXini fingertip tactile normal forces (index, middle, ring, thumb) + spatial taxel heatmap snapshot during peak cinch.
     - Panel (b): Rope tension & hitch radius / cinch tightness over time (including release hold).
     - Panel (c): Hydroelastic vs. Rigid/Pointwise fingertips on MIDAS cinch (achieved tension & slip).
- **`[BREAKPOINT 3]` Verification Gate:**
  - All 5 figures generated in both `.pdf` and `.png` formats inside `final/figs/`.
  - **Visual Self-Inspection Required:** Read/view every generated PNG figure using `read_file` to verify zero overlapping labels, clipped axes, tiny fonts, or broken geometry.

---

### Phase 4: Super Targeted Final Report (`final/report/final_report.tex`)

- **Goal:** Write a crisp, conference-quality IEEE-format final report (**4–6 pages**, zero fluff, tightly aligned with the new two-way coupled DER–robot contact thesis) and compile it to `final/report/final_report.pdf` via `tectonic`.
- **Target Outline:**
  1. **Title & Abstract:** Two-Way Coupled Contact of Discrete Elastic Rods with Articulated Rigid Robots via Hydroelastic Pads (Ryan Chaiyakul & Khai Truong, UCLA MAE 263F).
  2. **Section I — Introduction & Motivation:** Why manipulating thin DLOs with articulated robots breaks standard rigid/pointwise contact (impulse chatter, discontinuous patches, degenerate gradients); our pivot from the midterm solver foundation to two-way coupled robotic manipulation; summary of contributions.
  3. **Section II — Methodology:**
     - *A. Projected Strain-Space Gauss–Newton DER* (brief, citing midterm/Bergou et al., global sparse SPD solve).
     - *B. Implicit Energy-Based Contact & Friction for Self and Environment Contact* (OGC barrier + lagged IPC Coulomb friction).
     - *C. Hydroelastic Contact Pads & Two-Way 6-DOF Proxy Coupling* (Winkler-cylinder $c\delta^{5/2}$ energy on fixed edge quadrature points, Hunt–Crossley dissipation, rigid core safety barrier, R-S-R `SolverCoupledProxy` + `ProxyArm` momentum harvest). Include `fig1_method_overview.pdf` and a compact coupling algorithm box.
  4. **Section III — Experiment 1: Franka FR3 Cable Pick-and-Place & Gradient Analysis:**
     - Setup, Rigid/Pointwise vs. Hydroelastic comparison table + `fig2_franka_keyframes.pdf` + `fig3_franka_ablation.pdf`, discussion of chatter elimination and smooth gradient landscapes.
  5. **Section IV — Experiment 2: MIDAS Dexterous Hand Tying/Cinching a Two Half-Hitch Knot:**
     - Downstream application setup (pole, rope, MIDAS hand + PaXini tactile sensors), multi-phase cinching results (`fig4_midas_knot_keyframes.pdf`, `fig5_midas_metrics.pdf`), self-contact + capstan friction holding under load, and Rigid vs. Hydroelastic fingertip comparison.
  6. **Section V — Conclusion & Limitations:** Key takeaways, limitations (e.g., quasi-static linear pressure field assumption, single-hand trajectory planning), and future work (gradient-based grasp/knot optimization using `StepAdjoint`).
  7. **References:** Complete `final.bib`.
- **`[BREAKPOINT 4]` Verification Gate:**
  - `tectonic final/report/final_report.tex` compiles cleanly with **0 errors and 0 unresolved citations/references (`[?]`)**.
  - Render PDF pages to PNGs (or inspect `final_report.pdf` via `read_file`) to confirm clean IEEE two-column layout, balanced final page, no overlapping text, and crisp figures.

---

### Phase 5: HTML Presentation + Slide PNG Renderings + Antigravity Review Markdown

- **Goal:** Build a polished, visually compelling **16:9 HTML slide deck** (`final/presentation/slides.html`), render **every single slide to a 1920×1080 PNG** (`final/presentation/renders/slide_XX.png`), and create **`final/presentation/slides_review.md`** embedding all rendered slide images with speaker notes and edit sections for easy review in the Antigravity web interface.
- **Recommended Slide Structure (~10–12 slides, high visual density, minimal text walls):**
  1. **Title Slide:** Two-Way Coupled Contact of DER with Articulated Rigid Robots via Hydroelastic Pads (MAE 263F Final Presentation, Ryan Chaiyakul & Khai Truong).
  2. **The Problem:** Why Grasping Thin DLOs Breaks Rigid/Pointwise Contact (chatter, single-point spikes, broken gradients).
  3. **System Overview:** Bridging `SolverMuJoCo` and `SolverDiSMech` via 6-DOF Two-Way Proxy Coupling (`fig1` left).
  4. **Methodology I — Core DER & Implicit Contact:** Projected Strain-Space Gauss–Newton DER + OGC Barrier & Smoothed Coulomb Friction (for self-contact & ground/pole).
  5. **Methodology II — Hydroelastic Contact Pads for Rods:** Extending Elandt et al. (2019) to 1D DER via Winkler-cylinder quadrature $E_\text{pad} = c\delta^{5/2}$ + rigid core (`fig1` right).
  6. **Experiment 1 — Franka FR3 Pick-and-Place Setup & Filmstrip** (`fig2_franka_keyframes.png`).
  7. **Experiment 1 — Rigid/Pointwise vs. Hydroelastic Results:** Grip chatter, servo force tracking, lift vs. $mg$, placement accuracy (`fig3` panels a–b + summary table).
  8. **Experiment 1 — Meaningful Gradients:** Smooth objective & FD gradient landscape under hydroelastic pads vs. noisy/degenerate rigid contact (`fig3` panel c).
  9. **Experiment 2 — MIDAS Dexterous Hand: Two Half-Hitch Knot on a Pole:** Downstream application setup & keyframe filmstrip (`fig4_midas_knot_keyframes.png`).
  10. **Experiment 2 — Cinching Physics, Tactile Sensing & Ablation:** PaXini taxel maps, rope tension / hitch tightness, self-contact gap, and hydroelastic vs. rigid comparison (`fig5_midas_metrics.png`).
  11. **Summary & Key Takeaways:** Side-by-side comparison table + future work (differentiable grasp & knot optimization).
- **HTML & Rendering Requirements:**
  - Self-contained `slides.html` (clean modern light academic theme matching the figures, crisp typography, 16:9 fixed aspect ratio viewport scaling, arrow-key / click navigation, slide counter, `?slide=N` query parameter support so `render_slides.py` can deterministically capture each slide!).
  - `final/presentation/render_slides.py` uses Playwright Chromium at `viewport={"width": 1920, "height": 1080}` to render `?slide=1` .. `?slide=K` into `final/presentation/renders/slide_01.png` .. `slide_K.png`.
  - `final/presentation/slides_review.md` embeds every slide image (`![Slide N](renders/slide_0N.png)`) with a concise summary, speaker notes, and a `[ ] Looks good / Edits needed` checklist so the user can review every slide visually in the Antigravity web UI.
- **`[BREAKPOINT 5]` Verification Gate:**
  - Every slide PNG in `final/presentation/renders/` exists at 1920×1080 and is **visually inspected via `read_file`** by the agent to confirm zero clipped text, zero broken images, zero unrendered LaTeX, and clean spacing.
  - `final/presentation/slides_review.md` links every slide PNG cleanly.

---

### Phase 6: Final QA & Cleanliness Audit

- **Goal:** End-to-end verification before handback.
- **Checklist:**
  1. `git -C dismech-newton status --short` is **completely clean** (zero changes to `dismech-newton`).
  2. All scripts in `final/demos/` run cleanly via `uv run --project dismech-newton --extra mujoco python ...`.
  3. `final/report/final_report.pdf` is up-to-date and compiles cleanly with `tectonic`.
  4. `final/presentation/slides.html`, all `renders/slide_*.png`, and `final/presentation/slides_review.md` are synchronized with the final numbers from `final/data/`.
  5. No stray temp files or broken relative links inside `final/`.

---

## 5. Goal Message for Orchestrator

Copy and send the following message to launch the long-running orchestrator (e.g., via `/goal` or `/teamwork`):

```text
Execute the full MAE 263F Final Project plan specified in `final/HANDOFF.md` end-to-end, advancing sequentially through Phases 0 to 6 and strictly verifying every `[BREAKPOINT]` gate before moving to the next phase.

Core mission:
- Pivot the MAE 263F final report and presentation to focus on **two-way coupled contact of Discrete Elastic Rods (DER) with articulated rigid robots**, contrasting **rigid/pointwise barrier contact vs. hydroelastic contact pads** and demonstrating how hydroelastic pads enable picking up and manipulating thin DLOs with chatter-free forces and meaningful gradients.
- Methodology scope is strictly: (1) Projected Strain-Space Gauss-Newton DER, (2) Implicit energy-based barrier contact & lagged smoothed Coulomb friction (self-contact & ground/pole), and (3) Hydroelastic contact pads (`c * delta^(5/2)` Winkler cylinder) + 6-DOF two-way proxy coupling (`SolverCoupledProxy` / `ProxyArm`).
- Hard rule: **DO NOT modify any file inside `dismech-newton/`**, and **DO NOT read `dismech-newton/scratch/` or any handoffs inside `dismech-newton/`**. Verify `git -C dismech-newton status --short` stays clean at every breakpoint. Write all new code, data, figures, report, and presentation under `final/`.

Required deliverables under `final/`:
1. `final/demos/franka_ablation.py` + `final/data/franka_ablation.npz`: Head-to-head Franka FR3 cable pick-and-place comparison (rigid/pointwise vs. hydroelastic pads) plus a grasp-parameter sweep demonstrating smooth, meaningful gradients under hydroelastic contact.
2. `final/demos/midas_half_hitch.py` + `final/data/midas_knot.npz`: A new downstream Python application using the MIDAS hand (with PaXini tactile sensors) to wrap/tie and cinch a two half-hitch knot around a rigid pole, demonstrating two-way coupled contact force, self-contact, capstan cinching, and hydroelastic vs. rigid comparison.
3. `final/figs/`: Five publication-grade figures (both vector PDF and 300-DPI PNG), visually inspected for zero defects.
4. `final/report/final_report.tex` & compiled `final/report/final_report.pdf` (IEEE conference format via `tectonic`, 0 errors, visually verified).
5. `final/presentation/slides.html` (16:9 self-contained HTML deck), 1920x1080 PNG renders of every slide in `final/presentation/renders/slide_XX.png`, and `final/presentation/slides_review.md` embedding every rendered slide PNG for review in the Antigravity web interface. Every rendered slide PNG must be visually inspected before finishing.

Do not stop early—iterate on the MIDAS knot-tying trajectory, figure aesthetics, LaTeX layout, and slide rendering until every `[BREAKPOINT 0]` through `[BREAKPOINT 6]` passes cleanly.
```
