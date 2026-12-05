# MAE 263F Final Presentation — Slide Review (6 Slides)

Rendered from [`MAE263F_Final_Presentation.pptx`](./MAE263F_Final_Presentation.pptx) after integrating your hand edits, the R–S–R Predictor–Corrector & effective articulated inertia updates, and the decluttered Slide 3 / Slide 4 figures. (Animated GIFs for Slides 4 and 5 are playable in the accompanying animations artifact.)

---

## Slide 1 — Title & Clean Previews
![Slide 1](./renders/slide_01.png)

- **Title:** *Two-Way Coupled DLO Manipulation through Hydroelastic Pads*
- **Subtitle:** *Stable coupled manipulation of thin elastic rod.*
- **Authors:** Ryan Chaiyakul & Khai Truong (Mechanical & Aerospace Engineering · UCLA)
- **Visuals:** Matching `960×540` pure-white studio previews of the 9-DOF Franka FR3 pick-and-place and 22-DOF MIDAS double-wrap tasks.

---

## Slide 2 — Coupling Articulated Robot Solvers with Implicit DER
![Slide 2](./renders/slide_02.png)

- **Motivation:** Modern platforms (`Newton`) couple specialized solvers (`MuJoCo`, `Style3D`, `Kamino`) instead of a single monolithic engine.
- **Left Cards:** Highlights **Large Inertia Mismatch**, **Why Two-Way Coupling Matters**, and **Coupling Interface** (6-DOF rigid proxy carrying effective articulated inertia `M_b` via `J M^-1 J^T`).
- **Right Flowchart:** Full-`Δt` **R–S–R Predictor–Corrector Step**: `1. Rigid Predictor R (Δt)` (lagged `F^(n-1)`) → `Sync & Rewind F^(n-1)` → `2. Implicit Soft Step S (Δt)` (`DER + Contact + Friction` with 6-DOF proxy & hydroelastic pads) → `Harvest Wrench` `F^n = M_b (z_b - z_pred) / Δt^2` → `3. Rigid Corrector R (Δt)` (re-solving MuJoCo over `Δt` with `F^n`).

---

## Slide 3 — Rigid vs Hydroelastic Contact
![Slide 3](./renders/slide_03.png)

- **Cross-Section Diagram:** Minimalist visual contrast between **Rigid Contact** (`Rigid Fingertip` + single-point spike `F_point`) and **Hydroelastic Pad** (`Soft Pad`, `Rigid Core`, and distributed blue pressure arrows capped cleanly at the dashed undeformed pad surface, `p = k_h δ`).
- **Bottom Summary Cards:** Concisely explains Rigid Point Contact Failure vs. Hydroelastic Elastomer Pads (`E_pad = c δ^(5/2)` + Hunt–Crossley damping).

---

## Slide 4 — Demo 1: FRANKA Pick-and-Place
![Slide 4](./renders/slide_04.png)

- **Left Card:** Embedded Hydroelastic vs. Rigid comparison GIF (`franka_hydro_vs_rigid.gif`) captioned `"IK planned pick-and-place."`
- **Right Plots & KPIs:** Clean data-and-legend baseline-gain plots of hold grip force chatter `ΔF_n(t)` (`3.8× smaller`, `1.8 mN` vs. `6.8 mN` p2p) and carry vertical lift force `F_z(t)` tracking the `29.3 mN` cable weight, paired with the two bottom KPI cards (`5.5× lower` relative hold chatter: `0.0052%` vs. `0.0287%`).

---

## Slide 5 — Demo 2: MIDAS Rope Wrap
![Slide 5](./renders/slide_05.png)

- **Left Card:** Animated double-wrap rollout (`midas_double_wrap.gif`) with human-curled opposable thumb and live bottom-left 283-taxel PaXini readout.
- **Right Cards:** Clean qualitative breakdown of all 5 trajectory phases (`1. Static Hold`, `2. 720° Turn`, `3. Clinch`, `4. Static Friction`, `5. Sliding Friction`).

---

## Slide 6 — Summary & Next Steps
![Slide 6](./renders/slide_06.png)

- **Conclusion:** Summarizes two-way 6-DOF proxy coupling between MuJoCo and implicit DER and how hydroelastic pads stabilize grasping and sliding.
- **Future Work:** **Dual-Arm Autonomous Manipulation** and **Real-to-Sim Analysis** on Franka and MIDAS hardware.
