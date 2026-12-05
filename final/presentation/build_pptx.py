"""Build native 100% editable 6-slide widescreen PowerPoint deck for MAE 263F Final Project.

Embeds animated GIFs (Franka pick-and-place + MIDAS 720-deg wrap with real-time 283-taxel readout),
pure-white studio previews, cross-section & chatter figures, and fully editable native shapes/text/flowchart.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RENDERS_DIR = ROOT / "data" / "renders"
FIGS_DIR = ROOT / "figs"
DATA_DIR = ROOT / "data"
OUT_PPTX = Path(__file__).resolve().parent / "MAE263F_Final_Presentation.pptx"

SLIDE_W = 13.3333
SLIDE_H = 7.5

# Unified palette matching slides.html
NAVY = RGBColor(0x1B, 0x36, 0x5D)
HYDRO = RGBColor(0x00, 0x77, 0xB6)
HYDRO_BG = RGBColor(0xE6, 0xF4, 0xFA)
HYDRO_ACTIVE = RGBColor(0xE0, 0xF2, 0xFE)
HYDRO_MID = RGBColor(0xDD, 0xF3, 0xFA)
TEAL = RGBColor(0x00, 0x9E, 0x73)
TEAL_BG = RGBColor(0xE6, 0xF7, 0xF2)
TEAL_DARK = RGBColor(0x06, 0x5F, 0x46)
RIGID = RGBColor(0xD5, 0x5E, 0x00)
RIGID_BG = RGBColor(0xFD, 0xEE, 0xE6)
BG = RGBColor(0xF3, 0xF6, 0xFA)
TITLE_BG = RGBColor(0xF6, 0xFA, 0xFE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x0F, 0x17, 0x2A)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

FONT_NAME = "Arial"


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _set_run_script(run, sub: bool = False, sup: bool = False) -> None:
    rPr = run._r.get_or_add_rPr()
    if sub:
        rPr.set("baseline", "-25000")
    elif sup:
        rPr.set("baseline", "30000")


def _add_runs(p, segments: list[tuple[str, dict]]) -> None:
    for text, style in segments:
        r = p.add_run()
        r.text = text
        r.font.name = FONT_NAME
        r.font.size = Pt(style.get("size", 14))
        r.font.bold = style.get("bold", False)
        r.font.italic = style.get("italic", False)
        r.font.color.rgb = style.get("color", DARK)
        if style.get("sub") or style.get("sup"):
            _set_run_script(r, sub=style.get("sub", False), sup=style.get("sup", False))


def _box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fc: RGBColor | None = WHITE,
    ec: RGBColor | None = BORDER,
    lw: float = 1.25,
    rounded: bool = True,
    dash: bool = False,
):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(stype, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        shp.adjustments[0] = 0.05
    if fc is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fc
    else:
        shp.fill.background()
    if ec is not None and lw > 0:
        shp.line.color.rgb = ec
        shp.line.width = Pt(lw)
        if dash:
            shp.line.dash_style = MSO_LINE.DASH
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def _textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    size: float = 14,
    bold: bool = False,
    color: RGBColor = DARK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    margin_lr: float = 0.04,
    margin_tb: float = 0.02,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT_NAME
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    x = left + 0.5 * (max_w - w)
    y = top + 0.5 * (max_h - h)
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), Inches(w), Inches(h))


def _add_header(slide, title: str, title_size: float = 24.5) -> None:
    _textbox(slide, 0.50, 0.48, 9.75, 0.46, title, size=title_size, bold=True, color=NAVY, margin_lr=0.0, margin_tb=0.0)
    _box(slide, 0.50, 0.98, 12.333, 0.032, fc=NAVY, ec=None, lw=0, rounded=False)


def _add_footer(slide, slide_num: int, total: int = 6) -> None:
    _box(slide, 0.50, 7.02, 12.333, 0.014, fc=BORDER, ec=None, lw=0, rounded=False)
    _textbox(slide, 0.50, 7.08, 7.20, 0.28, "MAE 263F Final Project | Two-Way Coupled DLO Manipulation", size=11.0, color=MUTED, margin_lr=0.0)
    _textbox(
        slide,
        7.80,
        7.08,
        5.033,
        0.28,
        f"Ryan Chaiyakul & Khai Truong — UCLA · Slide {slide_num} / {total}",
        size=11.0,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
        margin_lr=0.0,
    )


def _card_with_title_body(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_segments: list[tuple[str, dict]],
    fc: RGBColor = WHITE,
    ec: RGBColor = BORDER,
    lw: float = 1.5,
    title_color: RGBColor = NAVY,
    title_size: float = 16.0,
    pad_x: float = 0.18,
    pad_y: float = 0.14,
):
    _box(slide, left, top, width, height, fc=fc, ec=ec, lw=lw, rounded=True)
    tb = slide.shapes.add_textbox(Inches(left + pad_x), Inches(top + pad_y), Inches(width - 2 * pad_x), Inches(height - 2 * pad_y))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4)
    _add_runs(p0, [(title, {"size": title_size, "bold": True, "color": title_color})])
    p1 = tf.add_paragraph()
    p1.line_spacing = 1.18
    _add_runs(p1, body_segments)


def _set_arrow_tip(shp) -> None:
    ln = shp.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd")
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    ln.append(tail)


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE + IDENTICAL CLEAN PURE-WHITE PREVIEWS
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, TITLE_BG)
    _box(s1, 0.0, 0.0, 0.16, SLIDE_H, fc=NAVY, ec=None, lw=0, rounded=False)

    pill1 = _box(s1, 0.62, 1.48, 2.65, 0.42, fc=NAVY, ec=None, lw=0, rounded=True)
    pill1.adjustments[0] = 0.5
    pill1.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = pill1.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(p, [("MAE 263F FINAL PROJECT", {"size": 12.5, "bold": True, "color": WHITE})])

    _textbox(
        s1,
        0.62,
        2.06,
        5.85,
        1.85,
        "Two-Way Coupled DLO\nManipulation through\nHydroelastic Pads",
        size=36.0,
        bold=True,
        color=NAVY,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    _textbox(
        s1,
        0.62,
        4.04,
        5.75,
        0.72,
        "Stable coupled manipulation of thin elastic rod.",
        size=17.0,
        color=MUTED,
        margin_lr=0.0,
        margin_tb=0.0,
    )

    _box(s1, 0.62, 4.92, 5.75, 0.96, fc=WHITE, ec=BORDER, lw=1.5, rounded=True)
    _textbox(s1, 0.84, 5.06, 5.30, 0.36, "Ryan Chaiyakul & Khai Truong", size=17.5, bold=True, color=NAVY, margin_lr=0.0)
    _textbox(s1, 0.84, 5.44, 5.30, 0.30, "Mechanical & Aerospace Engineering · UCLA", size=13.5, color=MUTED, margin_lr=0.0)

    # Exact same size 16:9 white-backed frames (5.68 x 3.195 in = exact 960x540 aspect)
    tile_w, tile_h = 5.68, 3.195
    tile_x = 7.02
    for ty, img_name in ((0.44, "slide1_franka.png"), (3.865, "slide1_midas.png")):
        _box(s1, tile_x, ty, tile_w, tile_h, fc=WHITE, ec=BORDER, lw=1.5, rounded=False)
        s1.shapes.add_picture(str(RENDERS_DIR / img_name), Inches(tile_x + 0.015), Inches(ty + 0.015), Inches(tile_w - 0.03), Inches(tile_h - 0.03))

    # =========================================================================
    # SLIDE 2: MOTIVATION & NATIVE EDITABLE R-S-R PREDICTOR-CORRECTOR PIPELINE
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, BG)
    _add_header(s2, "Coupling Articulated Robot Solvers with Implicit DER")

    # Top motivation card
    _box(s2, 0.50, 1.18, 12.333, 0.78, fc=HYDRO_BG, ec=HYDRO, lw=1.5, rounded=True)
    tb_mot = s2.shapes.add_textbox(Inches(0.68), Inches(1.26), Inches(11.97), Inches(0.62))
    tf_mot = tb_mot.text_frame
    tf_mot.word_wrap = True
    tf_mot.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_mot.margin_left = tf_mot.margin_right = tf_mot.margin_top = tf_mot.margin_bottom = 0
    pm = tf_mot.paragraphs[0]
    pm.line_spacing = 1.2
    _add_runs(
        pm,
        [
            ("Modern simulation platforms (", {"size": 14.5, "color": DARK}),
            ("Newton", {"size": 14.5, "bold": True, "color": NAVY}),
            (") couple specialized solvers (", {"size": 14.5, "color": DARK}),
            ("MuJoCo, Style3D, Kamino", {"size": 14.5, "bold": True, "color": NAVY}),
            (") instead of one monolithic engine. ", {"size": 14.5, "color": DARK}),
            ("Question:", {"size": 14.5, "bold": True, "color": NAVY}),
            (" How can we cleanly couple an articulated robot solver with a Discrete Elastic Rods (", {"size": 14.5, "color": DARK}),
            ("DER", {"size": 14.5, "bold": True, "color": NAVY}),
            (") solver?", {"size": 14.5, "color": DARK}),
        ],
    )

    # Left 3 concise cards
    _card_with_title_body(
        s2,
        0.50,
        2.12,
        5.30,
        1.48,
        "Large Inertia Mismatch",
        [("Rigid robot links (kg-scale) interacting with thin elastic rods (gram-scale) create stiff contact conditioning across heterogeneous timescales.", {"size": 13.5, "color": DARK})],
        fc=RIGID_BG,
        ec=RIGID,
        title_color=NAVY,
    )
    _card_with_title_body(
        s2,
        0.50,
        3.76,
        5.30,
        1.48,
        "Why Two-Way Coupling Matters",
        [("One-way coupling misses pulling tension, capstan friction, and slip push back directly on robot.", {"size": 13.5, "color": DARK})],
        fc=WHITE,
        ec=BORDER,
        title_color=NAVY,
    )
    _card_with_title_body(
        s2,
        0.50,
        5.40,
        5.30,
        1.48,
        "Coupling Interface",
        [
            ("Each contacting robot link appears inside the DER solve as a ", {"size": 13.5, "color": DARK}),
            ("6-DOF rigid proxy", {"size": 13.5, "bold": True, "color": DARK}),
            (" carrying effective articulated inertia ", {"size": 13.5, "color": DARK}),
            ("M", {"size": 13.5, "bold": True, "color": DARK}),
            ("b", {"size": 11.0, "bold": True, "sub": True, "color": DARK}),
            (" (via ", {"size": 13.5, "color": DARK}),
            ("J M", {"size": 13.5, "color": DARK}),
            ("−1", {"size": 10.5, "sup": True, "color": DARK}),
            (" J", {"size": 13.5, "color": DARK}),
            ("T", {"size": 10.5, "sup": True, "color": DARK}),
            (").", {"size": 13.5, "color": DARK}),
        ],
        fc=TEAL_BG,
        ec=TEAL,
        title_color=NAVY,
    )

    # Right: Native Editable Predictor-Corrector R-S-R Diagram
    _box(s2, 6.02, 2.12, 6.813, 4.76, fc=WHITE, ec=BORDER, lw=1.5, rounded=True)
    _box(s2, 6.24, 2.28, 6.373, 4.44, fc=RGBColor(0xF8, 0xFA, 0xFC), ec=BORDER, lw=1.25, rounded=True)
    _textbox(s2, 6.34, 2.38, 6.17, 0.34, "R – S – R Predictor–Corrector Step (Δt)", size=15.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # 1. Rigid Predictor R (Δt)
    _box(s2, 6.46, 2.82, 2.74, 0.96, fc=WHITE, ec=NAVY, lw=2.0, rounded=True)
    tb_r1 = s2.shapes.add_textbox(Inches(6.50), Inches(2.86), Inches(2.66), Inches(0.88))
    tf_r1 = tb_r1.text_frame
    tf_r1.word_wrap = True
    tf_r1.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_r1.margin_left = tf_r1.margin_right = Inches(0.03)
    tf_r1.margin_top = tf_r1.margin_bottom = Inches(0.02)
    p = tf_r1.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(2)
    _add_runs(p, [("1. Rigid Predictor R (Δt)", {"size": 13.5, "bold": True, "color": NAVY})])
    p2 = tf_r1.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_after = Pt(2)
    _add_runs(p2, [("MuJoCo joints & servos (lagged ", {"size": 10.6, "color": MUTED}), ("F", {"size": 10.6, "color": MUTED}), ("n−1", {"size": 8.2, "sup": True, "color": MUTED}), (")", {"size": 10.6, "color": MUTED})])
    p3 = tf_r1.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    _add_runs(p3, [("Predicted end pose ", {"size": 11.0, "bold": True, "color": HYDRO}), ("z", {"size": 11.0, "bold": True, "color": HYDRO}), ("pred", {"size": 8.5, "bold": True, "sub": True, "color": HYDRO})])

    # 3. Rigid Corrector R (Δt)
    _box(s2, 9.65, 2.82, 2.74, 0.96, fc=WHITE, ec=NAVY, lw=2.0, rounded=True)
    tb_r2 = s2.shapes.add_textbox(Inches(9.69), Inches(2.86), Inches(2.66), Inches(0.88))
    tf_r2 = tb_r2.text_frame
    tf_r2.word_wrap = True
    tf_r2.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_r2.margin_left = tf_r2.margin_right = Inches(0.03)
    tf_r2.margin_top = tf_r2.margin_bottom = Inches(0.02)
    p = tf_r2.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(2)
    _add_runs(p, [("3. Rigid Corrector R (Δt)", {"size": 13.5, "bold": True, "color": NAVY})])
    p2 = tf_r2.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_after = Pt(2)
    _add_runs(p2, [("Re-solve MuJoCo over Δt with ", {"size": 10.6, "color": MUTED}), ("F", {"size": 10.6, "color": MUTED}), ("n", {"size": 8.2, "sup": True, "color": MUTED})])
    p3 = tf_r2.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    _add_runs(p3, [("Same-step coupled state (no lag)", {"size": 11.0, "bold": True, "color": TEAL})])

    # Connector arrows (native straight lines with arrowheads + label pills)
    arr_down = s2.shapes.add_connector(1, Inches(7.83), Inches(3.78), Inches(7.83), Inches(4.74))
    arr_down.line.color.rgb = NAVY
    arr_down.line.width = Pt(2.6)
    _set_arrow_tip(arr_down)

    _box(s2, 6.46, 3.98, 2.74, 0.50, fc=WHITE, ec=NAVY, lw=1.25, rounded=True)
    tb_ad = s2.shapes.add_textbox(Inches(6.48), Inches(3.99), Inches(2.70), Inches(0.48))
    tf_ad = tb_ad.text_frame
    tf_ad.word_wrap = False
    tf_ad.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_ad.margin_left = tf_ad.margin_right = Inches(0.02)
    tf_ad.margin_top = tf_ad.margin_bottom = Inches(0.01)
    p = tf_ad.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(
        p,
        [
            ("Sync & Rewind ", {"size": 10.0, "bold": True, "color": NAVY}),
            ("F", {"size": 10.0, "bold": True, "color": NAVY}),
            ("n−1", {"size": 7.8, "bold": True, "sup": True, "color": NAVY}),
            (" (R → S)", {"size": 10.0, "bold": True, "color": NAVY}),
        ],
    )
    p2 = tf_ad.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    _add_runs(
        p2,
        [
            ("Pose, ", {"size": 9.4, "color": MUTED}),
            ("v", {"size": 9.4, "color": MUTED}),
            ("*", {"size": 7.4, "sup": True, "color": MUTED}),
            (", ", {"size": 9.4, "color": MUTED}),
            ("M", {"size": 9.4, "color": MUTED}),
            ("b", {"size": 7.4, "sub": True, "color": MUTED}),
            (" → 6-DOF Proxy", {"size": 9.4, "color": MUTED}),
        ],
    )

    arr_up = s2.shapes.add_connector(1, Inches(11.02), Inches(4.74), Inches(11.02), Inches(3.78))
    arr_up.line.color.rgb = TEAL
    arr_up.line.width = Pt(2.6)
    _set_arrow_tip(arr_up)

    _box(s2, 9.65, 3.98, 2.74, 0.50, fc=WHITE, ec=TEAL, lw=1.25, rounded=True)
    tb_au = s2.shapes.add_textbox(Inches(9.67), Inches(3.99), Inches(2.70), Inches(0.48))
    tf_au = tb_au.text_frame
    tf_au.word_wrap = False
    tf_au.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_au.margin_left = tf_au.margin_right = Inches(0.02)
    tf_au.margin_top = tf_au.margin_bottom = Inches(0.01)
    p = tf_au.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(p, [("Harvest Wrench (S → R)", {"size": 10.0, "bold": True, "color": TEAL_DARK})])
    p2 = tf_au.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    _add_runs(
        p2,
        [
            ("F", {"size": 9.2, "color": MUTED}),
            ("n", {"size": 7.2, "sup": True, "color": MUTED}),
            (" = M", {"size": 9.2, "color": MUTED}),
            ("b", {"size": 7.2, "sub": True, "color": MUTED}),
            (" (z", {"size": 9.2, "color": MUTED}),
            ("b", {"size": 7.2, "sub": True, "color": MUTED}),
            (" − z", {"size": 9.2, "color": MUTED}),
            ("pred", {"size": 7.2, "sub": True, "color": MUTED}),
            (") / Δt", {"size": 9.2, "color": MUTED}),
            ("2", {"size": 7.2, "sup": True, "color": MUTED}),
        ],
    )

    # 2. Implicit Soft Step S
    _box(s2, 6.46, 4.74, 5.93, 1.82, fc=HYDRO_BG, ec=HYDRO, lw=2.2, rounded=True)
    _textbox(s2, 6.58, 4.82, 5.70, 0.34, "2. Implicit Soft Step S (Δt)", size=16.0, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    inner_top = _box(s2, 6.72, 5.24, 5.41, 0.54, fc=WHITE, ec=HYDRO, lw=1.5, rounded=True)
    inner_top.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = inner_top.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(p, [("DER  +  Contact  +  Friction", {"size": 14.5, "bold": True, "color": INK})])

    inner_bot = _box(s2, 6.72, 5.88, 5.41, 0.52, fc=HYDRO_MID, ec=HYDRO, lw=1.4, rounded=True, dash=True)
    inner_bot.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = inner_bot.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(p, [("Solved jointly with 6-DOF proxy & hydroelastic contact pads", {"size": 11.2, "bold": True, "color": NAVY})])

    _add_footer(s2, 2)

    # =========================================================================
    # SLIDE 3: RIGID VS HYDROELASTIC PADS (CROSS-SECTION)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, BG)
    _add_header(s3, "Rigid vs Hydroelastic Contact", title_size=21.2)

    _box(s3, 0.50, 1.18, 12.333, 4.26, fc=WHITE, ec=BORDER, lw=1.5, rounded=True)
    _add_picture_fit(s3, FIGS_DIR / "slide3_contact_cross_section.png", 0.65, 1.28, 12.03, 4.06)

    _card_with_title_body(
        s3,
        0.50,
        5.60,
        6.04,
        1.26,
        "Rigid Point Contact Failure",
        [("When a thin rod sits on a wide rigid fingertip, contact collapses to one moving point that hops across edges.", {"size": 13.5, "color": DARK})],
        fc=RIGID_BG,
        ec=RIGID,
        title_color=NAVY,
    )
    _card_with_title_body(
        s3,
        6.79,
        5.60,
        6.04,
        1.26,
        "Hydroelastic Elastomer Pads",
        [
            ("Soft pad potential (", {"size": 13.5, "color": DARK}),
            ("E", {"size": 13.5, "italic": True, "color": DARK}),
            ("pad", {"size": 10.5, "sub": True, "color": DARK}),
            (" = ", {"size": 13.5, "color": DARK}),
            ("c", {"size": 13.5, "italic": True, "color": DARK}),
            (" δ", {"size": 13.5, "color": DARK}),
            ("5/2", {"size": 10.5, "sup": True, "color": DARK}),
            (") plus Hunt–Crossley damping distributes load smoothly across the contact arc.", {"size": 13.5, "color": DARK}),
        ],
        fc=HYDRO_BG,
        ec=HYDRO,
        title_color=NAVY,
    )
    _add_footer(s3, 3)

    # =========================================================================
    # SLIDE 4: DEMO 1 FRANKA PICK-AND-PLACE (ANIMATED GIF + FORCE CHATTER)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, BG)
    _add_header(s4, "Demo 1: FRANKA Pick-and-Place")

    _box(s4, 0.50, 1.18, 7.36, 5.70, fc=WHITE, ec=BORDER, lw=1.5, rounded=True)
    _add_picture_fit(s4, RENDERS_DIR / "franka_hydro_vs_rigid.gif", 0.62, 1.98, 7.12, 3.80)
    _textbox(
        s4,
        0.68,
        6.22,
        7.00,
        0.54,
        "IK planned pick-and-place.",
        size=12.5,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    _box(s4, 8.06, 1.18, 4.773, 4.30, fc=WHITE, ec=BORDER, lw=1.5, rounded=True)
    _add_picture_fit(s4, FIGS_DIR / "slide4_franka_chatter.png", 8.16, 1.26, 4.57, 4.14)

    for left_x, accent, lbl, val, sub in (
        (8.06, HYDRO, "HOLD GRIP RIPPLE (P2P)", "3.8× smaller", "1.8 mN vs. 6.8 mN baseline"),
        (10.533, TEAL, "RELATIVE HOLD CHATTER", "5.5× lower", "0.0052% vs. 0.0287% rigid"),
    ):
        _box(s4, left_x, 5.64, 2.30, 1.24, fc=WHITE, ec=BORDER, lw=1.25, rounded=True)
        _box(s4, left_x, 5.64, 2.30, 0.065, fc=accent, ec=None, lw=0, rounded=False)
        _textbox(s4, left_x + 0.12, 5.76, 2.06, 0.24, lbl, size=10.0, bold=True, color=MUTED, margin_lr=0.0)
        _textbox(s4, left_x + 0.12, 6.02, 2.06, 0.44, val, size=22.0, bold=True, color=accent, margin_lr=0.0)
        _textbox(s4, left_x + 0.12, 6.50, 2.06, 0.30, sub, size=10.5, color=MUTED, margin_lr=0.0)

    _add_footer(s4, 4)

    # =========================================================================
    # SLIDE 5: DEMO 2 MIDAS 720 FLAT WRAP ANIMATED GIF + STAGES
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, BG)
    _add_header(s5, "Demo 2: MIDAS Rope Wrap", title_size=22.0)

    _box(s5, 0.50, 1.18, 7.28, 5.70, fc=WHITE, ec=BORDER, lw=1.5, rounded=True)
    _add_picture_fit(s5, RENDERS_DIR / "midas_double_wrap.gif", 0.64, 1.28, 7.00, 5.04)

    stages = [
        ("1. Static Hold (0.0–0.4 s)", "Hand holds rope anchored to the wall."),
        ("2. 720° Turn (0.4–6.4 s)", "Hand circles the pole twice with a light grasp."),
        ("3. Clinch (6.4–7.5 s)", "Fingers tighten around the rope tightly."),
        (
            "4. Static Friction (7.5–8.1 s)",
            "Tension builds between the wall anchor and the closed hand, held firmly in place by static capstan friction.",
        ),
        (
            "5. Sliding Friction (8.2–9.6 s)",
            "Once the pull exceeds static friction, the filament slides free and elastically unwinds.",
        ),
    ]
    for i, (sk, sv) in enumerate(stages):
        sy = 1.18 + i * 0.97
        _box(s5, 7.98, sy, 4.853, 0.87, fc=WHITE, ec=BORDER, lw=1.25, rounded=True)
        _box(s5, 7.98, sy + 0.04, 0.075, 0.79, fc=BORDER, ec=None, lw=0, rounded=False)
        _textbox(s5, 8.15, sy + 0.07, 4.58, 0.28, sk, size=13.5, bold=True, color=NAVY, margin_lr=0.0)
        _textbox(s5, 8.15, sy + 0.35, 4.58, 0.48, sv, size=11.8, color=DARK, margin_lr=0.0)

    _add_footer(s5, 5)

    # =========================================================================
    # SLIDE 6: CONCISE CONCLUSION & FUTURE WORK
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, BG)
    _add_header(s6, "Summary & Next Steps")

    _box(s6, 0.50, 1.34, 12.333, 2.48, fc=HYDRO_BG, ec=HYDRO, lw=1.8, rounded=True)
    _textbox(s6, 0.84, 1.56, 11.65, 0.42, "Conclusion", size=20.0, bold=True, color=NAVY, margin_lr=0.0)
    tb_con = s6.shapes.add_textbox(Inches(0.84), Inches(2.08), Inches(11.65), Inches(1.56))
    tf_con = tb_con.text_frame
    tf_con.word_wrap = True
    tf_con.margin_left = tf_con.margin_right = tf_con.margin_top = tf_con.margin_bottom = 0
    pcon = tf_con.paragraphs[0]
    pcon.line_spacing = 1.32
    _add_runs(
        pcon,
        [
            (
                "Coupling an articulated MuJoCo robot with an implicit DER solver with a two-way 6-DOF proxy demonstrates the feasibility of thin-rod manipulation without a monolithic engine. Replacing rigid point contact with hydroelastic pads helps stabilize grasping and sliding during coupled contact events.",
                {"size": 18.0, "color": INK},
            )
        ],
    )

    _card_with_title_body(
        s6,
        0.50,
        4.10,
        5.98,
        2.62,
        "Dual-Arm Autonomous Manipulation",
        [
            (
                "Test whether dual-arm manipulation tasks are stable in this framework.",
                {"size": 16.5, "color": MUTED},
            )
        ],
        fc=WHITE,
        ec=BORDER,
        lw=1.6,
        title_color=NAVY,
        title_size=19.5,
        pad_x=0.30,
        pad_y=0.34,
    )
    _card_with_title_body(
        s6,
        6.853,
        4.10,
        5.98,
        2.62,
        "Real-to-Sim Analysis",
        [
            (
                "Run matched physical experiments on Franka and MIDAS hardware to identify exactly where our contact and friction assumptions break down.",
                {"size": 16.5, "color": DARK},
            )
        ],
        fc=TEAL_BG,
        ec=TEAL,
        lw=1.6,
        title_color=TEAL_DARK,
        title_size=19.5,
        pad_x=0.30,
        pad_y=0.34,
    )
    _add_footer(s6, 6)

    prs.save(str(OUT_PPTX))
    print(f"Saved editable PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes)")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
