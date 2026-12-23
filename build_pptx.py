"""
Build the Theme 9 (Sparse Matrix-Vector Multiplication in CSR) PowerPoint deck
using measured GPU results from benchmark_results.json and generated charts.
Strictly follows every requirement on Page 1 and Page 10 of the lab PDF.
"""

import json
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = os.path.dirname(__file__)
with open(os.path.join(BASE_DIR, "benchmark_results.json"), "r", encoding="utf-8") as f:
    DATA = json.load(f)

RESULTS = DATA["results"]
GPU_NAME = DATA["gpu_name"]

# Colors
C_NAVY = RGBColor(0x0F, 0x29, 0x4A)
C_NAVY_MID = RGBColor(0x1B, 0x36, 0x5D)
C_BLUE = RGBColor(0x25, 0x63, 0xEB)
C_BLUE_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_TEAL_SOFT = RGBColor(0xF0, 0xFD, 0xFA)
C_AMBER = RGBColor(0xB4, 0x53, 0x09)
C_AMBER_SOFT = RGBColor(0xFF, 0xFB, 0xEB)
C_CORAL = RGBColor(0xDC, 0x26, 0x26)
C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_CODE_BG = RGBColor(0x0F, 0x17, 0x2A)
C_CODE_FG = RGBColor(0xE2, 0xE8, 0xF0)

FONT_MAIN = "Segoe UI"
FONT_CODE = "Consolas"


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(slide, x, y, w, h, text="", font_size=12, bold=False, color=C_TEXT,
                font_name=FONT_MAIN, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_bullets(tf, items, font_size=11.5, color=C_TEXT, space_after=5):
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if lead:
            r1 = p.add_run()
            r1.text = "• " + lead + " "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
        r2 = p.add_run()
        r2.text = body if lead else "• " + body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(font_size)
        r2.font.bold = False
        r2.font.color.rgb = color


def add_header(slide, cp_num, title_text, subtitle_text):
    # Top navy bar
    add_rect(slide, 0, 0, 13.333, 0.88, C_NAVY)
    # Teal accent strip at bottom of header
    add_rect(slide, 0, 0.88, 13.333, 0.05, C_TEAL)

    # CP Pill
    pill = add_rect(slide, 0.4, 0.19, 1.55, 0.48, C_TEAL, rounded=True)
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"CHECKPOINT {cp_num}"
    r.font.name = FONT_MAIN
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = C_WHITE

    # Title
    add_textbox(slide, 2.1, 0.12, 7.6, 0.42, title_text, font_size=22, bold=True, color=C_WHITE)
    add_textbox(slide, 2.1, 0.50, 9.5, 0.30, subtitle_text, font_size=10.5, bold=False, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Theme badge top-right
    add_textbox(slide, 10.2, 0.24, 2.75, 0.35, "Theme 9: CSR SpMV", font_size=11, bold=True,
                color=RGBColor(0x93, 0xC5, 0xFD), align=PP_ALIGN.RIGHT)


def add_footer(slide, page_label):
    add_textbox(slide, 0.4, 7.16, 8.8, 0.26,
                f"CUDA Lab Evaluation • Theme 9 (CSR SpMV) • {GPU_NAME}",
                font_size=8.5, color=C_MUTED)
    add_textbox(slide, 11.4, 7.16, 1.53, 0.26, page_label,
                font_size=8.5, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT)


def add_code_box(slide, x, y, w, h, code_lines, title=None):
    add_rect(slide, x, y, w, h, C_CODE_BG, border_color=RGBColor(0x33, 0x41, 0x55), rounded=True)
    top_y = y + 0.08
    if title:
        add_textbox(slide, x + 0.12, y + 0.04, w - 0.24, 0.24, title,
                    font_size=8.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
        top_y = y + 0.28
    tb = add_textbox(slide, x + 0.12, top_y, w - 0.24, h - (top_y - y) - 0.05)
    tf = tb.text_frame
    for i, line in enumerate(code_lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.12
        r = p.add_run()
        r.text = line
        r.font.name = FONT_CODE
        r.font.size = Pt(9.5)
        r.font.color.rgb = C_CODE_FG


def style_cell(cell, text, font_size=10, bold=False, color=C_TEXT, bg_color=None, align=PP_ALIGN.CENTER):
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.05)
    cell.margin_right = Inches(0.05)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


# ===========================================================================
# Build Presentation
# ===========================================================================
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]


# ---------------------------------------------------------------------------
# SLIDE 1: TITLE SLIDE
# ---------------------------------------------------------------------------
s1 = prs.slides.add_slide(blank_layout)
set_slide_bg(s1, C_NAVY)
add_rect(s1, 0, 0, 0.22, 7.5, C_TEAL)
add_rect(s1, 0.22, 0, 13.113, 0.08, C_BLUE)

# Badge
b_shp = add_rect(s1, 0.85, 0.85, 3.85, 0.42, C_TEAL, rounded=True)
tf = b_shp.text_frame
tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]
p.alignment = PP_ALIGN.CENTER
r = p.add_run()
r.text = "CUDA LAB EVALUATION  •  THEME 9 OF 10"
r.font.name = FONT_MAIN
r.font.size = Pt(11.5)
r.font.bold = True
r.font.color.rgb = C_WHITE

add_textbox(s1, 0.85, 1.48, 11.6, 1.0,
            "Sparse Matrix-Vector Multiplication (CSR)",
            font_size=36, bold=True, color=C_WHITE)

add_textbox(s1, 0.85, 2.38, 11.5, 0.65,
            "Implementing Scalar & Vector CSR SpMV Kernels on GPU and Analyzing How Irregular Memory Access & Row Length Affect Performance",
            font_size=15, color=RGBColor(0xCB, 0xD5, 0xE1))

# Metadata Card
add_rect(s1, 0.85, 3.35, 11.6, 1.85, RGBColor(0x16, 0x35, 0x5E), border_color=RGBColor(0x33, 0x5C, 0x8E), rounded=True)
meta_items = [
    ("Name:", "[Your Name]", 1.15, 3.55),
    ("Roll No.:", "[Your Roll No.]", 7.1, 3.55),
    ("Theme No.:", "9 — Sparse Matrix-Vector Multiplication (CSR)", 1.15, 4.15),
    ("Submission Date:", "[Submission Date]", 7.1, 4.15),
    ("Hardware & Timing:", f"{GPU_NAME} (SM 8.6, 4 GB)  •  CUDA Events (10 warm-up + 100 runs avg)  •  CPU Float64 Verified", 1.15, 4.70),
]
for lbl, val, mx, my in meta_items:
    tb = add_textbox(s1, mx, my, 5.7 if mx > 2 else 11.0, 0.40)
    p = tb.text_frame.paragraphs[0]
    r1 = p.add_run()
    r1.text = lbl + "  "
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(12.5)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
    r2 = p.add_run()
    r2.text = val
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(12.5)
    r2.font.color.rgb = C_WHITE

# 5-Checkpoint Roadmap Strip
add_textbox(s1, 0.85, 5.48, 11.6, 0.30, "5 EVALUATION CHECKPOINTS",
            font_size=10.5, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
cps = [
    ("CP 1", "Sparse formats\n(4×4 CSR example)"),
    ("CP 2", "Scalar CSR kernel\n(1 thread / row)"),
    ("CP 3", "Vector CSR kernel\n(1 warp / row)"),
    ("CP 4", "Results table\n(GB/s & GFLOP/s)"),
    ("CP 5", "Analysis\n(Skew & row length)"),
]
for idx, (cp_code, cp_desc) in enumerate(cps):
    cx = 0.85 + idx * 2.36
    add_rect(s1, cx, 5.85, 2.20, 1.02, RGBColor(0x1E, 0x43, 0x73), border_color=C_TEAL, border_pt=1.0, rounded=True)
    add_textbox(s1, cx + 0.1, 5.93, 2.0, 0.28, cp_code, font_size=11.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(s1, cx + 0.1, 6.22, 2.0, 0.56, cp_desc, font_size=10.5, color=C_WHITE)


# ---------------------------------------------------------------------------
# SLIDE 2: CP 1 — SPARSE FORMATS
# ---------------------------------------------------------------------------
s2 = prs.slides.add_slide(blank_layout)
set_slide_bg(s2, C_BG)
add_header(s2, 1, "Sparse formats", "Why store only non-zeros and how Compressed Sparse Row (CSR) encodes a 4×4 matrix")
add_footer(s2, "Slide 2 / 6  •  CP 1")

# Left Card: Theory + CSR Arrays + Short Syntax
add_rect(s2, 0.4, 1.12, 5.95, 5.90, C_WHITE, border_color=C_BORDER, rounded=True)
add_textbox(s2, 0.6, 1.25, 5.55, 0.34, "Why Store Only Non-Zeros?", font_size=15, bold=True, color=C_NAVY)

tb_why = add_textbox(s2, 0.6, 1.62, 5.55, 1.45)
add_bullets(tb_why.text_frame, [
    ("Avoid Wasted Memory:", "Real sparse matrices (graphs, FEM grids, embeddings) are >99% zeros. A dense N×N matrix needs O(N²) bytes, while CSR needs only O(nnz + N)."),
    ("Avoid Wasted Bandwidth:", "SpMV (y = A·x) is memory-bound. Skipping zeros prevents fetching zero entries and performing useless 0 × x[j] multiplications."),
], font_size=11, space_after=6)

add_textbox(s2, 0.6, 3.12, 5.55, 0.32, "The Three CSR Arrays", font_size=14, bold=True, color=C_NAVY)
tb_arr = add_textbox(s2, 0.6, 3.48, 5.55, 1.85)
add_bullets(tb_arr.text_frame, [
    ("values[nnz]:", "Non-zero entries stored consecutively row by row."),
    ("col_idx[nnz]:", "Column index of each entry in values[]."),
    ("row_ptr[N + 1]:", "Starting index of row r in values[]/col_idx[]. Row r spans [row_ptr[r], row_ptr[r+1]), with row_ptr[N] = nnz."),
], font_size=11, space_after=6)

add_code_box(s2, 0.6, 5.38, 5.55, 1.42, [
    "// Core CSR dot product for row r:",
    "for (int j = row_ptr[r]; j < row_ptr[r + 1]; ++j)",
    "    sum += values[j] * x[col_idx[j]];",
    "y[r] = sum;"
], title="SHORT SYNTAX: INDEXING ROW r")

# Right Card: 4x4 Worked Example
add_rect(s2, 6.55, 1.12, 6.38, 5.90, C_WHITE, border_color=C_BORDER, rounded=True)
add_textbox(s2, 6.75, 1.25, 5.98, 0.34, "Worked 4×4 Matrix Example (nnz = 6 / 16 = 37.5%)",
            font_size=14.5, bold=True, color=C_NAVY)

# 4x4 matrix table
mat_shape = s2.shapes.add_table(5, 5, Inches(6.75), Inches(1.68), Inches(3.25), Inches(2.10))
tbl = mat_shape.table
col_w = [0.65, 0.65, 0.65, 0.65, 0.65]
for i, cw in enumerate(col_w):
    tbl.columns[i].width = Inches(cw)

headers_4x4 = ["A", "c0", "c1", "c2", "c3"]
for c_idx, h in enumerate(headers_4x4):
    style_cell(tbl.cell(0, c_idx), h, font_size=10, bold=True, color=C_WHITE, bg_color=C_NAVY)

rows_4x4 = [
    ["r0", "10", "0",  "20", "0"],
    ["r1", "0",  "30", "0",  "0"],
    ["r2", "40", "0",  "0",  "50"],
    ["r3", "0",  "0",  "60", "0"],
]
for r_idx, row_vals in enumerate(rows_4x4, start=1):
    style_cell(tbl.cell(r_idx, 0), row_vals[0], font_size=10, bold=True, color=C_NAVY, bg_color=RGBColor(0xE2, 0xE8, 0xF0))
    for c_idx in range(1, 5):
        v = row_vals[c_idx]
        nz = (v != "0")
        style_cell(tbl.cell(r_idx, c_idx), v, font_size=11, bold=nz,
                   color=C_BLUE if nz else RGBColor(0x94, 0xA3, 0xB8),
                   bg_color=C_BLUE_SOFT if nz else C_WHITE)

# Right side of 4x4 card: vector x & output y verification
add_rect(s2, 10.18, 1.68, 2.55, 2.10, C_TEAL_SOFT, border_color=C_TEAL, rounded=True)
add_textbox(s2, 10.30, 1.76, 2.30, 0.30, "SpMV Check (y = A · x)", font_size=11, bold=True, color=C_TEAL)
add_textbox(s2, 10.30, 2.10, 2.30, 1.60,
            "x = [1, 2, 3, 4]ᵀ\n\n"
            "r0: 10(1)+20(3) = 70\n"
            "r1: 30(2) = 60\n"
            "r2: 40(1)+50(4) = 240\n"
            "r3: 60(3) = 180\n"
            "CPU = GPU Exact Match",
            font_size=10, color=C_TEXT)

# CSR Arrays visualization table
add_textbox(s2, 6.75, 3.92, 5.98, 0.30, "Resulting CSR Representation (3 Compact 1D Arrays)",
            font_size=12.5, bold=True, color=C_NAVY)

csr_tbl_shp = s2.shapes.add_table(4, 7, Inches(6.75), Inches(4.28), Inches(5.98), Inches(1.82))
ct = csr_tbl_shp.table
ct.columns[0].width = Inches(1.48)
for i in range(1, 7):
    ct.columns[i].width = Inches(0.75)

csr_rows = [
    ("index j",      ["0", "1", "2", "3", "4", "5"], C_NAVY, C_WHITE),
    ("values[6]",    ["10", "20", "30", "40", "50", "60"], C_BLUE_SOFT, C_NAVY),
    ("col_idx[6]",   ["0", "2", "1", "0", "3", "2"], C_WHITE, C_TEXT),
    ("row_ptr[5]",   ["0", "2", "3", "5", "6", "—"], C_AMBER_SOFT, C_AMBER),
]
for r_i, (label, vals, bg_c, fg_c) in enumerate(csr_rows):
    style_cell(ct.cell(r_i, 0), label, font_size=10, bold=True,
               color=C_WHITE if r_i == 0 else C_NAVY,
               bg_color=C_NAVY if r_i == 0 else RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.LEFT)
    for c_i, val in enumerate(vals, start=1):
        style_cell(ct.cell(r_i, c_i), val, font_size=10.5, bold=(r_i in (0, 1, 3)),
                   color=fg_c, bg_color=bg_c)

add_rect(s2, 6.75, 6.24, 5.98, 0.60, C_BLUE_SOFT, border_color=C_BLUE, rounded=True)
add_textbox(s2, 6.88, 6.30, 5.72, 0.48,
            "Row span example: Row 2 reads indices [row_ptr[2], row_ptr[3]) = [3, 5) → values {40, 50} at cols {0, 3}.",
            font_size=10.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------------------
# SLIDE 3: CP 2 — SCALAR CSR KERNEL
# ---------------------------------------------------------------------------
s3 = prs.slides.add_slide(blank_layout)
set_slide_bg(s3, C_BG)
add_header(s3, 2, "Scalar CSR kernel", "One thread per row: simple mapping, uncoalesced reads, and measured RTX 3050 timings")
add_footer(s3, "Slide 3 / 6  •  CP 2")

# Left Column: Concept + Diagram + Code
add_rect(s3, 0.4, 1.12, 5.95, 5.90, C_WHITE, border_color=C_BORDER, rounded=True)
add_textbox(s3, 0.6, 1.24, 5.55, 0.34, "How Scalar CSR Works (1 Thread / Row)", font_size=14.5, bold=True, color=C_NAVY)

tb_sc = add_textbox(s3, 0.6, 1.62, 5.55, 1.85)
add_bullets(tb_sc.text_frame, [
    ("Thread Mapping:", "Each CUDA thread computes one row index (row = blockIdx.x * blockDim.x + threadIdx.x, blockDim = 256)."),
    ("Independent Loop:", "Thread loops sequentially from row_ptr[row] to row_ptr[row+1] using a private register sum—no warp sync needed."),
    ("Memory Issue:", "Thread 0 reads row 0 while Thread 1 reads row 1 at a distant row_ptr[1] offset → uncoalesced global loads."),
], font_size=10.8, space_after=5)

# Small visual diagram: 1 thread per row
add_rect(s3, 0.6, 3.55, 5.55, 1.38, C_BLUE_SOFT, border_color=C_BLUE, rounded=True)
add_textbox(s3, 0.72, 3.60, 5.30, 0.25, "THREAD-TO-ROW MAPPING (WARP = 32 THREADS)", font_size=9, bold=True, color=C_BLUE)
for idx, (t_lbl, r_lbl, span_lbl) in enumerate([
    ("Thread 0", "Row 0", "[0 .. 8)"),
    ("Thread 1", "Row 1", "[8 .. 16)"),
    ("Thread 2", "Row 2", "[16 .. 24)"),
    ("Thread 31", "Row 31", "[248 .. 4344)"),
]):
    bx = 0.74 + idx * 1.34
    add_rect(s3, bx, 3.92, 1.24, 0.36, C_NAVY, rounded=True)
    add_textbox(s3, bx, 3.94, 1.24, 0.32, t_lbl, font_size=9, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s3, bx, 4.34, 1.24, 0.48, C_WHITE, border_color=C_CORAL if idx == 3 else C_BLUE, rounded=True)
    add_textbox(s3, bx, 4.36, 1.24, 0.44, f"{r_lbl}\n{span_lbl}", font_size=8.5,
                bold=(idx == 3), color=C_CORAL if idx == 3 else C_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

add_code_box(s3, 0.6, 5.05, 5.55, 1.80, [
    "int row = blockIdx.x * blockDim.x + threadIdx.x;",
    "if (row < num_rows) {",
    "    float sum = 0.0f;",
    "    for (int j = row_ptr[row]; j < row_ptr[row+1]; ++j)",
    "        sum += values[j] * x[col_idx[j]];",
    "    y[row] = sum;",
    "}"
], title="SHORT SYNTAX: SCALAR CSR KERNEL")

# Right Column: Measured Chart + Compact Timing Table
add_rect(s3, 6.55, 1.12, 6.38, 5.90, C_WHITE, border_color=C_BORDER, rounded=True)
add_textbox(s3, 6.75, 1.24, 5.98, 0.34, "Measured Scalar CSR Times (RTX 3050, CUDA Events)",
            font_size=14, bold=True, color=C_NAVY)

s3.shapes.add_picture(os.path.join(BASE_DIR, "chart_cp2_scalar.png"), Inches(6.72), Inches(1.62), width=Inches(6.04))

# Timing summary table
sc_tbl_shp = s3.shapes.add_table(6, 5, Inches(6.72), Inches(4.92), Inches(6.04), Inches(1.92))
st = sc_tbl_shp.table
for i, w in enumerate([1.65, 1.15, 0.98, 1.13, 1.13]):
    st.columns[i].width = Inches(w)

sc_hdr = ["Test Matrix", "Size (N)", "CPU (ms)", "Scalar (ms)", "Speedup/CPU"]
for c_i, h in enumerate(sc_hdr):
    style_cell(st.cell(0, c_i), h, font_size=9.5, bold=True, color=C_WHITE, bg_color=C_NAVY)

for r_i, rec in enumerate(RESULTS, start=1):
    bg = C_WHITE if r_i % 2 == 1 else C_BG
    sp_cpu = rec["cpu_ms"] / rec["scalar_ms"]
    vals = [
        rec["label"],
        f"{rec['rows']:,}",
        f"{rec['cpu_ms']:.2f}",
        f"{rec['scalar_ms']:.4f}",
        f"{sp_cpu:.1f}×",
    ]
    for c_i, val in enumerate(vals):
        style_cell(st.cell(r_i, c_i), val, font_size=9.2, bold=(c_i in (0, 3)),
                   color=C_BLUE if c_i == 3 else C_TEXT, bg_color=bg,
                   align=PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER)


# ---------------------------------------------------------------------------
# SLIDE 4: CP 3 — VECTOR CSR KERNEL
# ---------------------------------------------------------------------------
s4 = prs.slides.add_slide(blank_layout)
set_slide_bg(s4, C_BG)
add_header(s4, 3, "Vector CSR kernel", "One warp per row with __shfl_down_sync warp reduction for coalesced global reads")
add_footer(s4, "Slide 4 / 6  •  CP 3")

# Left Column: Theory + Warp Diagram + Short Syntax
add_rect(s4, 0.4, 1.12, 5.95, 5.90, C_WHITE, border_color=C_BORDER, rounded=True)
add_textbox(s4, 0.6, 1.24, 5.55, 0.34, "How Vector CSR Improves Memory & Parallelism", font_size=14.2, bold=True, color=C_NAVY)

tb_vc = add_textbox(s4, 0.6, 1.62, 5.55, 1.95)
add_bullets(tb_vc.text_frame, [
    ("1 Warp (32 Threads) / Row:", "warp_id = global_tid >> 5 assigns 32 lanes (8 warps per 256-thread block) to collaboratively process one row."),
    ("Coalesced Global Reads:", "Lanes step by 32 (j = row_start + lane; j += 32), so adjacent lanes load adjacent values[j] and col_idx[j] in 128B cache lines."),
    ("Register Warp Reduction:", "__shfl_down_sync reduces 32 partial sums in 5 steps (offsets 16,8,4,2,1) with zero shared memory or __syncthreads()."),
], font_size=10.6, space_after=5)

# Visual warp collaboration strip
add_rect(s4, 0.6, 3.62, 5.55, 1.28, C_TEAL_SOFT, border_color=C_TEAL, rounded=True)
add_textbox(s4, 0.72, 3.67, 5.30, 0.24, "WARP-LEVEL COLLABORATION ON ROW r (1 WARP = 32 LANES)", font_size=8.8, bold=True, color=C_TEAL)
for idx, txt in enumerate(["Lane 0\nj=start+0,+32", "Lane 1\nj=start+1,+32", "...", "Lane 31\nj=start+31,+32", "Shuffle Sum\n→ y[warp_id]"]):
    bx = 0.72 + idx * 1.07
    fill_c = C_NAVY if idx == 4 else C_WHITE
    txt_c = C_WHITE if idx == 4 else C_NAVY
    add_rect(s4, bx, 3.98, 1.00, 0.78, fill_c, border_color=C_TEAL, rounded=True)
    add_textbox(s4, bx, 4.02, 1.00, 0.70, txt, font_size=8.2, bold=(idx == 4), color=txt_c, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

add_code_box(s4, 0.6, 5.02, 5.55, 1.84, [
    "for (int j = row_start + lane; j < row_end; j += 32)",
    "    sum += values[j] * x[col_idx[j]];",
    "for (int off = 16; off > 0; off >>= 1)",
    "    sum += __shfl_down_sync(0xffffffff, sum, off);",
    "if (lane == 0) y[warp_id] = sum;"
], title="SHORT SYNTAX: VECTOR CSR + WARP SHUFFLE")

# Right Column: Comparison Chart + Key Findings
add_rect(s4, 6.55, 1.12, 6.38, 5.90, C_WHITE, border_color=C_BORDER, rounded=True)
add_textbox(s4, 6.75, 1.24, 5.98, 0.34, "Scalar vs. Vector CSR Time (Measured on RTX 3050)",
            font_size=14, bold=True, color=C_NAVY)

s4.shapes.add_picture(os.path.join(BASE_DIR, "chart_cp3_comparison.png"), Inches(6.72), Inches(1.62), width=Inches(6.04))

r_short, r_med, r_long, r_vlong, r_skew = RESULTS
peak_vec_gbs = max(r["vector_gbs"] for r in RESULTS)
min_sc_gbs = min(r["scalar_gbs"] for r in RESULTS)
max_sc_gbs = max(r["scalar_gbs"] for r in RESULTS)
short_sc_vs_vec = r_short["vector_ms"] / r_short["scalar_ms"]

add_rect(s4, 6.75, 4.92, 5.98, 1.92, C_BG, border_color=C_BORDER, rounded=True)
add_textbox(s4, 6.90, 5.00, 5.70, 0.28, "What Vector CSR Improved (and Where It Pays Off)", font_size=12, bold=True, color=C_NAVY)
tb_imp = add_textbox(s4, 6.90, 5.30, 5.70, 1.48)
add_bullets(tb_imp.text_frame, [
    ("Long Rows (512 & 2048 nnz):", f"{r_long['vector_vs_scalar_speedup']:.2f}× and {r_vlong['vector_vs_scalar_speedup']:.2f}× faster ({r_long['vector_ms']:.4f} ms & {r_vlong['vector_ms']:.4f} ms), pushing memory bandwidth to {peak_vec_gbs:.1f} GB/s."),
    ("Skewed Hubs (4096 nnz):", f"{r_skew['vector_vs_scalar_speedup']:.2f}× faster ({r_skew['vector_ms']:.4f} ms vs {r_skew['scalar_ms']:.4f} ms) by splitting hub rows across 32 warp lanes."),
    ("Very Short Rows (8 nnz):", f"{r_short['vector_vs_scalar_speedup']:.2f}× slower ({r_short['vector_ms']:.4f} ms vs {r_short['scalar_ms']:.4f} ms) because 24 of 32 lanes in each warp sit idle."),
], font_size=10.3, space_after=4)


# ---------------------------------------------------------------------------
# SLIDE 5: CP 4 — RESULTS TABLE
# ---------------------------------------------------------------------------
s5 = prs.slides.add_slide(blank_layout)
set_slide_bg(s5, C_BG)
add_header(s5, 4, "Results table", "Matrix size, non-zeros, CUDA-event latency, effective bandwidth (GB/s), and GFLOP/s")
add_footer(s5, "Slide 5 / 6  •  CP 4")

# GPU & Input Specification Banner (required by Page 1)
add_rect(s5, 0.4, 1.04, 12.533, 0.40, C_NAVY_MID, rounded=True)
add_textbox(s5, 0.55, 1.08, 12.23, 0.32,
            f"GPU: {GPU_NAME} (SM 8.6, 4096 MiB)   |   Block Size: 256   |   Timing: CUDA Events (Avg of 100 runs after 10 warm-up)   |   CPU Ref Verified (Err ≤ 1.9e-4)",
            font_size=10, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

# Full Benchmark Table
res_tbl_shp = s5.shapes.add_table(6, 12, Inches(0.4), Inches(1.52), Inches(12.533), Inches(2.55))
rt = res_tbl_shp.table
col_widths = [1.55, 1.15, 1.05, 0.88, 0.96, 0.88, 0.92, 0.96, 0.88, 0.92, 0.88, 1.503]
for i, cw in enumerate(col_widths):
    rt.columns[i].width = Inches(cw)

headers = [
    "Matrix\n(Sparsity)", "Size\n(N × N)", "Non-Zeros\n(nnz)", "CPU Ref\n(ms)",
    "Scalar\n(ms)", "Scalar\nGB/s", "Scalar\nGFLOP/s",
    "Vector\n(ms)", "Vector\nGB/s", "Vector\nGFLOP/s",
    "Speedup\n(Vec/Sc)", "Max Err\nvs CPU"
]
for c_i, h in enumerate(headers):
    hdr_bg = C_BLUE if c_i in (4, 5, 6) else (C_TEAL if c_i in (7, 8, 9) else C_NAVY)
    style_cell(rt.cell(0, c_i), h, font_size=8.8, bold=True, color=C_WHITE, bg_color=hdr_bg)

for r_i, rec in enumerate(RESULTS, start=1):
    bg = C_WHITE if r_i % 2 == 1 else C_BG
    sp = rec["vector_vs_scalar_speedup"]
    max_e = max(rec["scalar_max_err"], rec["vector_max_err"])
    row_cells = [
        f"{rec['label']}\n({rec['sparsity_pct']:.2f}%)",
        f"{rec['rows']:,}²",
        f"{rec['nnz']:,}",
        f"{rec['cpu_ms']:.2f}",
        f"{rec['scalar_ms']:.4f}",
        f"{rec['scalar_gbs']:.1f}",
        f"{rec['scalar_gflops']:.2f}",
        f"{rec['vector_ms']:.4f}",
        f"{rec['vector_gbs']:.1f}",
        f"{rec['vector_gflops']:.2f}",
        f"{sp:.2f}×",
        f"Sc: {rec['scalar_max_err']:.1e}\nVec: {rec['vector_max_err']:.1e}",
    ]
    for c_i, val in enumerate(row_cells):
        col_txt = C_TEXT
        bld = (c_i in (0, 10))
        if c_i in (4, 5, 6):
            col_txt = C_BLUE
        elif c_i in (7, 8, 9):
            col_txt = C_TEAL
        elif c_i == 10:
            col_txt = C_TEAL if sp >= 1.0 else C_CORAL
        style_cell(rt.cell(r_i, c_i), val, font_size=8.5, bold=bld, color=col_txt, bg_color=bg,
                   align=PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER)

# Embedded Dual Chart below table
add_rect(s5, 0.4, 4.16, 12.533, 2.55, C_WHITE, border_color=C_BORDER, rounded=True)
s5.shapes.add_picture(os.path.join(BASE_DIR, "chart_cp4_perf.png"), Inches(0.65), Inches(4.20), width=Inches(12.0))

# Formula & verification note
add_textbox(s5, 0.4, 6.76, 12.533, 0.34,
            "Formulas: GFLOP/s = (2 × nnz) / (time_s × 10⁹)   •   Effective GB/s = (12×nnz + 8×N + 4) / (time_s × 10⁹)   •   All 5 GPU outputs verified against CPU before timing.",
            font_size=9.2, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)


# ---------------------------------------------------------------------------
# SLIDE 6: CP 5 — ANALYSIS
# ---------------------------------------------------------------------------
s6 = prs.slides.add_slide(blank_layout)
set_slide_bg(s6, C_BG)
add_header(s6, 5, "Analysis", "Load imbalance, uncoalesced access, short vs. long rows, and industry applications")
add_footer(s6, "Slide 6 / 6  •  CP 5")

# Left Column: 3 Analysis Cards
cards_cp5 = [
    ("1. Uncoalesced Global Memory Access",
     f"In Scalar CSR, 32 threads in a warp start at distant offsets row_ptr[r]..row_ptr[r+31] and stride across unrelated rows. Each step triggers scattered cache-line fetches, capping bandwidth at {min_sc_gbs:.0f}–{max_sc_gbs:.0f} GB/s. Vector CSR reads consecutive elements across 32 lanes, reaching {peak_vec_gbs:.1f} GB/s.",
     C_BLUE_SOFT, C_BLUE, 1.12, 1.85),
    ("2. Load Imbalance Between Rows",
     f"In our Skewed matrix (98% 8-nnz rows + 2% 4096-nnz hub rows), a single hub row traps 31 sibling threads in the same Scalar warp idle for 4,088 extra iterations—crashing Scalar throughput to {r_skew['scalar_gbs']:.1f} GB/s. Vector CSR assigns the whole warp to each hub row, achieving a {r_skew['vector_vs_scalar_speedup']:.2f}× speedup.",
     C_AMBER_SOFT, C_AMBER, 3.09, 1.85),
    ("3. Which Kernel Suits Short vs. Long Rows?",
     f"• Short rows (avg nnz < 32, e.g., 8 nnz/row): Scalar CSR wins ({short_sc_vs_vec:.2f}× faster than Vector). Vector CSR wastes 24/32 warp lanes and launches 32× more warps.\n• Long / skewed rows (avg nnz ≥ 32, or hub rows): Vector CSR wins ({r_med['vector_vs_scalar_speedup']:.2f}×–{r_skew['vector_vs_scalar_speedup']:.2f}× faster) via coalesced reads and warp-level shuffle reduction.",
     C_TEAL_SOFT, C_TEAL, 5.06, 1.96),
]

for title, body, bg_c, bd_c, cy, ch in cards_cp5:
    add_rect(s6, 0.4, cy, 6.20, ch, bg_c, border_color=bd_c, rounded=True)
    add_textbox(s6, 0.58, cy + 0.08, 5.84, 0.30, title, font_size=12.5, bold=True, color=C_NAVY)
    add_textbox(s6, 0.58, cy + 0.40, 5.84, ch - 0.48, body, font_size=10.3, color=C_TEXT)

# Right Column: Speedup Chart + Industry Use Card
add_rect(s6, 6.80, 1.12, 6.13, 3.72, C_WHITE, border_color=C_BORDER, rounded=True)
s6.shapes.add_picture(os.path.join(BASE_DIR, "chart_cp5_speedup.png"), Inches(6.95), Inches(1.22), width=Inches(5.82))

add_rect(s6, 6.80, 4.98, 6.13, 2.04, C_NAVY_MID, border_color=C_TEAL, border_pt=1.5, rounded=True)
add_textbox(s6, 7.00, 5.08, 5.73, 0.32, "Industry Use: Graph Analytics & Graph Neural Networks (GNNs)",
            font_size=12.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
add_textbox(s6, 7.00, 5.44, 5.73, 1.48,
            f"Social graphs, PageRank, and GNN message passing (e.g., PyTorch Geometric / DGL) represent adjacency matrices in CSR format. Real graphs are power-law skewed (millions of low-degree nodes plus high-degree hub nodes), where warp-level or adaptive CSR kernels prevent warp stalls—mirroring our {r_skew['vector_vs_scalar_speedup']:.2f}× hub speedup.",
            font_size=10.5, color=C_WHITE)

out_pptx = os.path.join(BASE_DIR, "Theme9_SpMV_CSR_Slides.pptx")
prs.save(out_pptx)
print(f"Presentation saved to: {out_pptx}")
