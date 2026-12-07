"""Export docs/Bao_Cao_Do_An_Co_So_2_v1.md to a publication-ready A4 Microsoft Word report (.docx).

Formatting specifications:
    - Paper: A4 (21.0 cm x 29.7 cm), Margins: Left 3.0 cm, Right 2.0 cm, Top 2.5 cm, Bottom 2.5 cm
    - Font: Unified Times New Roman, 13 pt body, 1.5 line spacing, Justify alignment
    - Framed academic cover page with double navy border (#1B365D) and placeholders for School/Advisor
    - Automatic Word Table of Contents (TOC field) with auto-update flag + footer page numbering
    - Clean Unicode/styled mathematical expressions (zero raw LaTeX tokens or Mermaid blocks)
    - Styled tables with Navy (#1B365D) white-bold headers, repeating headers, no row splits, fit to 16.0 cm
    - All 16 300-dpi charts + 03_system_architecture.png embedded centered with bold-italic captions

Outputs:
    docs/Bao_Cao_Do_An_Co_So_2_v1.docx
"""

from __future__ import annotations

import re
from pathlib import Path
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_MD = PROJECT_ROOT / "docs" / "Bao_Cao_Do_An_Co_So_2_v1.md"
OUTPUT_DOCX = PROJECT_ROOT / "docs" / "Bao_Cao_Do_An_Co_So_2_v1.docx"
ARCH_DIAGRAM = PROJECT_ROOT / "reports" / "figures" / "03_system_architecture.png"

NAVY_HEX = "1B365D"
SLATE_BLUE_HEX = "244876"
ZEBRA_HEX = "F4F7FA"
CODE_BG_HEX = "F1F5F9"
FORMULA_BG_HEX = "F8FAFC"
BORDER_GRAY_HEX = "CBD5E1"

NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
SLATE_BLUE_RGB = RGBColor(0x24, 0x48, 0x76)
BODY_RGB = RGBColor(0x11, 0x18, 0x27)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)


# ---------------------------------------------------------------------------
# Curated Display Math & Inline LaTeX -> Clean Unicode Math Converter
# ---------------------------------------------------------------------------
DISPLAY_FORMULA_MAP: dict[str, str] = {
    r"W(t) = W_{\infty} \cdot \exp\left(-\exp\left(-k \cdot (t - t_0)\right)\right)": (
        "W(t) = W∞ · exp(−exp(−k · (t − t₀)))"
    ),
    r"F_{\text{bird}}(t) = c_m \cdot \left(\frac{W(t)}{1000}\right)^{0.75} + c_g \cdot \Delta W(t)": (
        "F_bird(t) = c_m · (W(t) / 1000)^0,75 + c_g · ΔW(t)"
    ),
    r"\text{THI} = 0.8 \cdot T + \frac{RH}{100} \cdot (T - 14.4) + 46.4": (
        "THI = 0,8 · T + (RH / 100) · (T − 14,4) + 46,4"
    ),
    r"\hat{y}_{i,t} = f\left(\mathbf{x}_{i,t},\, \mathcal{H}_{i,<t}\right) \in \mathbb{R}_{\ge 0}": (
        "ŷᵢ,ₜ = f(xᵢ,ₜ, Hᵢ,<ₜ) ∈ ℝ≥0"
    ),
    r"\mathcal{L}_{\text{Ridge}}(\mathbf{w}) = \sum_{i=1}^{n} (y_i - \mathbf{w}^T \mathbf{x}_i)^2 + \lambda \|\mathbf{w}\|_2^2, \qquad \mathbf{w}^* = (\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}": (
        "L_Ridge(w) = ∑ᵢ₌₁ⁿ (yᵢ − wᵀxᵢ)² + λ‖w‖₂²,      w* = (XᵀX + λI)⁻¹ Xᵀy"
    ),
    r"\hat{y}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x})": (
        "ŷ(x) = (1 / B) · ∑_(b=1..B) T_b(x)"
    ),
    r"\min_{j, s} \left[ \sum_{\mathbf{x}_i \in R_1(j,s)} (y_i - \bar{y}_{R_1})^2 + \sum_{\mathbf{x}_i \in R_2(j,s)} (y_i - \bar{y}_{R_2})^2 \right]": (
        "min_(j, s) [ ∑_(xᵢ ∈ R₁(j,s)) (yᵢ − ȳ_R₁)²  +  ∑_(xᵢ ∈ R₂(j,s)) (yᵢ − ȳ_R₂)² ]"
    ),
    r"w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad \text{Gain} = \frac{1}{2}\left[\frac{(\sum_{i \in I_L} g_i)^2}{\sum_{i \in I_L} h_i + \lambda} + \frac{(\sum_{i \in I_R} g_i)^2}{\sum_{i \in I_R} h_i + \lambda} - \frac{(\sum_{i \in I} g_i)^2}{\sum_{i \in I} h_i + \lambda}\right] - \gamma": (
        "wⱼ* = −(∑_(i ∈ Iⱼ) gᵢ) / (∑_(i ∈ Iⱼ) hᵢ + λ)\n"
        "Gain = (1/2) · [ (∑_(i ∈ I_L) gᵢ)² / (∑_(i ∈ I_L) hᵢ + λ)  +  "
        "(∑_(i ∈ I_R) gᵢ)² / (∑_(i ∈ I_R) hᵢ + λ)  −  "
        "(∑_(i ∈ I) gᵢ)² / (∑_(i ∈ I) hᵢ + λ) ] − γ"
    ),
    r"f(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j, \qquad \phi_j = \sum_{S \subseteq N \setminus \{j\}} \frac{|S|!\,(M - |S| - 1)!}{M!}\left[f_{S \cup \{j\}}(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S)\right]": (
        "f(x) = φ₀ + ∑_(j=1..M) φⱼ\n"
        "φⱼ = ∑_(S ⊆ N \\ {j}) [ |S|!(M − |S| − 1)! / M! ] · [ f_(S ∪ {j})(x_(S ∪ {j})) − f_S(x_S) ]"
    ),
    r"y_{\text{bird}} = \frac{\text{feed\_consumption\_kg} \times 1000}{\text{flock\_size}} \quad (\text{g/con/ngày})": (
        "y_bird = (feed_consumption_kg × 1000) / flock_size   (g/con/ngày)"
    ),
    r"\hat{Y} = \frac{\hat{y}_{\text{bird}} \times \text{flock\_size}}{1000} \quad (\text{kg/ngày})": (
        "Ŷ = (ŷ_bird × flock_size) / 1000   (kg/ngày)"
    ),
}

INLINE_EXACT_MAP: dict[str, str] = {
    r"(W(t)/1000)^{0.75}": "(W(t) / 1000)^0,75",
    r"0.8T + \frac{RH}{100}(T - 14.4) + 46.4": "0,8·T + (RH / 100)·(T − 14,4) + 46,4",
    r"1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}": (
        "1 − [ ∑ᵢ₌₁ⁿ (yᵢ − ŷᵢ)² ] / [ ∑ᵢ₌₁ⁿ (yᵢ − ȳ)² ]"
    ),
    r"\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}": "√[ (1/n) · ∑ᵢ₌₁ⁿ (yᵢ − ŷᵢ)² ]",
    r"\frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|": "(1/n) · ∑ᵢ₌₁ⁿ |yᵢ − ŷᵢ|",
    r"\frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{\max(|y_i|, \epsilon)}\right|": (
        "(100% / n) · ∑ᵢ₌₁ⁿ | (yᵢ − ŷᵢ) / max(|yᵢ|, ε) |"
    ),
    r"\frac{\text{mortality\_count}}{\max(\text{flock\_size} + \text{mortality\_count}, 1)} \times 100": (
        "[ mortality_count / max(flock_size + mortality_count, 1) ] × 100"
    ),
    r"\sin(\frac{2\pi m}{12}),\, \cos(\frac{2\pi m}{12})": "sin(2πm / 12), cos(2πm / 12)",
    r"\mathcal{L}^{(t)} = \sum_{i=1}^{n} l(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)) + \gamma K + \frac{1}{2}\lambda \sum_{j=1}^K w_j^2": (
        "L⁽ᵗ⁾ = ∑ᵢ₌₁ⁿ l(yᵢ, ŷᵢ⁽ᵗ⁻¹⁾ + fₜ(xᵢ)) + γK + (1/2)λ · ∑ⱼ₌₁ᴷ wⱼ²"
    ),
    r"\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i)": "ŷᵢ⁽ᵗ⁾ = ŷᵢ⁽ᵗ⁻¹⁾ + η·fₜ(xᵢ)",
    r"\hat{y}_i = \mathbf{w}^T \mathbf{x}_i + b": "ŷᵢ = wᵀxᵢ + b",
    r"g_i = \partial_{\hat{y}^{(t-1)}} l": "gᵢ = ∂l / ∂ŷ⁽ᵗ⁻¹⁾",
    r"h_i = \partial^2_{\hat{y}^{(t-1)}} l": "hᵢ = ∂²l / ∂(ŷ⁽ᵗ⁻¹⁾)²",
    r"\phi_0 = \mathbb{E}[f(\mathbf{X})]": "φ₀ = E[f(X)]",
    r"\mathbf{x}_{i,t} \in \mathbb{R}^d": "xᵢ,ₜ ∈ ℝᵈ",
    r"\mathcal{H}_{i,<t}": "Hᵢ,<ₜ",
    r"\text{NH}_3, \text{CO}_2": "NH₃, CO₂",
    r"\text{con/m}^2": "con/m²",
    r"\text{ngày}^{-1}": "ngày⁻¹",
    r"21,0^\circ\text{C}": "21,0°C",
    r"32,0^\circ\text{C}": "32,0°C",
    r"72,0 \le \text{THI} < 78,0": "72,0 ≤ THI < 78,0",
    r"78,0 \le \text{THI} < 84,0": "78,0 ≤ THI < 84,0",
    r"\text{THI} < 72,0": "THI < 72,0",
    r"\text{THI} \ge 84,0": "THI ≥ 84,0",
    r"Q_1 - 3\cdot\text{IQR}": "Q₁ − 3·IQR",
    r"Q_3 + 3\cdot\text{IQR}": "Q₃ + 3·IQR",
    r"Q_3 - Q_1": "Q₃ − Q₁",
    r"R^2": "R²",
    r"L_2": "L₂",
    r"O(T L D^2)": "O(T·L·D²)",
    r"W_{\infty}": "W∞",
    r"Y = \text{feed\_consumption\_kg}": "Y = feed_consumption_kg",
    r"\Delta W(t) = W(t) - W(t-1)": "ΔW(t) = W(t) − W(t − 1)",
    r"j \in \{1,\dots,M\}": "j ∈ {1, …, M}",
    r"y(t) = g(t) + s(t) + h(t) + \varepsilon_t": "y(t) = g(t) + s(t) + h(t) + εₜ",
    r"T_b(\mathbf{x})": "T_b(x)",
    r"R_1(j,s)": "R₁(j, s)",
    r"R_2(j,s)": "R₂(j, s)",
    r"\hat{y}_i": "ŷᵢ",
    r"\bar{y}": "ȳ",
    r"\phi_j": "φⱼ",
    r"\mu, \sigma": "μ, σ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\mathbf{x}": "x",
    r"y_i": "yᵢ",
    r"y_{i,t}": "yᵢ,ₜ",
    r"w_j": "wⱼ",
    r"t_0": "t₀",
    r"c_m": "c_m",
    r"c_g": "c_g",
    r"f_t": "fₜ",
    r"f_t, i_t, o_t": "fₜ, iₜ, oₜ",
    r"y < y^*": "y < y*",
    r"r > 0,95": "r > 0,95",
}


def latex_to_unicode_math(raw: str, is_display: bool = False) -> str:
    """Convert any LaTeX display or inline formula into clean Unicode math typography."""
    expr = raw.strip()
    if is_display and expr in DISPLAY_FORMULA_MAP:
        return DISPLAY_FORMULA_MAP[expr]
    if expr in INLINE_EXACT_MAP:
        return INLINE_EXACT_MAP[expr]

    s = expr
    # Unwrap common formatting commands
    s = re.sub(r"\\(?:text|mathbf|mathcal|mathbb|mathrm)\{([^{}]+)\}", r"\1", s)
    s = s.replace(r"\_", "_").replace(r"\%", "%").replace(r"\{", "{").replace(r"\}", "}")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\qquad", "   ").replace(r"\quad", "  ").replace(r"\,", " ")

    # Convert simple \frac{a}{b} iteratively
    for _ in range(4):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        if new_s == s:
            break
        s = new_s

    replacements = [
        (r"\sqrt", "√"),
        (r"\sum", "∑"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\approx", "≈"),
        (r"\pm", "±"),
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\in", "∈"),
        (r"\subseteq", "⊆"),
        (r"\setminus", "\\"),
        (r"\cup", "∪"),
        (r"\dots", "…"),
        (r"\infty", "∞"),
        (r"\circ", "°"),
        (r"\Delta", "Δ"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\gamma", "γ"),
        (r"\lambda", "λ"),
        (r"\mu", "μ"),
        (r"\sigma", "σ"),
        (r"\theta", "θ"),
        (r"\eta", "η"),
        (r"\phi", "φ"),
        (r"\pi", "π"),
        (r"\varepsilon", "ε"),
        (r"\epsilon", "ε"),
        (r"\partial", "∂"),
        (r"\exp", "exp"),
        (r"\sin", "sin"),
        (r"\cos", "cos"),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\hat{y}", "ŷ"),
        (r"\hat{Y}", "Ŷ"),
        (r"\bar{y}", "ȳ"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)

    # Clean common superscripts / subscripts
    s = s.replace("^2", "²").replace("^{2}", "²").replace("^{-1}", "⁻¹").replace("^T", "ᵀ")
    s = s.replace("_0", "₀").replace("_1", "₁").replace("_2", "₂").replace("_i", "ᵢ").replace("_j", "ⱼ")
    # Remove any leftover braces around single tokens
    s = re.sub(r"\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------------------------------------------------------------------
# OOXML Helpers (Fonts, Borders, Shading, TOC Field, Page Numbers)
# ---------------------------------------------------------------------------
def set_run_font(
    run,
    name: str = "Times New Roman",
    size_pt: float = 13.0,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor | None = BODY_RGB,
) -> None:
    """Apply explicit Times New Roman (or monospace) font across ASCII/hAnsi/CS/EastAsia."""
    run.font.name = name
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)


def configure_section_a4(section, add_cover_border: bool = False) -> None:
    """Configure A4 dimensions and standard Vietnamese thesis margins."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)

    if add_cover_border:
        sectPr = section._sectPr
        pgBorders = parse_xml(
            f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
            f'  <w:top w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
            f'  <w:left w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
            f'  <w:bottom w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
            f'  <w:right w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
            f"</w:pgBorders>"
        )
        sectPr.append(pgBorders)


def set_paragraph_bottom_border(paragraph, color_hex: str = NAVY_HEX, sz: str = "6") -> None:
    """Add a clean bottom accent line under a paragraph (used for Heading 1 & headers)."""
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def set_paragraph_shading_and_box(
    paragraph,
    fill_hex: str,
    border_hex: str = BORDER_GRAY_HEX,
    left_accent_hex: str | None = None,
) -> None:
    """Apply subtle background fill and optional left accent bar to a paragraph."""
    pPr = paragraph._p.get_or_add_pPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    pPr.append(shd)
    if left_accent_hex:
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="4" w:space="4" w:color="{border_hex}"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="4" w:color="{border_hex}"/>'
            f'  <w:right w:val="single" w:sz="4" w:space="6" w:color="{border_hex}"/>'
            f'  <w:left w:val="single" w:sz="18" w:space="8" w:color="{left_accent_hex}"/>'
            f"</w:pBdr>"
        )
    else:
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="6" w:space="6" w:color="{border_hex}"/>'
            f'  <w:bottom w:val="single" w:sz="6" w:space="6" w:color="{border_hex}"/>'
            f"</w:pBdr>"
        )
    pPr.append(pBdr)


def enable_auto_update_fields(doc: Document) -> None:
    """Instruct Word to update TOC and PAGE fields automatically when opened."""
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        update_el = OxmlElement("w:updateFields")
        update_el.set(qn("w:val"), "true")
        settings.append(update_el)


def add_page_number_footer(section) -> None:
    """Add centered PAGE field in footer and running header on body section."""
    # Running header
    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_after = Pt(2)
    hrun = hp.add_run("Đồ án Cơ sở 2 — Hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà")
    set_run_font(hrun, size_pt=10.0, italic=True, color=MUTED_RGB)
    set_paragraph_bottom_border(hp, color_hex=BORDER_GRAY_HEX, sz="4")

    # Centered footer page number
    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before = Pt(4)
    pPr = fp._p.get_or_add_pPr()
    pPr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="4" w:space="4" w:color="{BORDER_GRAY_HEX}"/>'
            f"</w:pBdr>"
        )
    )
    prefix = fp.add_run("Trang ")
    set_run_font(prefix, size_pt=11.0, color=MUTED_RGB)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")

    r_page = fp.add_run()
    set_run_font(r_page, size_pt=11.0, bold=True, color=NAVY_RGB)
    r_page._r.append(fld_begin)
    r_page._r.append(instr)
    r_page._r.append(fld_sep)
    r_page._r.append(fld_end)


def insert_toc_page(doc: Document) -> None:
    """Insert a dedicated MỤC LỤC page containing a native Word TOC field."""
    h = doc.add_heading("MỤC LỤC", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h.paragraph_format.page_break_before = True
    h.paragraph_format.space_after = Pt(12)
    for r in h.runs:
        set_run_font(r, size_pt=15.0, bold=True, color=NAVY_RGB)
    set_paragraph_bottom_border(h, color_hex=NAVY_HEX, sz="8")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.35

    run_begin = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    fld_begin.set(qn("w:dirty"), "true")
    run_begin._r.append(fld_begin)

    run_instr = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    run_instr._r.append(instr)

    run_sep = p.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_placeholder = p.add_run(
        "[Mục lục tự động của Microsoft Word — Nhấn Ctrl + A sau đó nhấn phím F9 "
        "(hoặc chuột phải → Update Field) để cập nhật đầy đủ tiêu đề và số trang.]"
    )
    set_run_font(run_placeholder, size_pt=12.0, italic=True, color=MUTED_RGB)

    run_end = p.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


# ---------------------------------------------------------------------------
# Inline Markdown Renderer (Bold, Italic, Inline Code, Inline Math)
# ---------------------------------------------------------------------------
# Prioritize bold (allowing nested *italic* inside **...**), inline code, and inline math BEFORE italic *...*
INLINE_TOKEN_RE = re.compile(
    r"(\*\*(?:(?!\*\*).)+?\*\*|`[^`\n]+?`|\$[^$\n]+?\$|(?<!\*)\*(?!\s|\*)[^*$\n]+?(?<!\s)\*(?!\*))"
)


def add_inline_markdown(
    paragraph,
    text: str,
    base_size: float = 13.0,
    base_bold: bool = False,
    base_italic: bool = False,
    base_color: RGBColor = BODY_RGB,
) -> None:
    """Render Markdown inline formatting (bold, italic, code, inline math) onto a paragraph."""
    pos = 0
    for match in INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            plain = text[pos : match.start()]
            r = paragraph.add_run(plain)
            set_run_font(r, size_pt=base_size, bold=base_bold, italic=base_italic, color=base_color)

        tok = match.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            add_inline_markdown(
                paragraph,
                inner,
                base_size=base_size,
                base_bold=True,
                base_italic=base_italic,
                base_color=base_color,
            )
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            add_inline_markdown(
                paragraph,
                inner,
                base_size=base_size,
                base_bold=base_bold,
                base_italic=True,
                base_color=base_color,
            )
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            r = paragraph.add_run(inner)
            # Keep Times New Roman per strict thesis font rule, subtle navy/slate tint for identifiers
            set_run_font(
                r,
                name="Times New Roman",
                size_pt=base_size,
                bold=base_bold,
                italic=base_italic,
                color=SLATE_BLUE_RGB if base_color == BODY_RGB else base_color,
            )
        elif tok.startswith("$") and tok.endswith("$"):
            math_text = latex_to_unicode_math(tok[1:-1], is_display=False)
            r = paragraph.add_run(math_text)
            set_run_font(
                r,
                name="Times New Roman",
                size_pt=base_size,
                bold=base_bold,
                italic=True,
                color=base_color,
            )
        pos = match.end()

    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        set_run_font(r, size_pt=base_size, bold=base_bold, italic=base_italic, color=base_color)


# ---------------------------------------------------------------------------
# Styled Word Table Builder (Fits strictly within 16.0 cm printable width)
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 75, right: int = 75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'  <w:top w:w="{top}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'  <w:left w:w="{left}" w:type="dxa"/>'
        f'  <w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def parse_md_table(table_lines: list[str]) -> tuple[list[str], list[str], list[list[str]]]:
    """Parse markdown pipe table into headers, column alignments, and data rows.

    Preserves vertical bars `|` inside inline math `$...$` (e.g., absolute values |y_i - y_hat_i|)
    and inline code `` `...` `` as well as escaped `\\|`.
    """
    def split_row(line: str) -> list[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]

        cells: list[str] = []
        buf: list[str] = []
        in_math = False
        in_code = False
        idx = 0
        length = len(s)
        while idx < length:
            ch = s[idx]
            if ch == "\\" and idx + 1 < length and s[idx + 1] == "|":
                buf.append("|")
                idx += 2
                continue
            if ch == "`" and not in_math:
                in_code = not in_code
                buf.append(ch)
            elif ch == "$" and not in_code:
                in_math = not in_math
                buf.append(ch)
            elif ch == "|" and not in_math and not in_code:
                cells.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
            idx += 1
        cells.append("".join(buf).strip())
        return cells

    headers = split_row(table_lines[0])
    align_tokens = split_row(table_lines[1])
    aligns: list[str] = []
    for tok in align_tokens:
        t = tok.strip()
        if t.startswith(":") and t.endswith(":"):
            aligns.append("center")
        elif t.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")

    rows = [split_row(ln) for ln in table_lines[2:] if ln.strip()]
    return headers, aligns, rows


def add_styled_table(doc: Document, table_lines: list[str]) -> None:
    """Create a neatly formatted Word table fitting strictly within 16.0 cm printable width."""
    headers, aligns, rows = parse_md_table(table_lines)
    n_cols = len(headers)
    if n_cols == 0:
        return

    # Adaptive font size & padding for clean multi-column fit
    if n_cols <= 4:
        font_sz = 11.0
        pad_lr = 85
    elif n_cols <= 7:
        font_sz = 10.5
        pad_lr = 65
    elif n_cols <= 9:
        font_sz = 10.0
        pad_lr = 50
    else:
        font_sz = 9.0
        pad_lr = 40

    # Compute proportional column widths based on stripped visible text length
    def visible_len(cell_txt: str) -> int:
        clean = re.sub(r"\*\*|\*|`", "", cell_txt)
        clean = re.sub(r"\$([^$]+)\$", lambda m: latex_to_unicode_math(m.group(1)), clean)
        return len(clean)

    col_weights: list[float] = []
    for c in range(n_cols):
        lens = [visible_len(headers[c])] + [
            visible_len(r[c]) if c < len(r) else 0 for r in rows
        ]
        # Clamp per-column weight so one huge description column doesn't crush numeric columns
        avg_top = sorted(lens, reverse=True)[: max(1, min(3, len(lens)))]
        w = max(4.0, min(36.0, sum(avg_top) / len(avg_top)))
        col_weights.append(w)

    total_width_cm = 16.0
    total_weight = sum(col_weights)
    col_widths_cm = [total_width_cm * (w / total_weight) for w in col_weights]
    # Enforce minimum column width of 0.95 cm
    min_w = 0.95
    adjusted = [max(min_w, w) for w in col_widths_cm]
    scale = total_width_cm / sum(adjusted)
    col_widths_cm = [w * scale for w in adjusted]

    table = doc.add_table(rows=1 + len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    # Set explicit table width in OOXML
    tblPr = table._tbl.tblPr
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(total_width_cm * 567)}" w:type="dxa"/>')
    tblPr.append(tblW)
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)

    # Header row
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top=65, bottom=65, left=pad_lr, right=pad_lr)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.12
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_inline_markdown(
            p,
            h_text,
            base_size=font_sz,
            base_bold=True,
            base_color=WHITE_RGB,
        )

    # Data rows
    align_map = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }
    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement("w:cantSplit"))
        zebra = r_idx % 2 == 1
        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if zebra:
                set_cell_shading(cell, ZEBRA_HEX)
            set_cell_margins(cell, top=48, bottom=48, left=pad_lr, right=pad_lr)
            p = cell.paragraphs[0]
            col_align = aligns[c_idx] if c_idx < len(aligns) else "left"
            p.alignment = align_map.get(col_align, WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            add_inline_markdown(p, val, base_size=font_sz, base_color=BODY_RGB)

    # Add small breathing space after table
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing = 1.0


# ---------------------------------------------------------------------------
# Embedded Figure Helper (Aspect-Ratio Safe, Centered, Keep With Caption)
# ---------------------------------------------------------------------------
def add_embedded_figure(
    doc: Document,
    img_path: Path,
    caption_md: str | None = None,
    max_width_cm: float = 15.2,
    max_height_cm: float = 18.0,
) -> None:
    """Embed a high-res PNG centered with strict aspect ratio preservation and italic-bold caption."""
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure file: {img_path}")

    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / max(h_px, 1)
    target_w = max_width_cm
    target_h = target_w / aspect
    if target_h > max_height_cm:
        target_h = max_height_cm
        target_w = target_h * aspect

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(target_w))

    if caption_md:
        clean_cap = caption_md.strip()
        if clean_cap.startswith("*") and clean_cap.endswith("*") and not clean_cap.startswith("**"):
            clean_cap = clean_cap[1:-1].strip()
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(10)
        p_cap.paragraph_format.line_spacing = 1.15
        add_inline_markdown(
            p_cap,
            clean_cap,
            base_size=11.5,
            base_bold=True,
            base_italic=True,
            base_color=NAVY_RGB,
        )


# ---------------------------------------------------------------------------
# Cover Page Builder (Double-Bordered Formal Thesis Cover)
# ---------------------------------------------------------------------------
def build_cover_page(doc: Document) -> None:
    """Render a formal Vietnamese university thesis cover page on Section 1."""
    sec = doc.sections[0]
    configure_section_a4(sec, add_cover_border=True)

    def add_centered(
        text: str,
        size: float,
        bold: bool = True,
        color: RGBColor = NAVY_RGB,
        space_before: float = 0,
        space_after: float = 4,
        italic: bool = False,
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(text)
        set_run_font(r, size_pt=size, bold=bold, italic=italic, color=color)
        return p

    add_centered("BỘ GIÁO DỤC VÀ ĐÀO TẠO", 13.5, bold=True, color=NAVY_RGB, space_before=6, space_after=3)
    add_centered("[TÊN TRƯỜNG ĐẠI HỌC — ĐIỀN TÊN TRƯỜNG]", 14.0, bold=True, color=NAVY_RGB, space_after=3)
    p_fac = add_centered(
        "[TÊN KHOA / VIỆN — ĐIỀN TÊN KHOA CÔNG NGHỆ THÔNG TIN]",
        13.0,
        bold=True,
        color=SLATE_BLUE_RGB,
        space_after=8,
    )
    set_paragraph_bottom_border(p_fac, color_hex=NAVY_HEX, sz="8")

    add_centered("BÁO CÁO ĐỒ ÁN CƠ SỞ 2", 22.0, bold=True, color=NAVY_RGB, space_before=52, space_after=14)
    add_centered("ĐỀ TÀI:", 14.0, bold=True, color=SLATE_BLUE_RGB, space_before=10, space_after=8)

    # Highlighted Thesis Title Banner
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(28)
    p_title.paragraph_format.line_spacing = 1.35
    r_title = p_title.add_run("XÂY DỰNG HỆ THỐNG DỰ BÁO LƯỢNG THỨC ĂN TIÊU THỤ\nTRONG TRANG TRẠI GÀ")
    set_run_font(r_title, size_pt=16.5, bold=True, color=NAVY_RGB)
    set_paragraph_shading_and_box(p_title, fill_hex="F0F4F8", border_hex=NAVY_HEX)

    # Student & Advisor metadata block using crisp tab alignment (NOT a Word table)
    meta_rows = [
        ("Giảng viên hướng dẫn:", "[Học hàm/Học vị — Họ và tên Giảng viên hướng dẫn]", False),
        ("Sinh viên thực hiện:", "Nguyễn Tuấn Kiệt", True),
        ("Mã số sinh viên (MSSV):", "234795", True),
        ("Lớp / Ngành:", "[Điền tên lớp / Ngành Khoa học Dữ liệu hoặc CNTT]", False),
        ("Thời gian thực hiện:", "20/11/2026 – 15/01/2027", True),
    ]
    for idx, (label, value, bold_val) in enumerate(meta_rows):
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pm.paragraph_format.left_indent = Cm(1.4)
        pm.paragraph_format.space_before = Pt(22 if idx == 0 else 4)
        pm.paragraph_format.space_after = Pt(6)
        pm.paragraph_format.line_spacing = 1.35
        pm.paragraph_format.tab_stops.add_tab_stop(Cm(6.8), WD_TAB_ALIGNMENT.LEFT)

        rl = pm.add_run(label + "\t")
        set_run_font(rl, size_pt=13.0, bold=True, color=NAVY_RGB)
        rv = pm.add_run(value)
        set_run_font(rv, size_pt=13.0, bold=bold_val, color=BODY_RGB)

    add_centered("[Địa điểm], tháng 01 năm 2027", 13.0, bold=True, color=NAVY_RGB, space_before=115, space_after=0)


# ---------------------------------------------------------------------------
# Main Markdown -> DOCX Compiler
# ---------------------------------------------------------------------------
FRONT_MATTER_H1_TITLES = {
    "LỜI CẢM ƠN",
    "LỜI CAM ĐOAN",
    "TÓM TẮT ĐỒ ÁN",
    "ABSTRACT",
    "DANH MỤC CÁC TỪ VIẾT TẮT",
    "DANH MỤC BẢNG BIỂU",
    "DANH MỤC HÌNH ẢNH",
}


def setup_document_styles(doc: Document) -> None:
    """Configure Normal and Heading 1-3 styles globally to Times New Roman."""
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.font.color.rgb = BODY_RGB
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")

    for level, size_pt, color_rgb in (
        (1, 15.0, NAVY_RGB),
        (2, 14.0, NAVY_RGB),
        (3, 13.0, SLATE_BLUE_RGB),
    ):
        st = doc.styles[f"Heading {level}"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size_pt)
        st.font.bold = True
        st.font.color.rgb = color_rgb
        hrPr = st.element.get_or_add_rPr()
        hrFonts = hrPr.find(qn("w:rFonts"))
        if hrFonts is None:
            hrFonts = OxmlElement("w:rFonts")
            hrPr.insert(0, hrFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            hrFonts.set(qn(attr), "Times New Roman")


def export_docx() -> Path:
    """Read docs/Bao_Cao_Do_An_Co_So_2_v1.md and export formatted A4 Word report."""
    raw_md = INPUT_MD.read_text(encoding="utf-8")
    lines = raw_md.splitlines()

    # Locate end of cover block (<div align="center"> ... </div>)
    start_idx = 0
    for idx, ln in enumerate(lines):
        if "</div>" in ln:
            start_idx = idx + 1
            break

    doc = Document()
    setup_document_styles(doc)
    enable_auto_update_fields(doc)

    # Section 1: Formal Framed Cover Page
    build_cover_page(doc)

    # Section 2: Thesis Body (A4 without page border, header & centered page numbers)
    body_sec = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section_a4(body_sec, add_cover_border=False)
    add_page_number_footer(body_sec)

    first_front_heading_seen = False
    toc_inserted = False

    i = start_idx
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Skip blank lines and horizontal rule separators
        if not stripped or stripped == "---":
            i += 1
            continue

        # ------------------------------------------------------------------
        # 1. Fenced Code Blocks (Mermaid -> Architecture Diagram PNG; JSON/Text -> Styled Code Box)
        # ------------------------------------------------------------------
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            block_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                block_lines.append(lines[i])
                i += 1
            i += 1  # consume closing ```

            if lang == "mermaid":
                add_embedded_figure(
                    doc,
                    ARCH_DIAGRAM,
                    caption_md=(
                        "Sơ đồ 3.1: Kiến trúc hệ thống hướng đối tượng (OOP) và Pipeline dữ liệu "
                        "End-to-End (03_system_architecture.png)."
                    ),
                    max_width_cm=15.6,
                    max_height_cm=14.0,
                )
            else:
                p_code = doc.add_paragraph()
                p_code.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p_code.paragraph_format.line_spacing = 1.15
                p_code.paragraph_format.space_before = Pt(4)
                p_code.paragraph_format.space_after = Pt(8)
                p_code.paragraph_format.left_indent = Cm(0.3)
                p_code.paragraph_format.right_indent = Cm(0.3)
                set_paragraph_shading_and_box(
                    p_code,
                    fill_hex=CODE_BG_HEX,
                    border_hex=BORDER_GRAY_HEX,
                    left_accent_hex=NAVY_HEX,
                )
                r_code = p_code.add_run("\n".join(block_lines))
                set_run_font(r_code, name="Consolas", size_pt=9.5, color=BODY_RGB)
            continue

        # ------------------------------------------------------------------
        # 2. Display Math Blocks ($$...$$)
        # ------------------------------------------------------------------
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                formula_raw = stripped[2:-2].strip()
                i += 1
            else:
                buf = [stripped[2:]]
                i += 1
                while i < n and "$$" not in lines[i]:
                    buf.append(lines[i])
                    i += 1
                if i < n:
                    buf.append(lines[i].replace("$$", ""))
                    i += 1
                formula_raw = " ".join(x.strip() for x in buf if x.strip())

            pretty_math = latex_to_unicode_math(formula_raw, is_display=True)
            p_math = doc.add_paragraph()
            p_math.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_math.paragraph_format.space_before = Pt(6)
            p_math.paragraph_format.space_after = Pt(8)
            p_math.paragraph_format.line_spacing = 1.3
            set_paragraph_shading_and_box(p_math, fill_hex=FORMULA_BG_HEX, border_hex=BORDER_GRAY_HEX)
            r_math = p_math.add_run(pretty_math)
            set_run_font(r_math, name="Times New Roman", size_pt=12.5, italic=True, color=NAVY_RGB)
            continue

        # ------------------------------------------------------------------
        # 3. Markdown Headings (#, ##, ###)
        # ------------------------------------------------------------------
        if stripped.startswith("# "):
            title = stripped[2:].strip().upper()
            h = doc.add_heading(title, level=1)
            h.alignment = WD_ALIGN_PARAGRAPH.LEFT
            h.paragraph_format.page_break_before = True
            h.paragraph_format.space_before = Pt(4)
            h.paragraph_format.space_after = Pt(12)
            h.paragraph_format.keep_with_next = True
            for r in h.runs:
                set_run_font(r, size_pt=15.0, bold=True, color=NAVY_RGB)
            set_paragraph_bottom_border(h, color_hex=NAVY_HEX, sz="8")
            i += 1
            continue

        if stripped.startswith("## "):
            raw_title = stripped[3:].strip()
            clean_title = raw_title.replace("`", "")

            # Insert Word Auto TOC immediately before DANH MỤC CÁC TỪ VIẾT TẮT
            if clean_title.upper() == "DANH MỤC CÁC TỪ VIẾT TẮT" and not toc_inserted:
                insert_toc_page(doc)
                toc_inserted = True

            if clean_title.upper() in FRONT_MATTER_H1_TITLES:
                h = doc.add_heading(clean_title.upper(), level=1)
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                h.paragraph_format.page_break_before = first_front_heading_seen
                first_front_heading_seen = True
                h.paragraph_format.space_before = Pt(4)
                h.paragraph_format.space_after = Pt(10)
                h.paragraph_format.keep_with_next = True
                for r in h.runs:
                    set_run_font(r, size_pt=15.0, bold=True, color=NAVY_RGB)
                set_paragraph_bottom_border(h, color_hex=NAVY_HEX, sz="8")
            else:
                h = doc.add_heading(clean_title, level=2)
                h.alignment = WD_ALIGN_PARAGRAPH.LEFT
                h.paragraph_format.space_before = Pt(12)
                h.paragraph_format.space_after = Pt(6)
                h.paragraph_format.keep_with_next = True
                for r in h.runs:
                    set_run_font(r, size_pt=14.0, bold=True, color=NAVY_RGB)
            i += 1
            continue

        if stripped.startswith("### "):
            clean_title = stripped[4:].strip().replace("`", "")
            h = doc.add_heading(clean_title, level=3)
            h.alignment = WD_ALIGN_PARAGRAPH.LEFT
            h.paragraph_format.space_before = Pt(8)
            h.paragraph_format.space_after = Pt(4)
            h.paragraph_format.keep_with_next = True
            for r in h.runs:
                set_run_font(r, size_pt=13.0, bold=True, color=SLATE_BLUE_RGB)
            i += 1
            continue

        # ------------------------------------------------------------------
        # 4. Embedded Markdown Images (![alt](path)) + Immediate Caption Line
        # ------------------------------------------------------------------
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            alt_text = img_match.group(1).strip()
            rel_path = img_match.group(2).strip()
            resolved_img = (INPUT_MD.parent / rel_path).resolve()

            caption_line = None
            if i + 1 < n and lines[i + 1].strip().startswith("*") and not lines[i + 1].strip().startswith("**"):
                caption_line = lines[i + 1].strip()
                i += 2
            else:
                caption_line = alt_text
                i += 1

            add_embedded_figure(doc, resolved_img, caption_md=caption_line)
            continue

        # ------------------------------------------------------------------
        # 5. Markdown Tables
        # ------------------------------------------------------------------
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            t_lines: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            add_styled_table(doc, t_lines)
            continue

        # ------------------------------------------------------------------
        # 6. Table Caption Paragraphs (**Bảng X.Y:** ...) -> Keep With Next Table
        # ------------------------------------------------------------------
        if re.match(r"^\*\*Bảng \d+\.\d+:\*\*", stripped):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.keep_with_next = True
            add_inline_markdown(p, stripped, base_size=12.0, base_color=NAVY_RGB)
            i += 1
            continue

        # ------------------------------------------------------------------
        # 7. Bullet & Numbered List Items (with support for nested 2-space indent)
        # ------------------------------------------------------------------
        bullet_match = re.match(r"^(\s*)[-\*]\s+(.*)$", line)
        num_match = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
        if bullet_match:
            indent_spaces = len(bullet_match.group(1))
            content = bullet_match.group(2).strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            level_cm = 0.7 if indent_spaces < 2 else 1.4
            p.paragraph_format.left_indent = Cm(level_cm)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            bullet_char = "•  " if indent_spaces < 2 else "◦  "
            rb = p.add_run(bullet_char)
            set_run_font(rb, size_pt=13.0, bold=True, color=NAVY_RGB)
            add_inline_markdown(p, content, base_size=13.0, base_color=BODY_RGB)
            i += 1
            continue

        if num_match:
            indent_spaces = len(num_match.group(1))
            num_str = num_match.group(2)
            content = num_match.group(3).strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(5)
            level_cm = 0.75 if indent_spaces < 2 else 1.45
            p.paragraph_format.left_indent = Cm(level_cm)
            p.paragraph_format.first_line_indent = Cm(-0.55)
            rn = p.add_run(f"{num_str}. ")
            set_run_font(rn, size_pt=13.0, bold=True, color=NAVY_RGB)
            add_inline_markdown(p, content, base_size=13.0, base_color=BODY_RGB)
            i += 1
            continue

        # ------------------------------------------------------------------
        # 8. Signature lines (*Sinh viên thực hiện,* / **Nguyễn Tuấn Kiệt**)
        # ------------------------------------------------------------------
        if stripped.startswith("*Sinh viên thực hiện"):
            p_sig = doc.add_paragraph()
            p_sig.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p_sig.paragraph_format.space_before = Pt(12)
            p_sig.paragraph_format.space_after = Pt(2)
            p_sig.paragraph_format.line_spacing = 1.2
            add_inline_markdown(p_sig, stripped.rstrip(" "), base_size=13.0, base_color=BODY_RGB)
            i += 1
            if i < n and lines[i].strip().startswith("**Nguyễn Tuấn Kiệt"):
                p_name = doc.add_paragraph()
                p_name.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                p_name.paragraph_format.space_before = Pt(0)
                p_name.paragraph_format.space_after = Pt(8)
                add_inline_markdown(p_name, lines[i].strip(), base_size=13.0, base_color=NAVY_RGB)
                i += 1
            continue

        # ------------------------------------------------------------------
        # 9. Academic References ([1] ... [11])
        # ------------------------------------------------------------------
        if re.match(r"^\[\d+\]\s+", stripped):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.35
            p.paragraph_format.left_indent = Cm(0.95)
            p.paragraph_format.first_line_indent = Cm(-0.95)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(5)
            add_inline_markdown(p, stripped, base_size=12.5, base_color=BODY_RGB)
            i += 1
            continue

        # ------------------------------------------------------------------
        # 10. Normal Academic Body Paragraph
        # ------------------------------------------------------------------
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        add_inline_markdown(p, stripped, base_size=13.0, base_color=BODY_RGB)
        i += 1

    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOCX))
    return OUTPUT_DOCX


if __name__ == "__main__":
    out = export_docx()
    print(f"Exported Word report successfully to: {out}")
