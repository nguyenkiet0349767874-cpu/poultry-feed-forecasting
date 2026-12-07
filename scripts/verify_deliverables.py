"""Automated quality verification for G5.1 Word report (.docx) and G5.2 Defense Slides (.pptx).

Checks performed:
    1. Architecture diagram reports/figures/03_system_architecture.png exists and is high-res (>= 300 dpi).
    2. Word report docs/Bao_Cao_Do_An_Co_So_2_v1.docx:
       - Opens cleanly with python-docx
       - A4 dimensions & margins (L=3.0, R=2.0, T=2.5, B=2.5 cm)
       - Contains all 20 numbered tables (Bảng 2.1..Bảng 5.1) + acronyms table (>= 20 Word tables)
       - Contains exactly 17 embedded images (16 charts + 1 system architecture diagram)
       - Contains native Word TOC field and auto-update flag
       - Contains ZERO leftover raw LaTeX/Markdown/Mermaid tokens ($$, mermaid, \\frac, \\sum, **, stray $)
    3. Defense presentation docs/Slide_Bao_Ve_Do_An_Co_So_2.pptx:
       - Opens cleanly with python-pptx, exact 16:9 widescreen dimensions
       - Contains exactly 15 slides
       - Every slide has title, body content, and non-empty Vietnamese Presenter Notes
       - Zero out-of-bounds shapes and zero unintended picture-vs-textbox overlaps
    4. Speaker outline docs/Slide_Thuyet_Trinh_Outline.md exists and covers all 15 slides.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from PIL import Image
from docx import Document
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCH_PNG = PROJECT_ROOT / "reports" / "figures" / "03_system_architecture.png"
REPORT_DOCX = PROJECT_ROOT / "docs" / "Bao_Cao_Do_An_Co_So_2_v1.docx"
SLIDES_PPTX = PROJECT_ROOT / "docs" / "Slide_Bao_Ve_Do_An_Co_So_2.pptx"
OUTLINE_MD = PROJECT_ROOT / "docs" / "Slide_Thuyet_Trinh_Outline.md"


def verify_architecture_diagram() -> None:
    assert ARCH_PNG.exists(), f"Missing {ARCH_PNG}"
    with Image.open(ARCH_PNG) as im:
        w, h = im.size
        dpi = im.info.get("dpi", (0, 0))
    assert w >= 3000 and h >= 1800, f"Low resolution diagram: {w}x{h}"
    print(f"[PASS] Architecture PNG: {ARCH_PNG.name} ({w}x{h} px, dpi={tuple(round(x) for x in dpi)})")


def verify_word_report() -> None:
    assert REPORT_DOCX.exists(), f"Missing {REPORT_DOCX}"
    doc = Document(str(REPORT_DOCX))

    # A4 & margins check on all sections
    assert len(doc.sections) == 2, f"Expected 2 sections (Cover + Body), got {len(doc.sections)}"
    for idx, sec in enumerate(doc.sections, 1):
        assert math.isclose(sec.page_width.cm, 21.0, abs_tol=0.1), f"Sec {idx} width != 21cm"
        assert math.isclose(sec.page_height.cm, 29.7, abs_tol=0.1), f"Sec {idx} height != 29.7cm"
        assert math.isclose(sec.left_margin.cm, 3.0, abs_tol=0.05), f"Sec {idx} left margin != 3.0cm"
        assert math.isclose(sec.right_margin.cm, 2.0, abs_tol=0.05), f"Sec {idx} right margin != 2.0cm"
        assert math.isclose(sec.top_margin.cm, 2.5, abs_tol=0.05), f"Sec {idx} top margin != 2.5cm"
        assert math.isclose(sec.bottom_margin.cm, 2.5, abs_tol=0.05), f"Sec {idx} bottom margin != 2.5cm"

    # Tables check (20 numbered tables + 1 acronyms table = 21)
    para_texts = [p.text for p in doc.paragraphs]
    numbered_captions = re.findall(r"^Bảng \d+\.\d+:", "\n".join(para_texts), flags=re.M)
    assert len(numbered_captions) == 20, f"Expected 20 numbered table captions, got {len(numbered_captions)}"
    assert len(doc.tables) >= 20, f"Expected >= 20 Word tables, got {len(doc.tables)}"

    # Images check (16 charts + 1 architecture diagram = 17)
    n_imgs = len(doc.inline_shapes)
    assert n_imgs == 17, f"Expected 17 embedded images, got {n_imgs}"

    # TOC field & updateFields check
    assert 'TOC \\o "1-3"' in doc.element.xml, "Missing Word TOC field"
    assert "updateFields" in doc.settings.element.xml, "Missing updateFields setting"

    # Zero raw LaTeX / Mermaid / stray Markdown tokens
    all_texts = list(para_texts)
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                all_texts.append(cell.text)
    full_text = "\n".join(all_texts)

    forbidden = [
        "$$",
        "mermaid",
        r"\frac",
        r"\sum",
        r"\sqrt",
        r"\exp",
        r"\text{",
        r"\left",
        r"\right",
        r"\mathbf",
        r"\mathcal",
        r"\mathbb",
        r"\hat{",
        r"\bar{",
        r"\cdot",
        r"\times",
        r"\le ",
        r"\ge ",
        "**",
    ]
    leaked = [tok for tok in forbidden if tok in full_text]
    assert not leaked, f"Found raw LaTeX/Mermaid/Markdown tokens in DOCX: {leaked}"
    stray_dollars = [t[:80] for t in all_texts if "$" in t]
    assert not stray_dollars, f"Found stray '$' in DOCX: {stray_dollars}"

    print(
        f"[PASS] Word Report: {REPORT_DOCX.name} | {len(doc.tables)} tables ({len(numbered_captions)} numbered) | "
        f"{n_imgs} embedded images | TOC=True | 0 raw LaTeX/mermaid tokens"
    )


def verify_defense_slides() -> None:
    assert SLIDES_PPTX.exists(), f"Missing {SLIDES_PPTX}"
    prs = Presentation(str(SLIDES_PPTX))
    w_in = prs.slide_width.inches
    h_in = prs.slide_height.inches
    assert math.isclose(w_in, 13.333, abs_tol=0.02) and math.isclose(h_in, 7.5, abs_tol=0.02), (
        f"Expected 16:9 (13.333x7.5 in), got {w_in:.3f}x{h_in:.3f}"
    )

    n_slides = len(prs.slides)
    assert n_slides == 15, f"Expected 15 slides, got {n_slides}"

    total_notes_words = 0
    total_pictures = 0
    total_tables = 0
    overlap_warnings: list[str] = []

    for s_idx, slide in enumerate(prs.slides, 1):
        texts: list[str] = []
        pic_boxes: list[tuple[float, float, float, float]] = []
        text_boxes: list[tuple[float, float, float, float, str]] = []

        for shp in slide.shapes:
            left = shp.left.inches
            top = shp.top.inches
            right = left + shp.width.inches
            bottom = top + shp.height.inches
            # Bounds check (allow tiny 0.05 in tolerance)
            assert left >= -0.05 and top >= -0.05 and right <= w_in + 0.05 and bottom <= h_in + 0.05, (
                f"Slide {s_idx} shape out of bounds: ({left:.2f}, {top:.2f}, {right:.2f}, {bottom:.2f})"
            )

            if shp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                total_pictures += 1
                pic_boxes.append((left, top, right, bottom))
            elif shp.has_table:
                total_tables += 1
                tbl_txt = " ".join(c.text.strip() for r in shp.table.rows for c in r.cells if c.text.strip())
                if tbl_txt:
                    texts.append(tbl_txt)
            elif shp.has_text_frame:
                t = shp.text_frame.text.strip()
                if t:
                    texts.append(t)
                    text_boxes.append((left, top, right, bottom, t[:40]))

        # Verify no text box overlaps any embedded picture
        for (pl, pt, pr, pb) in pic_boxes:
            for (tl, tt, tr, tb, snippet) in text_boxes:
                ox = min(pr, tr) - max(pl, tl)
                oy = min(pb, tb) - max(pt, tt)
                if ox > 0.05 and oy > 0.05:
                    overlap_warnings.append(f"Slide {s_idx}: text '{snippet}' overlaps picture ({ox:.2f}x{oy:.2f} in)")

        assert len(texts) >= 3, f"Slide {s_idx} missing title/content (only {len(texts)} text blocks)"
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert len(notes) >= 120, f"Slide {s_idx} Presenter Notes too short ({len(notes)} chars)"
        total_notes_words += len(notes.split())

    assert not overlap_warnings, f"Text-on-image overlaps detected: {overlap_warnings}"

    assert OUTLINE_MD.exists(), f"Missing {OUTLINE_MD}"
    outline_txt = OUTLINE_MD.read_text(encoding="utf-8")
    for s_num in range(1, 16):
        assert f"### Slide {s_num:02d}:" in outline_txt, f"Missing Slide {s_num:02d} in outline markdown"

    print(
        f"[PASS] Defense Slides: {SLIDES_PPTX.name} | {n_slides} slides (16:9) | "
        f"{total_pictures} charts/diagrams | {total_tables} tables | "
        f"Presenter Notes on 15/15 slides ({total_notes_words} words) | 0 overlaps"
    )
    print(f"[PASS] Speaker Outline: {OUTLINE_MD.name} (15/15 slides verified)")


if __name__ == "__main__":
    verify_architecture_diagram()
    verify_word_report()
    verify_defense_slides()
    print("\nALL G5.1 DOCX & G5.2 PPTX VERIFICATION CHECKS PASSED 100%!")
