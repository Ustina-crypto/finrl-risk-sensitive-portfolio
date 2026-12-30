#!/usr/bin/env python3
"""In-place lossless insertion of 3 verified FinRL-Meta experiment slides into the
existing 20-slide Fudan University 15-minute presentation PPTX.

Preserves 100% of original slides #1-#16 and #18-#20 (all 21 embedded media,
Fudan logos, masters, layouts, and diagrams), replaces #17 placeholder with real
3-seed results table, inserts #18 (return & drawdown curves) and #19 (lambda
sensitivity & ablation), and updates all page numbers to XX / 22.
"""

from __future__ import annotations

import copy
import re
import shutil
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "runs"
BACKUP_PPTX = ROOT / "docs/template.pptx"
OUT_PPTX = REPORT_DIR / "presentation_rebuilt.pptx"
FIG_DIR = ROOT / "figures"
FIG_CUMRET = FIG_DIR / "stage3_cumulative_return.png"
FIG_DD = FIG_DIR / "stage3_drawdown.png"
FIG_SENS = FIG_DIR / "stage3_lambda_sensitivity.png"

# Fudan University theme palette extracted directly from original slide23.xml
C_BLUE = RGBColor(0x10, 0x4B, 0xA4)
C_BLUE_LIGHT = RGBColor(0xF1, 0xF5, 0xFB)
C_BLUE_HILITE = RGBColor(0xE8, 0xF0, 0xFE)
C_TEXT_DARK = RGBColor(0x1F, 0x29, 0x37)
C_TEXT_BODY = RGBColor(0x37, 0x41, 0x51)
C_TEXT_MUTED = RGBColor(0x6B, 0x72, 0x80)
C_BORDER = RGBColor(0xD1, 0xD5, 0xDB)
C_ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_CN = "微软雅黑"
FONT_EN = "Calibri"


def set_text_preserving_style(shape, new_text: str) -> None:
    """Replace text in a template textbox while keeping the first run's styling."""
    tf = shape.text_frame
    if tf.paragraphs and tf.paragraphs[0].runs:
        first_run = tf.paragraphs[0].runs[0]
        first_run.text = new_text
        for extra_run in list(tf.paragraphs[0].runs)[1:]:
            extra_run._r.getparent().remove(extra_run._r)
        for extra_p in list(tf.paragraphs)[1:]:
            extra_p._p.getparent().remove(extra_p._p)
    else:
        tf.text = new_text


def clone_shape_with_rels(src_slide, dst_slide, src_shape) -> None:
    """Deep-copy a shape XML element (including groups & images) onto dst_slide."""
    el = copy.deepcopy(src_shape._element)
    # Remap any r:embed relationships (e.g. Fudan logo images inside groups or pictures)
    for blip in el.iter():
        for attr_name in (qn("r:embed"), qn("r:link")):
            old_rid = blip.get(attr_name)
            if old_rid and old_rid in src_slide.part.rels:
                rel = src_slide.part.rels[old_rid]
                if rel.is_external:
                    new_rid = dst_slide.part.rels.get_or_add_ext_rel(
                        rel.reltype, rel.target_ref
                    )
                else:
                    new_rid = dst_slide.part.relate_to(rel.target_part, rel.reltype)
                blip.set(attr_name, new_rid)
    dst_slide.shapes._spTree.append(el)


def clone_chrome(src_slide, dst_slide, title: str, subtitle: str, page_str: str) -> None:
    """Clone the exact 7 Fudan header/footer chrome elements [0..6] from src_slide."""
    for idx in range(7):
        clone_shape_with_rels(src_slide, dst_slide, src_slide.shapes[idx])
    set_text_preserving_style(dst_slide.shapes[2], title)
    set_text_preserving_style(dst_slide.shapes[3], subtitle)
    set_text_preserving_style(dst_slide.shapes[6], page_str)


def add_fitted_picture(
    slide, img_path: Path, box_l: float, box_t: float, box_w: float, box_h: float
) -> Tuple[float, float, float, float]:
    """Insert image centered inside (box_l, box_t, box_w, box_h) preserving aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = box_w / box_h
    if aspect >= box_aspect:
        w = box_w
        h = w / aspect
    else:
        h = box_h
        w = h * aspect
    l = box_l + (box_w - w) / 2.0
    t = box_t + (box_h - h) / 2.0

    # Subtle clean card frame behind plot
    frame = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(l - 0.03),
        Inches(t - 0.03),
        Inches(w + 0.06),
        Inches(h + 0.06),
    )
    frame.fill.solid()
    frame.fill.fore_color.rgb = C_WHITE
    frame.line.color.rgb = C_BORDER
    frame.line.width = Pt(0.75)

    slide.shapes.add_picture(str(img_path), Inches(l), Inches(t), width=Inches(w), height=Inches(h))
    return l, t, w, h


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent_side: str = "left",
    title_pt: float = 12.5,
    body_pt: float = 10.5,
) -> None:
    """Add a Fudan-style light-blue card with a blue accent bar."""
    bg = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    bg.adjustments[0] = 0.04
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_BLUE_LIGHT
    bg.line.color.rgb = C_BORDER
    bg.line.width = Pt(0.5)

    if accent_side == "left":
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(left),
            Inches(top),
            Inches(0.06),
            Inches(height),
        )
        pad_l, pad_t = 0.16, 0.10
    else:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(left),
            Inches(top),
            Inches(width),
            Inches(0.05),
        )
        pad_l, pad_t = 0.14, 0.12
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + pad_l),
        Inches(top + pad_t),
        Inches(width - pad_l - 0.12),
        Inches(height - pad_t - 0.08),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_CN
    r0.font.size = Pt(title_pt)
    r0.font.bold = True
    r0.font.color.rgb = C_BLUE

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(3)
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = b
        r.font.name = FONT_CN
        r.font.size = Pt(body_pt)
        r.font.color.rgb = C_TEXT_BODY


def build_slide17_body(slide) -> None:
    """Populate Slide #17 with the real 3-seed comparison table + 2 bottom cards."""
    # Remove placeholder body shapes [7..end], preserving exact chrome [0..6]
    for sh in list(slide.shapes)[7:]:
        sh._element.getparent().remove(sh._element)

    set_text_preserving_style(slide.shapes[2], "实验实测结果总表与验证集零泄漏选参")
    set_text_preserving_style(
        slide.shapes[3],
        "50,000 步 × 3 随机种子（42 / 123 / 2024），2017 验证集选定 λ* = 0.001，2018 独立测试集终评",
    )
    set_text_preserving_style(slide.shapes[6], "17 / 22")

    headers = [
        "对比方法（2018 测试集，3 种子均值 ± 标准差）",
        "累计收益",
        "年化波动率",
        "夏普比率",
        "最大回撤",
        "日均换手率",
    ]
    rows = [
        ("Equal Weight（每日等权基线）", "+2.48%", "17.29%", "0.2286", "-15.46%", "—"),
        ("Exp 1: Original A2C（官方原始奖励）", "+2.17% ± 0.45%", "17.33% ± 0.25%", "0.2106 ± 0.0251", "-15.25% ± 0.25%", "0.0038 ± 0.0021"),
        ("Exp 2: Log-return A2C（λ = 0，消融对照）", "+2.56% ± 0.97%", "17.29% ± 0.30%", "0.2332 ± 0.0554", "-15.11% ± 0.81%", "0.0045 ± 0.0019"),
        ("Exp 3: Risk A2C（λ* = 0.001，Val 选定）", "+3.15% ± 0.73%", "17.33% ± 0.32%", "0.2664 ± 0.0410", "-15.00% ± 0.76%", "0.0030 ± 0.0003"),
        ("Exp 4: Risk A2C（λ = 0.003）", "+2.45% ± 1.71%", "17.43% ± 0.44%", "0.2254 ± 0.0971", "-15.48% ± 0.99%", "0.0044 ± 0.0025"),
        ("Exp 5: Risk A2C（λ = 0.005）", "+1.50% ± 0.35%", "17.32% ± 0.50%", "0.1731 ± 0.0202", "-15.65% ± 0.42%", "0.0051 ± 0.0024"),
    ]

    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(0.55), Inches(1.42), Inches(12.23), Inches(3.22)
    )
    tbl = tbl_shape.table
    col_widths = [3.98, 1.65, 1.65, 1.65, 1.65, 1.65]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    tbl.rows[0].height = Inches(0.46)
    for ci, htext in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htext
        r.font.name = FONT_CN
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, row_vals in enumerate(rows, start=1):
        tbl.rows[ri].height = Inches(0.46)
        is_best = ri == 4  # Exp 3: λ* = 0.001
        bg_color = C_BLUE_HILITE if is_best else (C_WHITE if ri % 2 == 1 else C_ROW_ALT)
        for ci, val in enumerate(row_vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_color
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_CN if ci == 0 else FONT_EN
            r.font.size = Pt(10.5)
            r.font.bold = is_best
            r.font.color.rgb = C_BLUE if is_best else C_TEXT_DARK

    # Bottom dual cards (y = 4.86 .. 6.76, clear of footer at 6.98)
    add_card(
        slide,
        left=0.55,
        top=4.84,
        width=5.98,
        height=1.92,
        title="2017 验证集零泄漏选参（251 交易日）",
        bullets=[
            "• 在 λ ∈ {0, 0.001, 0.003, 0.005} 四个候选组中，λ* = 0.001 取得最高验证集夏普（4.0735 ± 0.2445）、最低波动（6.45%）与最低日均换手（0.0025）。",
            "• 整个调参与模型选择过程严格限定在 2017 验证集，2018 测试集全程闭卷仅评估一次，杜绝测试集信息泄漏。",
        ],
        accent_side="left",
        title_pt=12.0,
        body_pt=10.5,
    )
    add_card(
        slide,
        left=6.80,
        top=4.84,
        width=5.98,
        height=1.92,
        title="核心实测突破与可复现保障",
        bullets=[
            "• 测试集全面领先：λ* = 0.001 夏普达 0.2664（较原版 +26.5%、较等权 +16.5%），累计收益 +3.15%、回撤最浅（-15.00%）、换手降 21%。",
            "• 数据与工程核验：道琼斯 2009–2018 完整可用 N = 28 股（DOW 2019-03 上市、WBA 退市），全部 15 个模型通过 51/51 自动化单测与权重归一校验。",
        ],
        accent_side="left",
        title_pt=12.0,
        body_pt=10.5,
    )


def build_slide18_body(src_slide17, slide) -> None:
    """Slide #18: Side-by-side cumulative return & drawdown curves + 3 takeaway cards."""
    clone_chrome(
        src_slide17,
        slide,
        title="测试集累计收益与逐日回撤曲线实测对比",
        subtitle="2018 年独立测试集（251 交易日）3 随机种子平均净值曲线与 Q4 极端行情回撤对比",
        page_str="18 / 22",
    )

    # Top side-by-side plots (y = 1.40 .. 4.42)
    add_fitted_picture(slide, FIG_CUMRET, box_l=0.55, box_t=1.40, box_w=5.98, box_h=3.02)
    add_fitted_picture(slide, FIG_DD, box_l=6.80, box_t=1.40, box_w=5.98, box_h=3.02)

    # Captions (y = 4.46 .. 4.74)
    for x, cap in [
        (0.55, "图 1：2018 测试集累计收益曲线（紫色加粗线为验证集选定 λ* = 0.001）"),
        (6.80, "图 2：2018 测试集逐日回撤曲线（突出 Q4 市场急跌期抗跌表现）"),
    ]:
        tb = slide.shapes.add_textbox(Inches(x), Inches(4.46), Inches(5.98), Inches(0.28))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = cap
        r.font.name = FONT_CN
        r.font.size = Pt(9.5)
        r.font.color.rgb = C_TEXT_MUTED

    # Bottom 3 horizontal cards (y = 4.86 .. 6.76)
    cards = [
        (
            "牛熊反差印证改进动机",
            [
                "• 2017 牛市原版 A2C 收益 +30.81% / 夏普 4.28；",
                "• 但 2018 震荡市夏普降至 0.2106，不及每日等权（0.2286），暴露无风险约束短板。",
            ],
        ),
        (
            "适度风险惩罚全程领跑",
            [
                "• λ* = 0.001 在 2018 下半年持续位于曲线最上方；",
                "• Q4 暴跌期保持全场最浅最大回撤（-15.00%）与最高期末收益（+3.15%）。",
            ],
        ),
        (
            "过度惩罚反伤收益表现",
            [
                "• λ = 0.005（粉色线）惩罚过强导致过度保守；",
                "• 期末收益跌至 +1.50%、最大回撤加深至 -15.65%，落于全场最底。",
            ],
        ),
    ]
    cw = 3.92
    gap = 0.235
    for idx, (ctitle, cbullets) in enumerate(cards):
        add_card(
            slide,
            left=0.55 + idx * (cw + gap),
            top=4.84,
            width=cw,
            height=1.92,
            title=ctitle,
            bullets=cbullets,
            accent_side="top",
            title_pt=11.5,
            body_pt=10.0,
        )


def build_slide19_body(src_slide17, slide) -> None:
    """Slide #19: Lambda sensitivity 2x2 figure on left + 3 vertical analysis cards on right."""
    clone_chrome(
        src_slide17,
        slide,
        title="风险系数 λ 敏感性分析、消融验证与边界讨论",
        subtitle="剥离对数收益缩放与协方差风险惩罚各自贡献，验证倒 U 型收益–风险权衡规律",
        page_str="19 / 22",
    )

    # Left main 2x2 sensitivity plot (width ~7.42 in, height ~5.02 in)
    add_fitted_picture(slide, FIG_SENS, box_l=0.55, box_t=1.40, box_w=7.42, box_h=5.04)
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(6.48), Inches(7.42), Inches(0.28))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "图 3：λ ∈ {0, 0.001, 0.003, 0.005} 四项核心指标敏感性（3 种子均值 ± 标准差；虚线为基线参考）"
    r.font.name = FONT_CN
    r.font.size = Pt(9.0)
    r.font.color.rgb = C_TEXT_MUTED

    # Right 3 stacked cards (x = 8.20 .. 12.78, width = 4.58 in)
    rcards = [
        (
            "1. 消融链条清晰剥离贡献",
            [
                "• Exp 1 → Exp 2 (λ=0)：仅改对数收益尺度即令测试集夏普从 0.2106 提至 0.2332；",
                "• Exp 2 → Exp 3 (λ*=0.001)：加入协方差惩罚后再跃升至 0.2664，证实净增益。",
            ],
        ),
        (
            "2. 倒 U 型数量级匹配机理",
            [
                "• 事前年化波动约 12.4%，λ=0.001 时惩罚项（1.24×10⁻⁴）与日收益同量级起良性正则作用；",
                "• λ=0.005 时惩罚项（6.2×10⁻⁴）压倒收益信号，引发策略退化。",
            ],
        ),
        (
            "3. 换手抑制与诚实边界",
            [
                "• λ=0.001 日均换手 0.0030 较原版降 21%（跨种子最稳），扣费后优势将更明显；",
                "• 受全仓多头无现金约束，2018 普跌下各组系统性波动均约 17.3%，后续可引入现金避险。",
            ],
        ),
    ]
    ch = 1.66
    cgap = 0.19
    for idx, (ctitle, cbullets) in enumerate(rcards):
        add_card(
            slide,
            left=8.20,
            top=1.40 + idx * (ch + cgap),
            width=4.58,
            height=ch,
            title=ctitle,
            bullets=cbullets,
            accent_side="left",
            title_pt=11.5,
            body_pt=9.8,
        )


def move_slide(prs: Presentation, old_idx: int, new_idx: int) -> None:
    """Move slide at 0-based old_idx to 0-based new_idx inside sldIdLst."""
    sldIdLst = prs.slides._sldIdLst
    el = sldIdLst[old_idx]
    sldIdLst.remove(el)
    sldIdLst.insert(new_idx, el)


def update_all_page_numbers(prs: Presentation) -> None:
    """Update existing 'XX / 20' page counters across all slides to 'XX / 22'."""
    total = len(prs.slides)
    pat = re.compile(r"^\s*\d{1,2}\s*/\s*\d{1,2}\s*$")
    for idx, slide in enumerate(prs.slides, start=1):
        target_str = f"{idx:02d} / {total}"
        for sh in slide.shapes:
            if sh.has_text_frame and pat.match(sh.text_frame.text.strip()):
                set_text_preserving_style(sh, target_str)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(BACKUP_PPTX))
    assert len(prs.slides) == 20, f"Expected 20 slides in original, got {len(prs.slides)}"

    slide17 = prs.slides[16]
    blank_layout = slide17.slide_layout

    # Append 2 new slides using the exact same layout as original Slide #17
    slide18 = prs.slides.add_slide(blank_layout)
    slide19 = prs.slides.add_slide(blank_layout)

    # Clone chrome onto #18 and #19 BEFORE modifying #17 body (header [0..6] unchanged)
    build_slide18_body(slide17, slide18)
    build_slide19_body(slide17, slide19)
    build_slide17_body(slide17)

    # Reorder: move appended slides (indices 20, 21) to right after Slide #17 (indices 17, 18)
    move_slide(prs, 20, 17)
    move_slide(prs, 21, 18)

    # Update all page numbers (04 / 22 .. 21 / 22)
    update_all_page_numbers(prs)

    prs.save(str(OUT_PPTX))
    print(f"Saved lossless updated PPTX -> {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")

    # Strict post-save verification
    with zipfile.ZipFile(BACKUP_PPTX) as zo, zipfile.ZipFile(OUT_PPTX) as zn:
        om = [n for n in zo.namelist() if n.startswith("ppt/media/")]
        nm = [n for n in zn.namelist() if n.startswith("ppt/media/")]
        print(f"Media check: orig={len(om)} -> new={len(nm)} (all original preserved + 3 new plots)")
        assert len(nm) >= len(om) + 3, f"Media lost! orig={len(om)}, new={len(nm)}"

    vprs = Presentation(str(OUT_PPTX))
    assert len(vprs.slides) == 22, f"Expected 22 slides, got {len(vprs.slides)}"
    W, H = vprs.slide_width.inches, vprs.slide_height.inches
    for idx, sl in enumerate(vprs.slides, start=1):
        texts = [sh.text_frame.text.strip() for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        assert not any(re.search(r"\b\d{1,2}\s*/\s*20\b", t) for t in texts), f"Stale '/ 20' found on slide #{idx}"
        assert not any("待实验" in t for t in texts), f"Stale '待实验' found on slide #{idx}"
        if idx in (17, 18, 19):
            for sh in sl.shapes:
                l, t, w, h = sh.left.inches, sh.top.inches, sh.width.inches, sh.height.inches
                assert l >= -0.02 and t >= -0.02 and l + w <= W + 0.05 and t + h <= H + 0.05, (
                    f"OOB shape on slide #{idx}: ({l:.2f},{t:.2f},{w:.2f}x{h:.2f})"
                )
        print(f"  #{idx:02d} (shapes={len(sl.shapes):2d}): {' | '.join(texts[:3]).replace(chr(10), ' ')[:95]}")
    print("ALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
