"""The case report as a PDF: decision, X-ray + Grad-CAM, findings table, then the written report.

Only reads the final state; never changes it. reportlab draws the PDF, with the DejaVu fonts bundled in
app/static/fonts so any character the LLM writes (quotes, dashes, Greek letters) prints.
"""
from __future__ import annotations

import html
import io
import re
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.render import SIGNAL, decision_view
from contracts import DISCLAIMER

FONTS = Path(__file__).parent / "static" / "fonts"
TONE = {"ok": ("#ECFDF5", "#047857"), "warn": ("#FFFBEB", "#B45309"),
        "stop": ("#FEF2F2", "#B91C1C"), "neutral": ("#F1F5F9", "#334155")}
INK, MUTED, LINE, SOFT, BLUE = (colors.HexColor(c) for c in ("#0F172A", "#64748B", "#CBD5E1", "#F1F5F9", "#0B5CAD"))
PAGE_W = A4[0] - 36 * mm


def _fonts() -> None:
    if "RA" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("RA", str(FONTS / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("RA-B", str(FONTS / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("RA", normal="RA", bold="RA-B", italic="RA", boldItalic="RA-B")


def _styles() -> dict[str, ParagraphStyle]:
    base = dict(fontName="RA", textColor=INK)
    return {
        "title": ParagraphStyle("title", fontName="RA-B", fontSize=17, leading=21, textColor=INK),
        "sub": ParagraphStyle("sub", fontSize=8.5, leading=11.5, **{**base, "textColor": MUTED}),
        "h": ParagraphStyle("h", fontName="RA-B", fontSize=11.5, leading=15, textColor=BLUE,
                            spaceBefore=9, spaceAfter=3, keepWithNext=1),
        "body": ParagraphStyle("body", fontSize=9.5, leading=13.5, spaceAfter=3, **base),
        "bullet": ParagraphStyle("bullet", fontSize=9.5, leading=13.5, leftIndent=12, bulletIndent=2,
                                 spaceAfter=1, **base),
        "cell": ParagraphStyle("cell", fontSize=8.5, leading=11, **base),
        "cellb": ParagraphStyle("cellb", fontName="RA-B", fontSize=8.5, leading=11, textColor=INK),
        "cap": ParagraphStyle("cap", fontSize=7.8, leading=10, **{**base, "textColor": MUTED}),
        "dt": ParagraphStyle("dt", fontName="RA-B", fontSize=11, leading=14, textColor=INK),
        "dm": ParagraphStyle("dm", fontSize=9.5, leading=13, **base),
    }


def _inline(text: str) -> str:
    """Markdown inline -> reportlab markup: escape, **bold**, `code`, [text](url)."""
    out = html.escape(text, quote=False)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<link href="\2" color="#0B5CAD">\1</link>', out)


def _markdown(report_md: str, st: dict) -> list:
    """The report's own structure: '#'/'##'/'###' headings, '- ' bullets, paragraphs."""
    flow, para = [], []

    def flush():
        if para:
            flow.append(Paragraph(_inline(" ".join(para)), st["body"]))
            para.clear()

    for raw in report_md.splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith("#"):
            flush()
            flow.append(Paragraph(_inline(line.lstrip("#").strip()), st["h"]))
        elif line[:2] in ("- ", "* "):
            flush()
            flow.append(Paragraph(_inline(line[2:]), st["bullet"], bulletText="•"))
        else:
            para.append(line)
    flush()
    return flow


def _pictures(final: dict, names: dict, st: dict) -> list:
    """The X-ray, then Grad-CAM for up to two flagged classes, side by side (files that exist only)."""
    shots = [(final.get("image_path", ""), "Chest X-ray")]
    for label, path in list(((final.get("image_result") or {}).get("heatmaps") or {}).items())[:2]:
        shots.append((path, f"Grad-CAM — {names.get(label, label)}"))
    shots = [(p, c) for p, c in shots if p and Path(p).is_file()]
    if not shots:
        return []
    side = min(58 * mm, (PAGE_W - 6 * mm * (len(shots) - 1)) / len(shots))
    cells = []
    for path, caption in shots:
        try:
            cells.append([Image(path, width=side, height=side, kind="proportional"), Paragraph(caption, st["cap"])])
        except Exception:                          # noqa: BLE001 — a bad image file must not stop the PDF
            continue
    if not cells:
        return []
    grid = Table([[c[0] for c in cells], [c[1] for c in cells]], colWidths=[side + 6 * mm] * len(cells), hAlign="LEFT")
    grid.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return [grid, Spacer(1, 6)]


def _findings(final: dict, names: dict, st: dict) -> list:
    fused = (final.get("fused") or {}).get("findings") or []
    if not fused:
        return []
    rows = [[Paragraph(h, st["cellb"]) for h in
             ("Finding", "Image", "Clinical text", "Combined", "Threshold", "Status")]]
    for f in fused:
        status = "conflict" if f["conflict"] else ("flagged" if f["above_threshold"] else "—")
        rows.append([Paragraph(c, st["cellb" if f["above_threshold"] else "cell"]) for c in (
            names.get(f["label"], f["label"]), f"{f['p_image']:.2f}", SIGNAL.get(f["s_text"], ("—",))[0],
            f"{f['p_fused']:.2f}", f"{f['threshold']:.2f}", status)])
    t = Table(rows, colWidths=[46 * mm, 20 * mm, 34 * mm, 22 * mm, 22 * mm, 30 * mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    beta = (final.get("fused") or {}).get("beta")
    return [t, Paragraph(f"Calibrated probabilities. Combined = image and text fused in log-odds (β = {beta}). "
                         "Flagged = combined probability above the class threshold.", st["cap"]), Spacer(1, 4)]


def report_pdf(final: dict, names: dict | None = None) -> bytes:
    """PDF bytes for one analysed case."""
    _fonts()
    st, names = _styles(), names or {}
    tone, title, message = decision_view(final, names)
    bg, fg = TONE.get(tone, TONE["neutral"])
    reasons = ", ".join(r["code"] for r in final.get("reasons", []))
    box = Table([[Paragraph(f'<font color="{fg}">{html.escape(title)}</font>', st["dt"])],
                 [Paragraph(html.escape(message), st["dm"])]]
                + ([[Paragraph(f"Reasons: {html.escape(reasons)}", st["cap"])]] if reasons else []),
                colWidths=[PAGE_W])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                             ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(fg)),
                             ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, 0), 7),
                             ("BOTTOMPADDING", (0, -1), (-1, -1), 7)]))
    story = [Paragraph("RadAgent — case report", st["title"]),
             Paragraph(f"Case {html.escape(str(final.get('case_id', '')))} · {date.today().isoformat()} · "
                       f"{html.escape(DISCLAIMER)}", st["sub"]),
             Spacer(1, 8), box, Spacer(1, 8)]
    story += _pictures(final, names, st) + _findings(final, names, st) + _markdown(final.get("report_md", ""), st)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("RA", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, f"RadAgent · {DISCLAIMER}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, str(doc.page))
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                      bottomMargin=16 * mm, title=f"RadAgent report — {final.get('case_id', '')}",
                      author="RadAgent").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
