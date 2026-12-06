"""Shared logic for DentaScan AI (Streamlit edition): thresholds, quadrants, annotation, PDF."""
from __future__ import annotations

import io
from datetime import datetime
from typing import List
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

IMGSZ, RAW_CONF, IOU = 1024, 0.15, 0.45

CLASS_META = {
    "BDC-BDR": {"label": "BDC-BDR (Broken Down Crown / Root)", "color": "#8B5CF6", "icon": "🟣", "threshold": 0.40,
        "note": "Broken-down crown or retained root. Assess restorability, remaining tooth structure and periodontal support to decide between restoration and extraction."},
    "Caries": {"label": "Caries (Dental Cavities)", "color": "#F59E0B", "icon": "🟡", "threshold": 0.28,
        "note": "Radiolucent area consistent with possible dental caries. Clinical examination and bitewing or intraoral radiographs are recommended to confirm lesion depth and possible pulpal involvement."},
    "Fractured Teeth": {"label": "Fractured Teeth", "color": "#F97316", "icon": "🟠", "threshold": 0.35,
        "note": "Possible tooth fracture. Correlate with symptoms such as pain on biting or temperature sensitivity, and with clinical tests (percussion, bite test, transillumination) before deciding on restoration or extraction."},
    "Impacted teeth": {"label": "Impacted teeth", "color": "#06B6D4", "icon": "🔵", "threshold": 0.35,
        "note": "Possible impacted tooth. Evaluate angulation, depth and proximity to adjacent teeth and anatomical structures. Consider CBCT imaging if surgical planning is required."},
    "Infection": {"label": "Infection (Periapical / Root Infection)", "color": "#EF4444", "icon": "🔴", "threshold": 0.42,
        "note": "Periapical radiolucency suggestive of possible root infection. Clinical evaluation, pulp vitality testing and endodontic assessment are recommended; urgent review if swelling, fever or severe pain is present."},
}
CLASS_ORDER = list(CLASS_META)
FALLBACK = {"label": "Unclassified finding", "color": "#94A3B8", "icon": "⚪", "threshold": 0.40, "note": "Finding requires clinical correlation."}
QUADRANT_LABELS = {"Q1": "Upper Right Quadrant (Q1)", "Q2": "Upper Left Quadrant (Q2)", "Q3": "Lower Left Quadrant (Q3)", "Q4": "Lower Right Quadrant (Q4)"}
QUADRANT_ORDER = ["Q1", "Q2", "Q3", "Q4"]
DISCLAIMER = ("DentaScan AI is an artificial-intelligence decision-support tool. Its output is preliminary, may contain false "
              "positives or false negatives, and is NOT a diagnosis. All findings must be reviewed and confirmed by a licensed "
              "dentist or dental radiologist in combination with clinical examination before any treatment decision is made.")


def meta(name: str) -> dict:
    return CLASS_META.get(name, FALLBACK)


def quadrant_for(cx: float, cy: float, w: int, h: int) -> str:
    """Image-left = patient's right (OPG convention)."""
    left, top = cx < w / 2, cy < h / 2
    if top and left:
        return "Q1"
    if top:
        return "Q2"
    if not left:
        return "Q3"
    return "Q4"


def to_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
    return img.convert("RGB")


def detect(model, img: Image.Image) -> List[dict]:
    """One forward pass at imgsz=1024; keeps every detection >= 0.15 for later filtering."""
    res = model.predict(source=img, imgsz=IMGSZ, conf=RAW_CONF, iou=IOU, verbose=False)
    boxes, names = res[0].boxes, model.names
    w, h = img.size
    out = []
    if boxes is not None and len(boxes):
        for (x1, y1, x2, y2), conf, cls in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)):
            x1, x2, y1, y2 = max(0.0, float(x1)), min(float(w), float(x2)), max(0.0, float(y1)), min(float(h), float(y2))
            q = quadrant_for((x1 + x2) / 2, (y1 + y2) / 2, w, h)
            out.append({"class_name": names[int(cls)], "confidence": round(float(conf), 4),
                        "bbox": [x1, y1, x2, y2], "quadrant": q, "quadrant_label": QUADRANT_LABELS[q]})
    out.sort(key=lambda d: -d["confidence"])
    return out


def passes(d: dict, mode: str, thr: float) -> bool:
    return d["confidence"] >= (thr if mode == "manual" else meta(d["class_name"])["threshold"])


def select(dets: List[dict], mode: str, thr: float, hidden=()) -> List[dict]:
    order = {n: i for i, n in enumerate(CLASS_ORDER)}
    out = [d for d in dets if passes(d, mode, thr) and d["class_name"] not in hidden]
    out.sort(key=lambda d: (order.get(d["class_name"], 99), -d["confidence"]))
    return out


def _text_color(hex_color: str) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#111111" if (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.5 else "#FFFFFF"


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def annotate(img: Image.Image, dets: List[dict], labels: bool = True, conf: bool = True) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w = out.width
    lw, fs = max(2, round(w / 550)), max(14, round(w / 115))
    font, pad = _font(fs), max(3, fs // 4)
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        color = meta(d["class_name"])["color"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        parts = ([d["class_name"]] if labels else []) + ([f'{round(d["confidence"] * 100)}%'] if conf else [])
        if not parts:
            continue
        text = " ".join(parts)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        ty = y1 - (b - t) - 2 * pad
        if ty < 0:
            ty = y1
        draw.rectangle([x1, ty, x1 + (r - l) + 2 * pad, ty + (b - t) + 2 * pad], fill=color)
        draw.text((x1 + pad - l, ty + pad - t), text, font=font, fill=_text_color(color))
    return out


def summarize(dets: List[dict]) -> dict:
    groups = []
    for name in CLASS_ORDER + sorted({d["class_name"] for d in dets} - set(CLASS_ORDER)):
        items = [d for d in dets if d["class_name"] == name]
        if items:
            quads = [QUADRANT_LABELS[q] for q in QUADRANT_ORDER if any(d["quadrant"] == q for d in items)]
            groups.append({"name": name, "label": meta(name)["label"], "color": meta(name)["color"], "count": len(items),
                           "quadrants": quads, "max_conf": max(d["confidence"] for d in items), "note": meta(name)["note"]})
    nq = len({d["quadrant"] for d in dets})
    if dets:
        para = (f"The AI model identified {len(dets)} candidate finding{'s' if len(dets) != 1 else ''} across {nq} anatomical "
                f"quadrant{'s' if nq != 1 else ''}. The observations below are preliminary and require clinical confirmation.")
    else:
        para = ("No dental pathologies passed the selected detection threshold on this scan (healthy scan). This does not exclude "
                "disease: subtle or early lesions may fall below the threshold, so clinical examination remains essential.")
    return {"paragraph": para, "groups": groups}


TEAL, INK, MUTED = colors.HexColor("#0D7C75"), colors.HexColor("#0F1D22"), colors.HexColor("#566A6F")
LINE, SOFT = colors.HexColor("#CFDAD8"), colors.HexColor("#EEF3F2")


def build_pdf(info: dict, scan_id: str, created: datetime, original: Image.Image, dets: List[dict],
              mode: str, thr: float, hidden_count: int = 0) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title="DentaScan AI Diagnostic Report", author="DentaScan AI")
    width = doc.width
    base = ParagraphStyle("base", parent=getSampleStyleSheet()["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK)
    small = ParagraphStyle("small", parent=base, fontSize=8.5, leading=11.5, textColor=MUTED)
    cell = ParagraphStyle("cell", parent=base, fontSize=9, leading=12)
    cell_b = ParagraphStyle("cell_b", parent=cell, fontName="Helvetica-Bold")
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=TEAL, spaceBefore=12, spaceAfter=5)
    title = ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=colors.white)
    sub = ParagraphStyle("sub", parent=base, fontSize=10, leading=14, textColor=colors.HexColor("#CDEBE8"))
    story = []

    band = Table([[Paragraph("DentaScan AI Diagnostic Report", title)], [Paragraph("AI-assisted panoramic (OPG) radiograph analysis", sub)]], colWidths=[width])
    band.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TEAL), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                              ("TOPPADDING", (0, 0), (0, 0), 12), ("BOTTOMPADDING", (0, 0), (0, 0), 2), ("TOPPADDING", (0, 1), (0, 1), 0), ("BOTTOMPADDING", (0, 1), (0, 1), 12)]))
    story += [band, Spacer(1, 8)]

    mode_text = "Smart Clinical Mode (class-specific thresholds)" if mode == "smart" else f"Manual confidence threshold: {round(thr * 100)}%"
    date_text = created.astimezone().strftime("%d %b %Y, %H:%M %Z")

    def P(text, style=cell):
        return Paragraph(escape(text) if text else "Not provided", style)

    t = Table([[P("Patient name", cell_b), P(info.get("name", "")), P("Patient ID", cell_b), P(info.get("pid", ""))],
               [P("Age", cell_b), P(info.get("age", "")), P("Gender", cell_b), P(info.get("gender", ""))],
               [P("Scan date", cell_b), P(date_text), P("Report ID", cell_b), P(scan_id[:8].upper())],
               [P("Detection mode", cell_b), P(mode_text), "", ""]],
              colWidths=[width * 0.17, width * 0.33, width * 0.17, width * 0.33])
    t.setStyle(TableStyle([("SPAN", (1, 3), (3, 3)), ("BACKGROUND", (0, 0), (0, -1), SOFT), ("BACKGROUND", (2, 0), (2, 2), SOFT),
                           ("BOX", (0, 0), (-1, -1), 0.6, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story += [Paragraph("Patient information", h2), t]

    ann = annotate(original, dets)
    if ann.width > 2200:
        ann = ann.resize((2200, round(ann.height * 2200 / ann.width)), Image.LANCZOS)
    ib = io.BytesIO()
    ann.save(ib, "JPEG", quality=88)
    ib.seek(0)
    dw, dh = width, width * ann.height / ann.width
    if dh > 105 * mm:
        dw, dh = dw * 105 * mm / dh, 105 * mm
    story += [Paragraph("AI annotated OPG X-ray", h2), RLImage(ib, width=dw, height=dh)]
    story += [Spacer(1, 3), Paragraph("   ".join(f'<font color="{meta(n)["color"]}"><b>[]</b></font> {escape(n)}' for n in CLASS_ORDER), small)]

    story.append(Paragraph("Structured findings", h2))
    if dets:
        rows = [[Paragraph(x, head) for x in ("#", "Condition", "Anatomical quadrant", "Confidence")]]
        for i, d in enumerate(dets, 1):
            rows.append([Paragraph(str(i), cell), Paragraph(f'<font color="{meta(d["class_name"])["color"]}"><b>{escape(d["class_name"])}</b></font>', cell),
                         Paragraph(QUADRANT_LABELS[d["quadrant"]], cell), Paragraph(f'{d["confidence"] * 100:.1f}%', cell)])
        tb = Table(rows, colWidths=[10 * mm, 60 * mm, width - 100 * mm, 30 * mm], repeatRows=1)
        tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), TEAL), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
                                ("BOX", (0, 0), (-1, -1), 0.6, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        story.append(tb)
    else:
        ok = Table([[Paragraph('<font color="#15803D"><b>No Dental Pathologies Detected (Healthy Scan)</b></font>', cell)]], colWidths=[width])
        ok.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E8F6EC")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#86CE9B")),
                                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        story.append(ok)
    if hidden_count:
        story += [Spacer(1, 3), Paragraph(f"{hidden_count} finding(s) passing the threshold were excluded by the class filter.", small)]

    s = summarize(dets)
    story += [Paragraph("Preliminary Dental Finding Summary", h2), Paragraph(escape(s["paragraph"]), base)]
    for g in s["groups"]:
        story += [Spacer(1, 5),
                  Paragraph(f'<font color="{g["color"]}"><b>{escape(g["label"])}</b></font> - {g["count"]} finding{"s" if g["count"] != 1 else ""} in '
                            f'{escape(", ".join(g["quadrants"]))} (highest confidence {g["max_conf"] * 100:.1f}%).', base),
                  Paragraph(escape(g["note"]), small)]

    disc = Table([[Paragraph("<b>Medical disclaimer.</b> " + escape(DISCLAIMER), ParagraphStyle("d", parent=small, textColor=colors.HexColor("#7A2E0E")))]], colWidths=[width])
    disc.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF4E5")), ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#F2B56B")),
                              ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [Spacer(1, 12), KeepTogether([disc])]

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(MUTED)
        c.drawString(18 * mm, 10 * mm, "DentaScan AI - AI decision-support output. Not a diagnosis.")
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {d.page}"); c.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
