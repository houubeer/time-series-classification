"""Render Report.md to Report.pdf using reportlab.

We do a small purpose-built parser that handles exactly the markdown subset
in Report.md: H1/H2, bold/italic inline, tables (pipe-style), images, and
plain paragraphs.
"""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, KeepTogether,
)
import re

MD = Path("Report.md").read_text(encoding="utf-8")

# -------- strip YAML frontmatter ----------
if MD.startswith("---"):
    end = MD.find("\n---", 3)
    MD = MD[end + 4:].lstrip()

styles = getSampleStyleSheet()

H1 = ParagraphStyle(
    "H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=15, leading=19, spaceBefore=12, spaceAfter=6,
    textColor=colors.HexColor("#1a3a6b"),
)
H2 = ParagraphStyle(
    "H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=12, leading=15, spaceBefore=10, spaceAfter=4,
    textColor=colors.HexColor("#1a3a6b"),
)
H3 = ParagraphStyle(
    "H3", parent=styles["Heading3"], fontName="Helvetica-Bold",
    fontSize=11, leading=14, spaceBefore=6, spaceAfter=3,
    textColor=colors.HexColor("#333333"),
)
BODY = ParagraphStyle(
    "BODY", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=10, leading=13.5, spaceAfter=4, alignment=TA_LEFT,
)
CAPTION = ParagraphStyle(
    "CAPTION", parent=BODY, fontSize=9, leading=11, alignment=TA_CENTER,
    textColor=colors.HexColor("#555555"), spaceBefore=2,
)
LISTITEM = ParagraphStyle(
    "LI", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=2,
)

TITLE = ParagraphStyle(
    "TITLE", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=20, leading=24, alignment=TA_CENTER, spaceAfter=4,
    textColor=colors.HexColor("#1a3a6b"),
)
SUB = ParagraphStyle(
    "SUB", parent=BODY, alignment=TA_CENTER, fontSize=11, leading=14,
    spaceAfter=14, textColor=colors.HexColor("#555555"),
)


def inline_md(text):
    """Convert a subset of inline markdown to reportlab markup.

    - `code`   →  <font face="Courier">code</font>
    - **bold** →  <b>bold</b>
    - *italic* →  <i>italic</i>
    - <,>,&    → entity-escape (only when not part of our own tags)
    """
    # Escape XML metacharacters first.
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # `code`
    text = re.sub(
        r"`([^`]+)`",
        lambda m: f'<font face="Courier" size="9">{m.group(1)}</font>',
        text,
    )
    # **bold**  (non-greedy)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # *italic* (avoid eating ** which is already gone)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<i>\1</i>", text)
    return text


def parse_table(lines, start):
    """Parse a markdown pipe-table starting at lines[start]; return (Table, end_idx)."""
    header = [c.strip() for c in lines[start].strip().strip("|").split("|")]
    # next line is the separator |---|---|...
    aligns = []
    for cell in lines[start + 1].strip().strip("|").split("|"):
        cell = cell.strip()
        if cell.startswith(":") and cell.endswith(":"):
            aligns.append("CENTER")
        elif cell.endswith(":"):
            aligns.append("RIGHT")
        else:
            aligns.append("LEFT")

    body = []
    i = start + 2
    while i < len(lines) and lines[i].strip().startswith("|"):
        body.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1

    # Build cells as Paragraphs so wrapping and inline markdown work.
    cell_style = ParagraphStyle(
        "tcell", parent=BODY, fontSize=9, leading=11, spaceAfter=0,
    )
    header_style = ParagraphStyle(
        "thead", parent=cell_style, fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    table_data = [[Paragraph(inline_md(h), header_style) for h in header]]
    for row in body:
        table_data.append([Paragraph(inline_md(c), cell_style) for c in row])

    n_cols = len(header)
    # Column widths: first column wider, rest equal.
    avail = 16.5 * cm
    if n_cols == 2:
        col_widths = [avail * 0.6, avail * 0.4]
    elif n_cols == 3:
        col_widths = [avail * 0.5, avail * 0.25, avail * 0.25]
    else:
        col_widths = [avail / n_cols] * n_cols

    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a6b")),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING",    (0, 0), (-1, -1), 3),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#999999")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f3f5fa")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ])
    for col_idx, a in enumerate(aligns):
        style.add("ALIGN", (col_idx, 0), (col_idx, -1), a)
    tbl.setStyle(style)
    return tbl, i


def build():
    doc = SimpleDocTemplate(
        "Report.pdf", pagesize=A4,
        leftMargin=2.2 * cm, rightMargin=2.2 * cm,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="Time Series Appliance Classification — Group Project Report",
    )
    flow = []

    # Title block
    flow.append(Paragraph("Time Series Appliance Classification", TITLE))
    flow.append(Paragraph("Group Project Report — ENSIA, TSAC 2025/2026", SUB))

    lines = MD.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.rstrip()

        if not s.strip():
            i += 1
            continue

        # Headings
        if s.startswith("# "):
            flow.append(Paragraph(inline_md(s[2:].strip()), H1))
            i += 1; continue
        if s.startswith("## "):
            flow.append(Paragraph(inline_md(s[3:].strip()), H2))
            i += 1; continue
        if s.startswith("### "):
            flow.append(Paragraph(inline_md(s[4:].strip()), H3))
            i += 1; continue

        # Image:  ![caption](path){...}
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)(\{[^}]*\})?", s.strip())
        if m:
            caption, path, _ = m.groups()
            try:
                img = Image(path, width=14 * cm, height=11 * cm,
                            kind="proportional")
                grp = [img]
                if caption.strip():
                    grp.append(Paragraph("Figure: " + inline_md(caption), CAPTION))
                flow.append(KeepTogether(grp))
                flow.append(Spacer(1, 6))
            except Exception:
                flow.append(Paragraph(
                    f"[Image not found: {path}]", BODY))
            i += 1; continue

        # Table
        if s.lstrip().startswith("|") and i + 1 < len(lines) and re.search(
            r"^\s*\|?[\s:|-]+\|[\s:|-]+", lines[i + 1]
        ):
            tbl, j = parse_table(lines, i)
            flow.append(KeepTogether([tbl, Spacer(1, 6)]))
            i = j; continue

        # Bullet list (with indented continuation lines)
        if s.lstrip().startswith("* ") or s.lstrip().startswith("- "):
            bullets = []
            while i < len(lines) and (
                lines[i].lstrip().startswith("* ")
                or lines[i].lstrip().startswith("- ")
            ):
                txt = lines[i].lstrip()[2:].strip()
                i += 1
                # Consume continuation lines (indented, non-empty, not a list marker)
                while i < len(lines):
                    nxt = lines[i]
                    if (nxt and nxt[0].isspace() and nxt.strip()
                        and not nxt.lstrip().startswith(("* ", "- "))
                        and not re.match(r"^\s*\d+\.\s+", nxt)):
                        txt = txt + " " + nxt.strip()
                        i += 1
                    else:
                        break
                bullets.append(Paragraph(f"• {inline_md(txt)}", LISTITEM))
            flow.extend(bullets)
            continue

        # Numbered list (with indented continuation lines)
        if re.match(r"^\s*\d+\.\s+", s):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                m2 = re.match(r"^\s*(\d+)\.\s+(.*)$", lines[i])
                num, txt = m2.group(1), m2.group(2).strip()
                i += 1
                # Consume continuation lines (indented, non-empty, not a list marker)
                while i < len(lines):
                    nxt = lines[i]
                    if (nxt and nxt[0].isspace() and nxt.strip()
                        and not nxt.lstrip().startswith(("* ", "- "))
                        and not re.match(r"^\s*\d+\.\s+", nxt)):
                        txt = txt + " " + nxt.strip()
                        i += 1
                    else:
                        break
                items.append(Paragraph(f"{num}. {inline_md(txt)}", LISTITEM))
            flow.extend(items)
            continue

        # Plain paragraph — join with following non-empty, non-heading lines
        para = [s]
        i += 1
        while i < len(lines):
            nxt = lines[i].rstrip()
            if (not nxt.strip()
                or nxt.startswith("#")
                or nxt.lstrip().startswith("|")
                or nxt.lstrip().startswith("* ")
                or nxt.lstrip().startswith("- ")
                or nxt.lstrip().startswith("!")
                or re.match(r"^\s*\d+\.\s+", nxt)):
                break
            para.append(nxt)
            i += 1
        text = " ".join(p.strip() for p in para)
        flow.append(Paragraph(inline_md(text), BODY))

    doc.build(flow)
    print(f"Wrote Report.pdf  ({Path('Report.pdf').stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
