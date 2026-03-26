"""Generate a 4-page test PDF with text, tables, and an embedded image.

The PDF is designed for testing VLM and auto-VLM parser modes:
  - Page 1: Text-only (company overview)
  - Page 2: Table with financial results
  - Page 3: Embedded bar chart image + caption text
  - Page 4: Text-only (partnerships & roadmap)

Usage:
    python scripts/create_test_pdf.py

Output:
    tests/fixtures/test_vlm_sample.pdf
"""

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def create_bar_chart(output_path: str) -> None:
    """Create a bar chart PNG using Pillow for embedding in the PDF."""
    width, height = 600, 400
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    # Try to use a built-in font, fall back to default
    try:
        font_title = ImageFont.truetype("arial.ttf", 20)
        font_label = ImageFont.truetype("arial.ttf", 14)
        font_value = ImageFont.truetype("arial.ttf", 16)
    except (OSError, IOError):
        font_title = ImageFont.load_default()
        font_label = font_title
        font_value = font_title

    # Chart title
    title = "NovaTech Solutions — Quarterly Revenue 2025"
    bbox = draw.textbbox((0, 0), title, font=font_title)
    title_w = bbox[2] - bbox[0]
    draw.text(((width - title_w) // 2, 15), title, fill="black", font=font_title)

    # Chart area
    chart_left = 80
    chart_right = width - 40
    chart_top = 60
    chart_bottom = height - 70
    chart_height = chart_bottom - chart_top

    # Y-axis
    draw.line([(chart_left, chart_top), (chart_left, chart_bottom)], fill="black", width=2)
    # X-axis
    draw.line([(chart_left, chart_bottom), (chart_right, chart_bottom)], fill="black", width=2)

    # Data
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    values = [12.4, 18.7, 24.1, 31.5]
    bar_colors = ["#3498DB", "#2ECC71", "#E67E22", "#E74C3C"]
    max_val = 35.0

    # Y-axis labels
    for v in [0, 10, 20, 30]:
        y = chart_bottom - int((v / max_val) * chart_height)
        draw.line([(chart_left - 5, y), (chart_left, y)], fill="black", width=1)
        draw.text((chart_left - 35, y - 8), f"${v}M", fill="black", font=font_label)

    # Bars
    num_bars = len(quarters)
    total_width = chart_right - chart_left
    bar_width = total_width // (num_bars * 2)
    gap = bar_width

    for i, (q, val, col) in enumerate(zip(quarters, values, bar_colors)):
        x1 = chart_left + gap + i * (bar_width + gap)
        x2 = x1 + bar_width
        bar_h = int((val / max_val) * chart_height)
        y1 = chart_bottom - bar_h
        y2 = chart_bottom

        draw.rectangle([x1, y1, x2, y2], fill=col, outline="black")

        # Value label above bar
        val_text = f"${val}M"
        vbbox = draw.textbbox((0, 0), val_text, font=font_value)
        vw = vbbox[2] - vbbox[0]
        draw.text(((x1 + x2 - vw) // 2, y1 - 22), val_text, fill="black", font=font_value)

        # Quarter label below bar
        qbbox = draw.textbbox((0, 0), q, font=font_label)
        qw = qbbox[2] - qbbox[0]
        draw.text(((x1 + x2 - qw) // 2, chart_bottom + 8), q, fill="black", font=font_label)

    # Y-axis title
    draw.text((10, chart_top + chart_height // 3), "Revenue", fill="black", font=font_label)

    # Legend
    legend_y = height - 30
    draw.text((chart_left, legend_y), "Source: NovaTech Solutions FY2025 Annual Report",
              fill="gray", font=font_label)

    img.save(output_path, "PNG")


def create_test_pdf(output_path: str) -> None:
    """Generate a 4-page PDF with text, table, and embedded image."""
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=18,
        spaceAfter=20,
    )
    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        fontSize=14,
        spaceAfter=10,
        spaceBefore=16,
    )
    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=11,
        leading=16,
        spaceAfter=10,
    )

    story = []

    # =========================================================================
    # PAGE 1: Text-only — Company Overview
    # =========================================================================
    story.append(Paragraph("NovaTech Solutions — Company Overview", title_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "NovaTech Solutions is a technology company founded in 2019 by "
        "Dr. Elena Vasquez in Silicon Valley, California. The company "
        "specializes in artificial intelligence solutions for enterprise "
        "data management and analytics. Since its founding, NovaTech has "
        "grown from a small startup of five employees to a multinational "
        "organization with over 300 team members across three continents.",
        body_style,
    ))

    story.append(Paragraph("Core Products", heading_style))
    story.append(Paragraph(
        "The company's flagship product, the DataBridge Platform, provides "
        "real-time data integration and transformation capabilities for "
        "Fortune 500 companies. DataBridge uses proprietary machine learning "
        "algorithms to automatically detect data schemas, resolve conflicts, "
        "and maintain data lineage across distributed systems.",
        body_style,
    ))
    story.append(Paragraph(
        "In 2023, NovaTech launched the NeuralCore Engine, an advanced "
        "natural language processing system designed for document understanding "
        "and knowledge extraction. NeuralCore is capable of processing over "
        "10,000 documents per hour with 97% accuracy in entity recognition "
        "and relationship mapping.",
        body_style,
    ))

    story.append(Paragraph("Market Position", heading_style))
    story.append(Paragraph(
        "NovaTech Solutions currently serves over 200 enterprise clients "
        "including major financial institutions, healthcare organizations, "
        "and government agencies. The company was recognized by Gartner as "
        "a 'Cool Vendor' in 2024 and was named to the Forbes AI 50 list "
        "for its innovative approach to knowledge graph technology.",
        body_style,
    ))

    # =========================================================================
    # PAGE 2: Table — Financial Results
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph(
        "NovaTech Solutions — Quarterly Financial Results FY2025", title_style,
    ))
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "The following table presents NovaTech Solutions' quarterly financial "
        "performance for fiscal year 2025. The company demonstrated strong "
        "revenue growth driven by expansion of the DataBridge Platform into "
        "new market segments and increased adoption of the NeuralCore Engine.",
        body_style,
    ))
    story.append(Spacer(1, 12))

    # Financial table
    table_data = [
        ["Quarter", "Revenue\n($M)", "Operating\nProfit ($M)", "Gross\nMargin", "Employees", "New\nClients"],
        ["Q1 2025", "12.4", "2.1", "68%", "145", "23"],
        ["Q2 2025", "18.7", "4.3", "72%", "198", "31"],
        ["Q3 2025", "24.1", "7.8", "75%", "267", "42"],
        ["Q4 2025", "31.5", "11.2", "78%", "312", "58"],
        ["FY Total", "86.7", "25.4", "73%", "312", "154"],
    ]

    table = Table(table_data, colWidths=[70, 75, 85, 65, 75, 65])
    table.setStyle(TableStyle([
        # Header row
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C3E50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
        # Data rows
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 10),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("ALIGN", (0, 1), (0, -1), "LEFT"),
        # Totals row
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#ECF0F1")),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        # Alternating row colors
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#FFFFFF")),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#F8F9FA")),
        ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#FFFFFF")),
        ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#F8F9FA")),
        # Grid
        ("GRID", (0, 0), (-1, -1), 1, colors.HexColor("#BDC3C7")),
        ("LINEBELOW", (0, 0), (-1, 0), 2, colors.HexColor("#2C3E50")),
        # Padding
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(table)
    story.append(Spacer(1, 16))

    story.append(Paragraph(
        "Key highlights: Full-year revenue reached $86.7 million, representing "
        "154% year-over-year growth. Operating margin improved from 17% in Q1 "
        "to 36% in Q4, reflecting operational leverage from the SaaS business "
        "model. The company added 154 new enterprise clients during the year.",
        body_style,
    ))

    # =========================================================================
    # PAGE 3: Image + Text — Revenue Chart
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph(
        "NovaTech Solutions — Revenue Growth Visualization", title_style,
    ))
    story.append(Spacer(1, 12))

    # Generate the bar chart image to a temp file
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        chart_path = tmp.name
    create_bar_chart(chart_path)

    # Embed the chart image
    img = RLImage(chart_path, width=5.5 * inch, height=3.7 * inch)
    story.append(img)
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "<b>Figure 1:</b> NovaTech Solutions quarterly revenue progression "
        "from Q1 to Q4 2025. The chart demonstrates consistent quarter-over-quarter "
        "growth, with Q4 revenue of $31.5 million representing a 154% increase "
        "over Q1. This growth trajectory was primarily driven by the DataBridge "
        "Platform expansion into the European healthcare market and the successful "
        "launch of the NeuralCore Engine in Q2 2025.",
        body_style,
    ))

    story.append(Paragraph(
        "The acceleration in Q3 and Q4 reflects the compounding effect of "
        "the company's land-and-expand sales strategy, where initial DataBridge "
        "deployments led to enterprise-wide rollouts and cross-selling of "
        "NeuralCore capabilities. Customer retention rate exceeded 95% "
        "throughout the fiscal year.",
        body_style,
    ))

    # =========================================================================
    # PAGE 4: Text-only — Partnerships & Roadmap
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph(
        "NovaTech Solutions — Strategic Partnerships and Future Roadmap",
        title_style,
    ))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Strategic Partnerships", heading_style))
    story.append(Paragraph(
        "In September 2025, NovaTech Solutions announced a strategic partnership "
        "with Quantum Dynamics Corp, a leading quantum computing company based "
        "in Zurich, Switzerland. The partnership aims to integrate quantum "
        "optimization algorithms into the DataBridge Platform, enabling "
        "customers to solve complex data routing and transformation problems "
        "that are computationally intractable with classical approaches.",
        body_style,
    ))
    story.append(Paragraph(
        "NovaTech has also established technology alliances with major cloud "
        "providers including Amazon Web Services, Microsoft Azure, and Google "
        "Cloud Platform. These partnerships ensure that the DataBridge Platform "
        "and NeuralCore Engine are available as managed services across all "
        "major cloud environments.",
        body_style,
    ))

    story.append(Paragraph("Project Aurora", heading_style))
    story.append(Paragraph(
        "Project Aurora is NovaTech's internal initiative to develop a "
        "next-generation autonomous data pipeline system. Led by Chief "
        "Technology Officer Dr. Marcus Chen, Project Aurora combines "
        "reinforcement learning with knowledge graph reasoning to create "
        "self-optimizing data workflows that adapt to changing business "
        "requirements without human intervention.",
        body_style,
    ))
    story.append(Paragraph(
        "Dr. Marcus Chen, who joined NovaTech in 2022 from Stanford "
        "University's AI Lab, has assembled a team of 45 researchers and "
        "engineers dedicated to Project Aurora. The project is expected to "
        "enter beta testing in Q2 2026, with general availability planned "
        "for Q4 2026.",
        body_style,
    ))

    story.append(Paragraph("Board of Directors", heading_style))
    story.append(Paragraph(
        "NovaTech's board includes Dr. Elena Vasquez (CEO and Chairperson), "
        "Dr. Marcus Chen (CTO), Sarah Kim (CFO), Professor James Whitfield "
        "(independent director, MIT), and Rajesh Patel (independent director, "
        "former VP at Alphabet). The board provides strategic oversight and "
        "governance as NovaTech prepares for its anticipated IPO in 2027.",
        body_style,
    ))

    # Build PDF
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        leftMargin=1 * inch,
        rightMargin=1 * inch,
    )
    doc.build(story)

    # Clean up temp chart image
    Path(chart_path).unlink(missing_ok=True)


def verify_pdf(pdf_path: str) -> None:
    """Verify the PDF has correct image detection properties for auto-vlm."""
    try:
        import pdfplumber
    except ImportError:
        print("  (pdfplumber not installed, skipping image detection verification)")
        return

    with pdfplumber.open(pdf_path) as pdf:
        print(f"  Pages: {len(pdf.pages)}")
        for i, page in enumerate(pdf.pages):
            img_count = len(page.images)
            text_len = len(page.extract_text() or "")
            tables = page.extract_tables()
            print(f"  Page {i}: images={img_count}, text_chars={text_len}, tables={len(tables)}")

        # Verify expectations
        assert len(pdf.pages) == 4, f"Expected 4 pages, got {len(pdf.pages)}"
        assert len(pdf.pages[0].images) == 0, "Page 0 should have no images"
        assert len(pdf.pages[1].images) == 0, "Page 1 should have no images"
        assert len(pdf.pages[2].images) >= 1, "Page 2 should have at least 1 image"
        assert len(pdf.pages[3].images) == 0, "Page 3 should have no images"
        print("  Image detection verification: PASSED")


def main():
    output_dir = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = str(output_dir / "test_vlm_sample.pdf")

    print(f"Generating test PDF: {output_path}")
    create_test_pdf(output_path)

    file_size = Path(output_path).stat().st_size
    print(f"Created: {output_path} ({file_size:,} bytes)")

    print("\nVerifying PDF structure...")
    verify_pdf(output_path)

    print("\nDone!")


if __name__ == "__main__":
    main()
