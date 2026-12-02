# report.py - Factory decision report (PDF)
import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def build_report(result, decision, reason, twin_rows, best_scenario, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(out_path, pagesize=A4, leftMargin=40, rightMargin=40,
                            topMargin=40, bottomMargin=40)
    story = []

    story.append(Paragraph("SmartFactory Assistant - Decision Report", styles["Title"]))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]))
    story.append(Spacer(1, 14))

    story.append(Paragraph("1. AI Recommendation", styles["Heading2"]))
    story.append(Paragraph(f"<b>Recommendation:</b> {result['action']}", styles["Normal"]))
    story.append(Paragraph(f"<b>Reasons:</b> {', '.join(result['reasons']) or 'koi risk nahi'}", styles["Normal"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("2. Evidence", styles["Heading2"]))
    evidence = [
        ["Source", "Result", "Confidence / value"],
        ["Sensor (RandomForest)", f"Failure risk {result['p_fail']:.0%}", "-"],
        ["Product photo (CNN)", result["label"], f"{result['conf']:.0%}"],
        ["Maintenance note (NLP)", f"Urgency {result['urgency']}",
         f"{result['machine_id']} | {result['issue']}"],
    ]
    t = Table(evidence, colWidths=[160, 170, 170])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f46e5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    story.append(Paragraph("3. Digital Twin: What-if Simulation", styles["Heading2"]))
    twin = [["Scenario", "Risk", "Units", "Downtime (hr)", "Cost"]]
    for r_ in twin_rows:
        twin.append([r_["scenario"], r_["risk"], r_["units_produced"],
                     r_["expected_downtime_hr"], r_["expected_cost"]])
    t2 = Table(twin, colWidths=[170, 60, 70, 90, 90])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f46e5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(t2)
    story.append(Paragraph(f"Lowest expected cost: <b>{best_scenario}</b>", styles["Normal"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("4. Human Decision", styles["Heading2"]))
    story.append(Paragraph(f"<b>Supervisor decision:</b> {decision}", styles["Normal"]))
    story.append(Paragraph(f"<b>Reason / feedback:</b> {reason or '-'}", styles["Normal"]))
    story.append(Spacer(1, 14))

    story.append(Paragraph(
        "<i>Ye report decision support hai. Final faisla supervisor ka hai. "
        "Models synthetic data par train hue hain, aur real factory par accuracy alag ho sakti hai.</i>",
        styles["Normal"]))

    doc.build(story)
    return out_path