from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

doc = Document()

# ── Page margins ──
for section in doc.sections:
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(3.0)
    section.right_margin  = Cm(2.0)

# ── Styles helpers ──
def set_font(run, name="Times New Roman", size=12, bold=False, italic=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold  = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)

def heading(text, level=1, center=False):
    p = doc.add_heading(text, level=level)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in p.runs:
        run.font.name = "Times New Roman"
    return p

def para(text, bold=False, italic=False, center=False, size=12, space_before=0, space_after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if not center else WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after  = Pt(space_after)
    run = p.add_run(text)
    set_font(run, size=size, bold=bold, italic=italic)
    return p

def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Inches(0.3 * (level + 1))
    run = p.add_run(text)
    set_font(run, size=11)
    return p

def numbered(text):
    p = doc.add_paragraph(style="List Number")
    run = p.add_run(text)
    set_font(run, size=11)
    return p

def page_break():
    doc.add_page_break()

def add_table(headers, rows, col_widths=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        for run in cell.paragraphs[0].runs:
            set_font(run, bold=True, size=10)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "1F3864")
        tcPr.append(shd)
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(255, 255, 255)
    for r_idx, row_data in enumerate(rows):
        row = t.rows[r_idx + 1]
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = str(val)
            for run in cell.paragraphs[0].runs:
                set_font(run, size=10)
            if r_idx % 2 == 0:
                tc = cell._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "DCE6F1")
                tcPr.append(shd)
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in t.rows:
                row.cells[i].width = Inches(w)
    return t

# ════════════════════════════════════════════════════════
# TITLE PAGE
# ════════════════════════════════════════════════════════
doc.add_paragraph()
doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("A HYBRID DEEP LEARNING APPROACH FOR\nEMPLOYEE ATTRITION PREDICTION WITH\nAI-BASED RETENTION STRATEGIES")
set_font(run, size=18, bold=True, color=(31, 56, 100))

doc.add_paragraph()
para("A Project Report", center=True, size=13, italic=True)
para("Submitted in partial fulfillment of the requirements for the award of the degree of", center=True, size=12)
doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("MASTER OF COMPUTER APPLICATIONS (MCA)")
set_font(run, size=14, bold=True, color=(192, 0, 0))
doc.add_paragraph()
para("Submitted by", center=True, size=12, italic=True)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("NAVEEN M")
set_font(run, size=14, bold=True)
para("Register No: [Your Register Number]", center=True, size=12)
doc.add_paragraph()
para("Under the Guidance of", center=True, size=12, italic=True)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("[Guide Name], [Designation]")
set_font(run, size=13, bold=True)
para("[Department Name]", center=True, size=12)
doc.add_paragraph()
doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("[COLLEGE NAME]")
set_font(run, size=14, bold=True, color=(31, 56, 100))
para("[University Name]", center=True, size=12)
para("[City, State]", center=True, size=12)
para("2025 – 2026", center=True, size=13, bold=True)
page_break()

# ════════════════════════════════════════════════════════
# CERTIFICATE
# ════════════════════════════════════════════════════════
heading("CERTIFICATE", 1, center=True)
doc.add_paragraph()
para("This is to certify that the project entitled", size=12)
doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('"A HYBRID DEEP LEARNING APPROACH FOR EMPLOYEE ATTRITION PREDICTION WITH AI-BASED RETENTION STRATEGIES"')
set_font(run, size=13, bold=True)
doc.add_paragraph()
para('is a bonafide work carried out by NAVEEN M (Register No: [Your Register Number]) in partial fulfillment of the requirements for the award of the degree of Master of Computer Applications from [University Name] during the academic year 2025–2026.', size=12)
doc.add_paragraph()
para("The project report has been approved as it satisfies the academic requirements in respect of the project work prescribed for the said degree.", size=12)
doc.add_paragraph()
doc.add_paragraph()
t = doc.add_table(rows=2, cols=2)
t.style = "Table Grid"
t.rows[0].cells[0].text = "Internal Examiner"
t.rows[0].cells[1].text = "External Examiner"
t.rows[1].cells[0].text = "Name:\nDesignation:\nDate:"
t.rows[1].cells[1].text = "Name:\nDesignation:\nDate:"
doc.add_paragraph()
para("Head of the Department", size=12, bold=True)
para("[Department Name]", size=12)
para("[College Name]", size=12)
page_break()

# ════════════════════════════════════════════════════════
# DECLARATION
# ════════════════════════════════════════════════════════
heading("DECLARATION", 1, center=True)
doc.add_paragraph()
para('I, NAVEEN M, hereby declare that the project entitled "A Hybrid Deep Learning Approach for Employee Attrition Prediction with AI-Based Retention Strategies" submitted to [University Name] in partial fulfillment of the requirements for the award of the degree of Master of Computer Applications is a record of original work done by me under the supervision and guidance of [Guide Name], [Designation], [Department Name], [College Name].', size=12)
doc.add_paragraph()
para("I further declare that this project has not been submitted previously for the award of any degree, diploma, or any other academic qualification to any university or institution.", size=12)
doc.add_paragraph()
doc.add_paragraph()
doc.add_paragraph()
para("Place: [City]", size=12)
para("Date:  [Date]", size=12)
doc.add_paragraph()
doc.add_paragraph()
para("NAVEEN M", size=12, bold=True)
para("Register No: [Your Register Number]", size=12)
page_break()

# ════════════════════════════════════════════════════════
# ACKNOWLEDGEMENT
# ════════════════════════════════════════════════════════
heading("ACKNOWLEDGEMENT", 1, center=True)
doc.add_paragraph()
para("I express my sincere gratitude to [Guide Name], [Designation], [Department Name], [College Name], for the invaluable guidance, constant encouragement, and constructive suggestions throughout the course of this project. Without their expert supervision and timely advice, this work would not have been possible.", size=12)
doc.add_paragraph()
para("I am deeply thankful to [HOD Name], Head of the Department of Computer Applications, for providing the necessary infrastructure and academic support required for the successful completion of this project.", size=12)
doc.add_paragraph()
para("I extend my heartfelt thanks to the Principal of [College Name] for providing an excellent academic environment and all the facilities needed for this project.", size=12)
doc.add_paragraph()
para("I am grateful to all the faculty members of the Department of Computer Applications for their continuous support and motivation throughout my academic journey.", size=12)
doc.add_paragraph()
para("I also thank IBM for making the HR Employee Attrition dataset publicly available, which served as the foundation for this research project.", size=12)
doc.add_paragraph()
para("Finally, I express my deepest gratitude to my family and friends for their unwavering support, patience, and encouragement throughout this endeavor.", size=12)
doc.add_paragraph()
doc.add_paragraph()
para("NAVEEN M", size=12, bold=True)
page_break()

# ════════════════════════════════════════════════════════
# ABSTRACT
# ════════════════════════════════════════════════════════
heading("ABSTRACT", 1, center=True)
doc.add_paragraph()
para("Employee attrition is one of the most critical challenges faced by modern organizations. The voluntary departure of skilled employees leads to significant financial losses, productivity decline, and organizational instability. Traditional HR approaches rely on reactive measures such as exit interviews, which fail to prevent attrition before it occurs. This project presents a comprehensive, end-to-end intelligent HR decision support system that leverages machine learning to predict employee attrition risk proactively and recommend targeted retention strategies.", size=12)
doc.add_paragraph()
para("The system is built on the IBM HR Employee Attrition dataset comprising 1,470 employee records with 35 features. The data preprocessing pipeline includes removal of redundant columns, feature engineering (IncomePerYear, YearsRatio, PromotionGap), one-hot encoding of categorical variables, and StandardScaler normalization. Class imbalance — with 84% non-attrition and 16% attrition cases — is addressed using SMOTE (Synthetic Minority Oversampling Technique) combined with XGBoost's scale_pos_weight parameter.", size=12)
doc.add_paragraph()
para("The core predictive model is an XGBoost classifier trained with 700 estimators, learning rate of 0.02, and max depth of 6. Custom threshold tuning across the range 0.2–0.5 maximizes the F1 score on the test set. The model achieves strong performance across Accuracy, Precision, Recall, F1 Score, and ROC-AUC metrics.", size=12)
doc.add_paragraph()
para("The system features a Gradio-based web application with role-based access control (Admin, HR, Manager), manual and bulk CSV prediction, AI-generated retention recommendations, HR alert notice generation, PDF/text report export, Gmail SMTP email alerts, prediction history tracking, HR action tracker, and an interactive HR chatbot. All heavy computations are pre-warmed in background threads to ensure a responsive user experience.", size=12)
doc.add_paragraph()
para("Keywords: Employee Attrition, XGBoost, SMOTE, Machine Learning, HR Analytics, Retention Strategy, Gradio, Role-Based Access Control, Predictive Modeling.", size=12, italic=True)
page_break()
