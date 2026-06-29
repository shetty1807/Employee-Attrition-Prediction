"""
Generate all 4 report diagrams:
1. System Architecture
2. Level 0 DFD (Context Diagram)
3. Level 1 DFD
4. Database Design (ER Diagram)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import os

os.makedirs("report_diagrams", exist_ok=True)

BG      = "#0b101e"
BLUE1   = "#0ea5e9"
BLUE2   = "#6366f1"
GREEN   = "#10b981"
AMBER   = "#f59e0b"
RED     = "#ef4444"
PURPLE  = "#a855f7"
SLATE   = "#1e293b"
SLATE2  = "#334155"
WHITE   = "#f1f5f9"
GRAY    = "#94a3b8"

def box(ax, x, y, w, h, label, sublabel="", color=BLUE1, fontsize=10, radius=0.04):
    fancy = FancyBboxPatch((x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0.01,rounding_size={radius}",
        linewidth=2, edgecolor=color,
        facecolor=color + "33")
    ax.add_patch(fancy)
    ax.text(x, y + (0.012 if sublabel else 0), label,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold", color=WHITE, wrap=True,
        multialignment="center")
    if sublabel:
        ax.text(x, y - 0.055, sublabel,
            ha="center", va="center", fontsize=fontsize - 2,
            color=GRAY, multialignment="center")

def arrow(ax, x1, y1, x2, y2, label="", color=BLUE1, lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color,
                        lw=lw, mutation_scale=14))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.01, my + 0.015, label,
            ha="center", va="center", fontsize=7.5,
            color=AMBER, style="italic",
            bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.8))

def cylinder(ax, x, y, w, h, label, color=GREEN):
    from matplotlib.patches import Ellipse
    rect = plt.Rectangle((x - w/2, y - h/2), w, h,
        linewidth=2, edgecolor=color, facecolor=color + "33")
    ax.add_patch(rect)
    top = Ellipse((x, y + h/2), w, h*0.28,
        linewidth=2, edgecolor=color, facecolor=color + "55")
    bot = Ellipse((x, y - h/2), w, h*0.28,
        linewidth=2, edgecolor=color, facecolor=color + "33")
    ax.add_patch(bot)
    ax.add_patch(top)
    ax.text(x, y, label, ha="center", va="center",
        fontsize=9, fontweight="bold", color=WHITE,
        multialignment="center")

# ═══════════════════════════════════════════════════════════════
# DIAGRAM 1 – SYSTEM ARCHITECTURE
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(16, 11))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.axis("off")

ax.text(0.5, 0.965, "SYSTEM ARCHITECTURE DIAGRAM",
    ha="center", va="center", fontsize=16, fontweight="bold",
    color=WHITE)
ax.text(0.5, 0.938, "Employee Attrition Prediction System",
    ha="center", va="center", fontsize=11, color=GRAY)

# Layer backgrounds
layers = [
    (0.82, 0.13, BLUE1,   "LAYER 1 – PRESENTATION LAYER"),
    (0.63, 0.13, BLUE2,   "LAYER 2 – APPLICATION LAYER"),
    (0.44, 0.13, GREEN,   "LAYER 3 – PROCESSING LAYER"),
    (0.25, 0.13, AMBER,   "LAYER 4 – DATA LAYER"),
]
for cy, h, col, lbl in layers:
    bg = FancyBboxPatch((0.03, cy - h/2), 0.94, h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        linewidth=1.5, edgecolor=col + "88",
        facecolor=col + "11")
    ax.add_patch(bg)
    ax.text(0.055, cy, lbl, ha="left", va="center",
        fontsize=8.5, fontweight="bold", color=col, rotation=90)

# ── LAYER 1: Presentation ──
box(ax, 0.22, 0.82, 0.22, 0.09, "Web Browser UI\n(Chrome / Firefox)",
    "Gradio Dark Theme", BLUE1, 9)
box(ax, 0.50, 0.82, 0.22, 0.09, "Multi-Tab Interface\n(7 Tabs)",
    "Overview│Dashboard│Prediction...", BLUE1, 9)
box(ax, 0.78, 0.82, 0.22, 0.09, "Result Modal\n& HR Mail Panel",
    "Prediction Output + Email", BLUE1, 9)

# ── LAYER 2: Application ──
box(ax, 0.15, 0.63, 0.16, 0.09, "Auth Module\n(RBAC)",
    "Admin│HR│Manager", BLUE2, 9)
box(ax, 0.34, 0.63, 0.16, 0.09, "Prediction\nModule",
    "Manual + Bulk CSV", BLUE2, 9)
box(ax, 0.53, 0.63, 0.16, 0.09, "Recommendation\nEngine",
    "HR + Manager Actions", BLUE2, 9)
box(ax, 0.72, 0.63, 0.16, 0.09, "Report &\nEmail Module",
    "PDF│TXT│Gmail SMTP", BLUE2, 9)
box(ax, 0.90, 0.63, 0.10, 0.09, "Chatbot\nModule",
    "Keyword NLP", BLUE2, 8)

# ── LAYER 3: Processing ──
box(ax, 0.18, 0.44, 0.20, 0.09, "Preprocessing\nPipeline",
    "Encode│Scale│Engineer", GREEN, 9)
box(ax, 0.42, 0.44, 0.20, 0.09, "XGBoost\nInference Engine",
    "predict_proba() + Calibration", GREEN, 9)
box(ax, 0.66, 0.44, 0.20, 0.09, "Risk Classification\n& Scoring Engine",
    "Low│Medium│High + Score", GREEN, 9)
box(ax, 0.88, 0.44, 0.12, 0.09, "Cache\nManager",
    "Background Thread", GREEN, 8)

# ── LAYER 4: Data ──
cylinder(ax, 0.15, 0.25, 0.16, 0.09,
    "HR_Employee\nAttrition.csv\n(1,470 records)", AMBER)
cylinder(ax, 0.35, 0.25, 0.16, 0.09,
    "XGBoost Model\n+ Scaler\n(.pkl files)", AMBER)
cylinder(ax, 0.55, 0.25, 0.16, 0.09,
    "Model Metrics\n+ Conf Matrix\n(.pkl / .npy)", AMBER)
cylinder(ax, 0.75, 0.25, 0.16, 0.09,
    "Prediction History\n+ Action Tracker\n(.csv files)", AMBER)
cylinder(ax, 0.92, 0.25, 0.10, 0.09,
    "Employee\nTemplate\n(.csv)", AMBER)

# Arrows between layers
for x in [0.22, 0.50, 0.78]:
    arrow(ax, x, 0.775, x, 0.675, color=BLUE1 + "cc")
for x in [0.18, 0.42, 0.66]:
    arrow(ax, x, 0.585, x, 0.485, color=BLUE2 + "cc")
for x in [0.15, 0.35, 0.55, 0.75]:
    arrow(ax, x, 0.395, x, 0.295, color=GREEN + "cc")

# Legend
for i, (col, lbl) in enumerate([
    (BLUE1, "Presentation"), (BLUE2, "Application"),
    (GREEN, "Processing"),   (AMBER, "Data Storage")]):
    pass  # handled below
ax.legend(handles=[
    mpatches.Patch(facecolor=BLUE1, label="Presentation Layer"),
    mpatches.Patch(facecolor=BLUE2, label="Application Layer"),
    mpatches.Patch(facecolor=GREEN, label="Processing Layer"),
    mpatches.Patch(facecolor=AMBER, label="Data Layer"),
], loc="lower center", ncol=4, fontsize=9,
   facecolor=SLATE, edgecolor=SLATE2, labelcolor=WHITE,
   bbox_to_anchor=(0.5, 0.01))

plt.tight_layout()
plt.savefig("report_diagrams/01_system_architecture.png",
    dpi=180, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Diagram 1 saved: 01_system_architecture.png")

# ═══════════════════════════════════════════════════════════════
# DIAGRAM 2 – LEVEL 0 DFD (CONTEXT DIAGRAM)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 9))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.axis("off")

ax.text(0.5, 0.95, "LEVEL 0 DFD – CONTEXT DIAGRAM",
    ha="center", fontsize=15, fontweight="bold", color=WHITE)
ax.text(0.5, 0.915, "Employee Attrition Prediction System",
    ha="center", fontsize=10, color=GRAY)

# Central process circle
circle = plt.Circle((0.5, 0.5), 0.155, linewidth=3,
    edgecolor=BLUE1, facecolor=BLUE1 + "22")
ax.add_patch(circle)
ax.text(0.5, 0.515, "Employee Attrition", ha="center",
    fontsize=11, fontweight="bold", color=WHITE)
ax.text(0.5, 0.485, "Prediction System", ha="center",
    fontsize=11, fontweight="bold", color=WHITE)
ax.text(0.5, 0.455, "(Process 0)", ha="center",
    fontsize=9, color=GRAY)

# External entities – rectangles
entities = [
    (0.10, 0.75, "HR User\n(Admin / HR /\nManager)",   BLUE2),
    (0.10, 0.25, "File System\n(CSV / PKL\nArtifacts)", GREEN),
    (0.90, 0.75, "Gmail SMTP\nServer",                  RED),
    (0.90, 0.25, "Web Browser\n(Chrome /\nFirefox)",    PURPLE),
]
for ex, ey, lbl, col in entities:
    box(ax, ex, ey, 0.155, 0.13, lbl, color=col, fontsize=9)

# Data flows
flows = [
    # HR User → System
    (0.178, 0.75,  0.348, 0.565, "Login Credentials\nEmployee Data\nPrediction Request", BLUE2, True),
    # System → HR User
    (0.348, 0.535, 0.178, 0.72,  "Prediction Results\nRisk Level\nRecommendations",      BLUE2, False),
    # System → Gmail
    (0.652, 0.565, 0.822, 0.75,  "HR Alert Email\n(Notice + Risk Details)",              RED, True),
    # File System → System
    (0.178, 0.25,  0.348, 0.435, "Model Artifacts\nDataset\nHistory CSV",                GREEN, True),
    # System → File System
    (0.348, 0.465, 0.178, 0.28,  "Prediction History\nAction Tracker\nReports",          GREEN, False),
    # Browser → System
    (0.822, 0.25,  0.652, 0.435, "UI Interactions\nForm Inputs\nFile Uploads",           PURPLE, True),
    # System → Browser
    (0.652, 0.465, 0.822, 0.28,  "Rendered UI\nCharts & Tables\nDownload Files",         PURPLE, False),
]
for x1, y1, x2, y2, lbl, col, fwd in flows:
    arrow(ax, x1, y1, x2, y2, color=col, lw=2)
    mx, my = (x1+x2)/2, (y1+y2)/2
    offset_x = -0.09 if x1 < 0.5 else 0.09
    offset_y = 0.04 if fwd else -0.04
    ax.text(mx + offset_x, my + offset_y, lbl,
        ha="center", va="center", fontsize=7.5, color=AMBER,
        style="italic",
        bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec=AMBER+"44", alpha=0.9))

# Legend
ax.text(0.5, 0.06,
    "■ Rectangle = External Entity     ○ Circle = System Process     → Arrow = Data Flow",
    ha="center", fontsize=9, color=GRAY)

plt.tight_layout()
plt.savefig("report_diagrams/02_level0_dfd_context.png",
    dpi=180, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Diagram 2 saved: 02_level0_dfd_context.png")

# ═══════════════════════════════════════════════════════════════
# DIAGRAM 3 – LEVEL 1 DFD
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(18, 12))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.axis("off")

ax.text(0.5, 0.965, "LEVEL 1 DFD – SYSTEM PROCESSES",
    ha="center", fontsize=15, fontweight="bold", color=WHITE)
ax.text(0.5, 0.938, "Employee Attrition Prediction System",
    ha="center", fontsize=10, color=GRAY)

# ── External Entities ──
box(ax, 0.06, 0.75, 0.10, 0.09, "HR User",        color=BLUE2,  fontsize=9)
box(ax, 0.06, 0.25, 0.10, 0.09, "File System",    color=GREEN,  fontsize=9)
box(ax, 0.94, 0.75, 0.10, 0.09, "Gmail\nSMTP",    color=RED,    fontsize=9)
box(ax, 0.94, 0.25, 0.10, 0.09, "Browser\nUI",    color=PURPLE, fontsize=9)

# ── Processes (circles) ──
procs = [
    (0.22, 0.78, "P1\nAuthentication\n& RBAC",        BLUE1),
    (0.42, 0.78, "P2\nData\nPreprocessing",            BLUE2),
    (0.62, 0.78, "P3\nXGBoost\nPrediction Engine",     GREEN),
    (0.82, 0.78, "P4\nRisk Classification\n& Scoring", AMBER),
    (0.22, 0.35, "P5\nAI Recommendation\nEngine",      PURPLE),
    (0.42, 0.35, "P6\nReport\nGeneration",             BLUE1),
    (0.62, 0.35, "P7\nEmail Alert\nModule",            RED),
    (0.82, 0.35, "P8\nHistory &\nAction Tracker",      GREEN),
]
for px, py, lbl, col in procs:
    c = plt.Circle((px, py), 0.085, linewidth=2,
        edgecolor=col, facecolor=col + "22")
    ax.add_patch(c)
    ax.text(px, py, lbl, ha="center", va="center",
        fontsize=8, fontweight="bold", color=WHITE,
        multialignment="center")

# ── Data Stores (open rectangles) ──
stores = [
    (0.50, 0.58, "D1: HR_Employee_Attrition.csv",  AMBER),
    (0.50, 0.52, "D2: xgb_attrition_model.pkl",    AMBER),
    (0.50, 0.46, "D3: model_columns.pkl / scaler.pkl", AMBER),
    (0.50, 0.40, "D4: prediction_history.csv",      GREEN),
    (0.50, 0.14, "D5: hr_action_tracker.csv",       GREEN),
]
for sx, sy, lbl, col in stores:
    ax.plot([0.28, 0.72], [sy, sy], color=col, lw=1.5)
    ax.plot([0.28, 0.28], [sy-0.025, sy+0.025], color=col, lw=1.5)
    ax.text(0.50, sy + 0.012, lbl, ha="center", va="bottom",
        fontsize=8, color=col, fontweight="bold")

# ── Arrows ──
# HR User → P1
arrow(ax, 0.112, 0.75, 0.135, 0.78, "Credentials", BLUE2)
# P1 → Browser
arrow(ax, 0.305, 0.78, 0.888, 0.75, "Role Session + Tab Visibility", BLUE1)
# P1 → P2
arrow(ax, 0.305, 0.78, 0.335, 0.78, "", BLUE1)
# File System → P2
arrow(ax, 0.112, 0.25, 0.135, 0.35, "Dataset + Model Artifacts", GREEN)
# D1 → P2
arrow(ax, 0.28, 0.58, 0.22, 0.465, "", AMBER)
# D2,D3 → P3
arrow(ax, 0.28, 0.52, 0.535, 0.695, "Model + Columns", AMBER)
arrow(ax, 0.28, 0.46, 0.535, 0.695, "Scaler", AMBER)
# P2 → P3
arrow(ax, 0.505, 0.78, 0.535, 0.78, "Preprocessed\nFeatures", BLUE2)
# P3 → P4
arrow(ax, 0.705, 0.78, 0.735, 0.78, "Raw Probability", GREEN)
# P4 → P5
arrow(ax, 0.82, 0.695, 0.82, 0.435, "Risk Level\n+ Score", AMBER)
arrow(ax, 0.82, 0.695, 0.305, 0.35, "Profile Data", AMBER)
# P5 → P6
arrow(ax, 0.305, 0.35, 0.335, 0.35, "Recommendations\n+ Issues", PURPLE)
# P6 → Browser
arrow(ax, 0.505, 0.35, 0.888, 0.25, "PDF / TXT / Notice Files", BLUE1)
# P6 → P7
arrow(ax, 0.505, 0.35, 0.535, 0.35, "HR Notice\nContent", BLUE1)
# P7 → Gmail
arrow(ax, 0.705, 0.35, 0.888, 0.75, "Email Alert", RED)
# P4 → P8
arrow(ax, 0.82, 0.695, 0.82, 0.435, "", AMBER)
# P8 → D4
arrow(ax, 0.735, 0.35, 0.72, 0.40, "Save Prediction", GREEN)
# P8 → D5
arrow(ax, 0.82, 0.265, 0.72, 0.14, "Save Action", GREEN)
# HR User → P5 (employee data)
arrow(ax, 0.112, 0.72, 0.135, 0.35, "Employee\nProfile", BLUE2)

# Legend
ax.text(0.5, 0.04,
    "○ Circle = Process     ═══ Open Rectangle = Data Store     □ Box = External Entity     → Arrow = Data Flow",
    ha="center", fontsize=8.5, color=GRAY)

plt.tight_layout()
plt.savefig("report_diagrams/03_level1_dfd.png",
    dpi=180, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Diagram 3 saved: 03_level1_dfd.png")

# ═══════════════════════════════════════════════════════════════
# DIAGRAM 4 – DATABASE DESIGN (ER DIAGRAM)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(18, 12))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.axis("off")

ax.text(0.5, 0.965, "DATABASE DESIGN – ER DIAGRAM",
    ha="center", fontsize=15, fontweight="bold", color=WHITE)
ax.text(0.5, 0.938, "Employee Attrition Prediction System – Data Entities & Relationships",
    ha="center", fontsize=10, color=GRAY)

def entity_box(ax, x, y, w, title, attrs, pk_attr, col):
    row_h = 0.038
    total_h = row_h * (len(attrs) + 1)
    # Header
    hdr = FancyBboxPatch((x, y - row_h), w, row_h,
        boxstyle="round,pad=0.005,rounding_size=0.01",
        linewidth=2, edgecolor=col, facecolor=col)
    ax.add_patch(hdr)
    ax.text(x + w/2, y - row_h/2, title,
        ha="center", va="center", fontsize=9.5,
        fontweight="bold", color=BG)
    # Body
    body_rect = FancyBboxPatch((x, y - row_h - (len(attrs)*row_h)), w,
        len(attrs)*row_h,
        boxstyle="round,pad=0.005,rounding_size=0.01",
        linewidth=2, edgecolor=col, facecolor=col + "22")
    ax.add_patch(body_rect)
    for i, attr in enumerate(attrs):
        ay = y - row_h - (i + 0.5) * row_h
        is_pk = attr == pk_attr
        is_fk = attr.startswith("FK_")
        prefix = "[PK] " if is_pk else ("[FK] " if is_fk else "  ")
        color  = AMBER if is_pk else (BLUE1 if is_fk else WHITE)
        weight = "bold" if (is_pk or is_fk) else "normal"
        ax.text(x + 0.012, ay, prefix + attr,
            ha="left", va="center", fontsize=8,
            fontweight=weight, color=color)
        if i < len(attrs) - 1:
            ax.plot([x, x+w], [ay - row_h/2, ay - row_h/2],
                color=col + "44", lw=0.5)
    return y - row_h - len(attrs)*row_h  # bottom y

def rel_diamond(ax, x, y, label, col=AMBER):
    dx, dy = 0.055, 0.028
    diamond = plt.Polygon(
        [[x, y+dy], [x+dx, y], [x, y-dy], [x-dx, y]],
        linewidth=2, edgecolor=col, facecolor=col + "33")
    ax.add_patch(diamond)
    ax.text(x, y, label, ha="center", va="center",
        fontsize=8, fontweight="bold", color=WHITE)

# ── Entity 1: EMPLOYEE ──
emp_attrs = [
    "EmployeeNumber (PK)", "Age", "Department", "JobRole",
    "MonthlyIncome", "OverTime", "JobSatisfaction",
    "WorkLifeBalance", "EnvironmentSatisfaction",
    "YearsAtCompany", "YearsSinceLastPromotion",
    "DistanceFromHome", "NumCompaniesWorked",
    "TotalWorkingYears", "Attrition",
    "... (35 total features)"
]
entity_box(ax, 0.03, 0.88, 0.26, "EMPLOYEE", emp_attrs,
    "EmployeeNumber (PK)", BLUE1)

# ── Entity 2: PREDICTION_HISTORY ──
pred_attrs = [
    "PredictionID (PK)", "FK_EmployeeName",
    "AttritionProbability", "RiskLevel",
    "PredictedRiskScore", "Priority",
    "HROwner", "EscalationStatus", "Timestamp"
]
entity_box(ax, 0.37, 0.88, 0.26, "PREDICTION_HISTORY",
    pred_attrs, "PredictionID (PK)", GREEN)

# ── Entity 3: ACTION_TRACKER ──
action_attrs = [
    "ActionID (PK)", "FK_EmployeeName",
    "AttritionProbability", "RiskLevel",
    "Priority", "HROwner", "Status",
    "LastUpdated"
]
entity_box(ax, 0.71, 0.88, 0.26, "ACTION_TRACKER",
    action_attrs, "ActionID (PK)", AMBER)

# ── Entity 4: MODEL_ARTIFACTS ──
model_attrs = [
    "ArtifactID (PK)", "ArtifactName",
    "FilePath", "FileType",
    "TrainedOn", "Accuracy",
    "F1Score", "ROCAUC",
    "BestThreshold"
]
entity_box(ax, 0.03, 0.38, 0.26, "MODEL_ARTIFACTS",
    model_attrs, "ArtifactID (PK)", PURPLE)

# ── Entity 5: USER_ROLES ──
user_attrs = [
    "RoleID (PK)", "RoleName",
    "Username", "PasswordHash",
    "GmailAddress", "AccessLevel",
    "LastLogin"
]
entity_box(ax, 0.37, 0.38, 0.26, "USER_ROLES",
    user_attrs, "RoleID (PK)", RED)

# ── Entity 6: EMPLOYEE_TEMPLATE ──
tmpl_attrs = [
    "TemplateID (PK)", "Emp_Name",
    "Age", "Department", "JobRole",
    "MonthlyIncome", "OverTime",
    "... (30 input columns)"
]
entity_box(ax, 0.71, 0.38, 0.26, "EMPLOYEE_TEMPLATE",
    tmpl_attrs, "TemplateID (PK)", BLUE2)

# ── Relationship diamonds ──
rel_diamond(ax, 0.335, 0.77, "GENERATES\n1 : N", GREEN)
rel_diamond(ax, 0.665, 0.77, "TRACKED\nIN 1:1", AMBER)
rel_diamond(ax, 0.335, 0.27, "USES\nN : 1", PURPLE)
rel_diamond(ax, 0.665, 0.27, "BASED\nON 1:N", BLUE2)

# Relationship lines
# Employee → GENERATES → Prediction_History
ax.annotate("", xy=(0.37, 0.77), xytext=(0.29, 0.77),
    arrowprops=dict(arrowstyle="-", color=GREEN, lw=2))
ax.plot([0.29, 0.29], [0.77, 0.245], color=GREEN, lw=2)
ax.annotate("", xy=(0.29, 0.245), xytext=(0.29, 0.77),
    arrowprops=dict(arrowstyle="-", color=GREEN, lw=2))
ax.annotate("", xy=(0.37, 0.77), xytext=(0.38, 0.77),
    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2, mutation_scale=12))
ax.annotate("", xy=(0.63, 0.77), xytext=(0.62, 0.77),
    arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2, mutation_scale=12))
ax.plot([0.63, 0.71], [0.77, 0.77], color=AMBER, lw=2)

# Cardinality labels
for (x, y, lbl, col) in [
    (0.31, 0.79, "1", GREEN), (0.365, 0.79, "N", GREEN),
    (0.635, 0.79, "1", AMBER), (0.705, 0.79, "1", AMBER),
    (0.31, 0.29, "N", PURPLE), (0.365, 0.29, "1", PURPLE),
    (0.635, 0.29, "1", BLUE2), (0.705, 0.29, "N", BLUE2),
]:
    ax.text(x, y, lbl, ha="center", va="center",
        fontsize=10, fontweight="bold", color=col)

# Legend
legend_items = [
    mpatches.Patch(facecolor=BLUE1,  label="Employee (Primary Dataset)"),
    mpatches.Patch(facecolor=GREEN,  label="Prediction History"),
    mpatches.Patch(facecolor=AMBER,  label="Action Tracker"),
    mpatches.Patch(facecolor=PURPLE, label="Model Artifacts"),
    mpatches.Patch(facecolor=RED,    label="User Roles"),
    mpatches.Patch(facecolor=BLUE2,  label="Employee Template"),
]
ax.legend(handles=legend_items, loc="lower center", ncol=3,
    fontsize=8.5, facecolor=SLATE, edgecolor=SLATE2,
    labelcolor=WHITE, bbox_to_anchor=(0.5, 0.01))

ax.text(0.5, 0.065,
    "[PK] Primary Key     [FK] Foreign Key     Diamond = Relationship     1:N = One to Many",
    ha="center", fontsize=8.5, color=GRAY)

plt.tight_layout()
plt.savefig("report_diagrams/04_database_design_er.png",
    dpi=180, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Diagram 4 saved: 04_database_design_er.png")

print("\n✅ All 4 diagrams saved in: report_diagrams/")
print("   01_system_architecture.png")
print("   02_level0_dfd_context.png")
print("   03_level1_dfd.png")
print("   04_database_design_er.png")
