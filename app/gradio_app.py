import io
import tempfile
import smtplib
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from pathlib import Path
import gradio as gr
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.style.use('dark_background')
import numpy as np
import pandas as pd
from fpdf import FPDF

CURRENT_FILE = Path(__file__).resolve()
BASE_DIR = CURRENT_FILE.parent.parent

DATA_PATH = BASE_DIR / "data" / "HR_Employee_Attrition.csv"
MODEL_PATH = BASE_DIR / "saved_models" / "xgb_attrition_model.pkl"
COLUMNS_PATH = BASE_DIR / "saved_models" / "model_columns.pkl"
METRICS_PATH = BASE_DIR / "saved_models" / "model_metrics.pkl"
CONF_MATRIX_PATH = BASE_DIR / "saved_models" / "conf_matrix.npy"
SCALER_PATH = BASE_DIR / "saved_models" / "scaler.pkl"
ACTION_TRACKER_PATH = BASE_DIR / "saved_models" / "hr_action_tracker.csv"
PREDICTION_HISTORY_PATH = BASE_DIR / "saved_models" / "prediction_history.csv"

LOAD_ERRORS = []

def safe_load(path, loader, fallback):
    try:
        return loader(path) if Path(path).exists() else fallback
    except Exception as exc:
        LOAD_ERRORS.append(f"{Path(path).name}: {exc}")
        return fallback

df = safe_load(DATA_PATH, pd.read_csv, pd.DataFrame({"Age":[30,40],"MonthlyIncome":[5000,9000],"Department":["Sales","HR"],"Attrition":["No","Yes"],"OverTime":["No","Yes"]}))
model = safe_load(MODEL_PATH, joblib.load, None)
model_cols = safe_load(COLUMNS_PATH, joblib.load, [])
metrics = safe_load(METRICS_PATH, joblib.load, {"accuracy":0,"precision":0,"recall":0,"f1_score":0,"roc_auc":0})
conf_matrix = safe_load(CONF_MATRIX_PATH, np.load, np.zeros((2,2),int))
scaler = safe_load(SCALER_PATH, joblib.load, None)
probability_calibration = {"raw_min": 0.0, "raw_max": 1.0}
_feature_dataset_cache = None
_pie_chart_cache = None
_dept_chart_cache = None
_ovt_chart_cache = None
_corr_chart_cache = None
_conf_matrix_chart_cache = None
_risk_distribution_html_cache = None

# Generate CSV Template for Bulk Uploads
TEMPLATE_PATH = BASE_DIR / "employee_template.csv"
if not TEMPLATE_PATH.exists():
    template_cols = ["Emp_Name", "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"]
    template_df = pd.DataFrame(columns=template_cols)
    template_df.loc[0] = ["Test User", 30, 800, 5, 3, 4, 3, 2, 4, 5000, 15000, 2, 15, 3, 4, 1, 10, 2, 3, 5, 4, 1, 3, "Travel_Rarely", "Research & Development", "Life Sciences", "Male", "Laboratory Technician", "Married", "No"]
    template_df.to_csv(TEMPLATE_PATH, index=False)

RISK_THRESHOLDS = [
    {"Risk Level": "Low Risk", "Probability Range": "0% to <35%", "Priority": "Low", "Color": "Green", "Action": "Regular engagement"},
    {"Risk Level": "Medium Risk", "Probability Range": "35% to <65%", "Priority": "Medium", "Color": "Amber", "Action": "Monitor closely"},
    {"Risk Level": "High Risk", "Probability Range": "65% to 100%", "Priority": "Critical", "Color": "Red", "Action": "Priority HR intervention"},
]

def percent_text(probability):
    return f"{round(float(probability) * 100):.0f}%"

def attrition_probabilities(predicted_probabilities):
    probabilities = np.asarray(predicted_probabilities)
    if probabilities.ndim == 1:
        return probabilities
    classes = list(getattr(model, "classes_", []))
    attrition_index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
    return probabilities[:, attrition_index]

def calibrate_attrition_probability(raw_probability):
    raw = np.asarray(raw_probability, dtype=float)
    raw_min = probability_calibration.get("raw_min", 0.0)
    raw_max = probability_calibration.get("raw_max", 1.0)
    if raw_max <= raw_min:
        calibrated = raw
    else:
        calibrated = (raw - raw_min) / (raw_max - raw_min)
    calibrated = np.clip(calibrated, 0, 1)
    return float(calibrated) if np.isscalar(raw_probability) else calibrated

def risk_label(p):
    p = float(p)
    if p < 0.35: return "Low Risk"
    if p < 0.65: return "Medium Risk"
    return "High Risk"

def risk_color(label):
    return {"High Risk": "#ef4444", "Medium Risk": "#f59e0b", "Low Risk": "#10b981"}.get(label, "#64748b")

def recommended_focus(risk):
    return {"High Risk": "Priority HR intervention", "Medium Risk": "Monitor closely", "Low Risk": "Regular engagement"}.get(risk, "Regular engagement")

def add_engineered_features(data):
    data = data.copy()
    if "MonthlyIncome" in data.columns:
        data["IncomePerYear"] = data["MonthlyIncome"] * 12
    if "YearsAtCompany" in data.columns and "TotalWorkingYears" in data.columns:
        data["YearsRatio"] = data["YearsAtCompany"] / (data["TotalWorkingYears"] + 1)
    if "YearsSinceLastPromotion" in data.columns:
        data["PromotionGap"] = data["YearsSinceLastPromotion"]
    return data

def scale_model_input(model_input):
    if scaler is None:
        return model_input
    return scaler.transform(model_input)

def dataset_risk_assessment(row, probability):
    score = float(probability) * 100

    if str(row.get("OverTime", "")).strip().lower() == "yes":
        score += 12
    if row.get("JobSatisfaction", 4) <= 2:
        score += 12
    if row.get("WorkLifeBalance", 4) <= 2:
        score += 10
    if row.get("EnvironmentSatisfaction", 4) <= 2:
        score += 10
    if row.get("YearsSinceLastPromotion", 0) >= 5:
        score += 8
    if row.get("MonthlyIncome", 999999) < 4000:
        score += 8
    if row.get("DistanceFromHome", 0) >= 20:
        score += 6
    if row.get("NumCompaniesWorked", 0) >= 5:
        score += 6
    if row.get("JobInvolvement", 4) <= 2:
        score += 5

    return risk_label(probability), round(score, 2)

def employee_number_from_name(employee_name):
    digits = "".join(ch for ch in str(employee_name) if ch.isdigit())
    return digits or None

def manual_risk_row(employee_name, age, dr, dist, edu, env_sat, job_inv, job_level, job_sat, minc, mrate, num_comp, pct_hike, perf, rel_sat, stock, twy, ttly, wlb, yac, yicr, yslp, ywcm, btravel, dept, efield, gender, jrole, mstatus, overtime):
    row = pd.Series({
        "Age": age,
        "DailyRate": dr,
        "DistanceFromHome": dist,
        "Education": edu,
        "EnvironmentSatisfaction": env_sat,
        "JobInvolvement": job_inv,
        "JobLevel": job_level,
        "JobSatisfaction": job_sat,
        "MonthlyIncome": minc,
        "MonthlyRate": mrate,
        "NumCompaniesWorked": num_comp,
        "PercentSalaryHike": pct_hike,
        "PerformanceRating": perf,
        "RelationshipSatisfaction": rel_sat,
        "StockOptionLevel": stock,
        "TotalWorkingYears": twy,
        "TrainingTimesLastYear": ttly,
        "WorkLifeBalance": wlb,
        "YearsAtCompany": yac,
        "YearsInCurrentRole": yicr,
        "YearsSinceLastPromotion": yslp,
        "YearsWithCurrManager": ywcm,
        "BusinessTravel": btravel,
        "Department": dept,
        "EducationField": efield,
        "Gender": gender,
        "JobRole": jrole,
        "MaritalStatus": mstatus,
        "OverTime": overtime,
    })

    employee_number = employee_number_from_name(employee_name)
    if employee_number and "EmployeeNumber" in df.columns:
        matched = df[df["EmployeeNumber"].astype(str) == str(employee_number)]
        if not matched.empty and "Attrition" in matched.columns:
            row["Attrition"] = matched.iloc[0]["Attrition"]

    return row

def threshold_reference_html():
    rows = "".join(
        f"<tr><td style='padding: 10px; color: {risk_color(row['Risk Level'])}; font-weight: 800;'>{row['Risk Level']}</td>"
        f"<td style='padding: 10px;'>{row['Probability Range']}</td>"
        f"<td style='padding: 10px;'>{row['Priority']}</td>"
        f"<td style='padding: 10px;'>{row['Action']}</td></tr>"
        for row in RISK_THRESHOLDS
    )
    return f"""
    <div style='background: rgba(15, 23, 42, 0.4); padding: 15px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08); margin: 14px 0;'>
        <div style='font-size: 14px; color: #94a3b8; font-weight: bold; margin-bottom: 10px; text-transform: uppercase;'>Risk Threshold Range Reference</div>
        <table style='width: 100%; border-collapse: collapse; color: #e2e8f0;'>
            <thead><tr style='text-align: left; color: #cbd5e1; border-bottom: 1px solid rgba(255,255,255,0.12);'><th style='padding: 10px;'>Risk</th><th style='padding: 10px;'>Attrition Probability</th><th style='padding: 10px;'>Priority</th><th style='padding: 10px;'>Recommended Focus</th></tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </div>
    """

def priority_result_table_html(priority, hr_owner, escalation_status, risk_level, probability, risk_score):
    color = risk_color(risk_level)
    return f"""
    <div style='background: rgba(15, 23, 42, 0.4); padding: 15px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08); margin: 14px 0;'>
        <div style='font-size: 14px; color: #94a3b8; font-weight: bold; margin-bottom: 10px; text-transform: uppercase;'>Priority Result Table</div>
        <table style='width: 100%; border-collapse: collapse; color: #e2e8f0;'>
            <thead>
                <tr style='text-align: left; color: #cbd5e1; border-bottom: 1px solid rgba(255,255,255,0.12);'>
                    <th style='padding: 10px;'>Risk Level</th>
                    <th style='padding: 10px;'>Probability</th>
                    <th style='padding: 10px;'>Predicted Risk Score</th>
                    <th style='padding: 10px;'>Priority</th>
                    <th style='padding: 10px;'>HR Owner</th>
                    <th style='padding: 10px;'>Escalation Status</th>
                    <th style='padding: 10px;'>Recommended Focus</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td style='padding: 10px; color: {color}; font-weight: 800;'>{risk_level}</td>
                    <td style='padding: 10px;'>{percent_text(probability)}</td>
                    <td style='padding: 10px;'>{risk_score:.1f}</td>
                    <td style='padding: 10px; font-weight: 800;'>{priority}</td>
                    <td style='padding: 10px;'>{hr_owner}</td>
                    <td style='padding: 10px;'>{escalation_status}</td>
                    <td style='padding: 10px;'>{recommended_focus(risk_level)}</td>
                </tr>
            </tbody>
        </table>
    </div>
    """

def dataset_risk_reference_html():
    return """
    <div style='background: rgba(15, 23, 42, 0.4); padding: 15px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08); margin: 14px 0;'>
        <div style='font-size: 14px; color: #94a3b8; font-weight: bold; margin-bottom: 10px; text-transform: uppercase;'>Risk Classification Reference</div>
        <table style='width: 100%; border-collapse: collapse; color: #e2e8f0;'>
            <thead><tr style='text-align: left; color: #cbd5e1; border-bottom: 1px solid rgba(255,255,255,0.12);'><th style='padding: 10px;'>Risk</th><th style='padding: 10px;'>Attrition Probability</th><th style='padding: 10px;'>Recommended Focus</th></tr></thead>
            <tbody>
                <tr><td style='padding: 10px; color: #10b981; font-weight: 800;'>Low Risk</td><td style='padding: 10px;'>0% to &lt;35%</td><td style='padding: 10px;'>Regular engagement</td></tr>
                <tr><td style='padding: 10px; color: #f59e0b; font-weight: 800;'>Medium Risk</td><td style='padding: 10px;'>35% to &lt;65%</td><td style='padding: 10px;'>Monitor closely</td></tr>
                <tr><td style='padding: 10px; color: #ef4444; font-weight: 800;'>High Risk</td><td style='padding: 10px;'>65% to 100%</td><td style='padding: 10px;'>Priority HR intervention</td></tr>
            </tbody>
        </table>
        <div style='font-size: 13px; color: #94a3b8; margin-top: 10px;'>Risk score is shown only as a supporting metric and does not override attrition probability.</div>
    </div>
    """

def priority_label(p):
    if p >= 0.65: return "Critical"
    if p >= 0.35: return "Medium"
    return "Low"

def assign_hr_owner(risk):
    if risk == "High Risk": return "HR Manager"
    if risk == "Medium Risk": return "Team Lead + HR Executive"
    return "Reporting Manager"

def escalation_flag(p, overtime, job_sat, wlb):
    if p >= 0.80: return "Escalate Immediately"
    if p >= 0.65: return "Priority Review"
    if p >= 0.35: return "Monitor Closely"
    return "Normal Review"

def generate_ai_recommendations(probability, overtime, job_satisfaction, monthly_income, work_life_balance, training_times_last_year, years_since_last_promotion, environment_satisfaction, distance_from_home, num_companies_worked):
    issues, hr_actions, manager_actions, risk_score = [], [], [], 0
    if overtime == "Yes":
        issues.append("Employee is working overtime frequently.")
        hr_actions.append("Review workload policy and discuss burnout risk with HR.")
        manager_actions.append("Reduce overtime burden and rebalance task allocation.")
        risk_score += 2
    if job_satisfaction <= 2:
        issues.append("Job satisfaction is low.")
        hr_actions.append("Schedule a retention discussion to understand dissatisfaction.")
        manager_actions.append("Conduct a one-to-one meeting and improve role clarity.")
        risk_score += 2
    if monthly_income < 4000:
        issues.append("Monthly income is comparatively low.")
        hr_actions.append("Review compensation, benefits, and retention incentives.")
        manager_actions.append("Support compensation justification with performance context.")
        risk_score += 1
    if work_life_balance <= 2:
        issues.append("Work-life balance is poor.")
        hr_actions.append("Consider flexible work arrangements or wellbeing support.")
        manager_actions.append("Adjust deadlines and reduce unnecessary pressure.")
        risk_score += 2
    if training_times_last_year <= 1:
        issues.append("Employee has received limited training.")
        hr_actions.append("Provide learning and development opportunities.")
        manager_actions.append("Nominate employee for technical or role-based training.")
        risk_score += 1
    if years_since_last_promotion >= 5:
        issues.append("Employee has not been promoted for a long time.")
        hr_actions.append("Review promotion eligibility and career growth opportunities.")
        manager_actions.append("Discuss future growth path and internal mobility options.")
        risk_score += 2
    if environment_satisfaction <= 2:
        issues.append("Work environment satisfaction is low.")
        hr_actions.append("Assess team culture and workplace concerns.")
        manager_actions.append("Improve team engagement and manager support.")
        risk_score += 2
    if distance_from_home >= 20:
        issues.append("Employee travels a long distance to work.")
        hr_actions.append("Consider transport support or flexible work options.")
        manager_actions.append("Allow hybrid work where possible.")
        risk_score += 1
    if num_companies_worked >= 5:
        issues.append("Employee has changed jobs frequently.")
        hr_actions.append("Strengthen retention engagement and long-term career planning.")
        manager_actions.append("Build stronger connection through frequent check-ins.")
        risk_score += 1
    if not issues:
        issues.append("No major retention issues detected.")
        hr_actions.append("Continue regular employee engagement and recognition.")
        manager_actions.append("Maintain supportive management and periodic check-ins.")
    
    hr_actions = list(dict.fromkeys(hr_actions))
    manager_actions = list(dict.fromkeys(manager_actions))
    
    if probability >= 0.65:
        priority, confidence = "Critical", "High"
        retention_plan = ["Within 48 hours: HR retention meeting","Within 3 days: Manager one-to-one discussion","Within 1 week: Workload/salary/promotion review","Within 2 weeks: Track improvement and follow-up"]
    elif probability >= 0.35:
        priority, confidence = "Medium", "Medium"
        retention_plan = ["Within 2 weeks: Manager check-in","Within 2 weeks: Engagement review","Within 1 month: Training or wellbeing support","Monitor monthly for changes"]
    else:
        priority, confidence = "Low", "Medium"
        retention_plan = ["Continue regular support","Maintain employee recognition","Review satisfaction periodically"]
    return {"priority":priority,"confidence":confidence,"main_reason":issues[0] if issues else "N/A","secondary_reason":issues[1] if len(issues)>1 else "N/A","issues":issues,"hr_actions":hr_actions,"manager_actions":manager_actions,"retention_plan":retention_plan}

def generate_risk_reasons(overtime, job_satisfaction, monthly_income, work_life_balance, years_since_last_promotion, environment_satisfaction, distance_from_home, num_companies_worked):
    reasons = []
    if overtime == "Yes": reasons.append(("OverTime","Frequent overtime may increase burnout risk"))
    if job_satisfaction <= 2: reasons.append(("JobSatisfaction","Low job satisfaction may lead to resignation"))
    if monthly_income < 4000: reasons.append(("MonthlyIncome","Lower salary may reduce retention"))
    if work_life_balance <= 2: reasons.append(("WorkLifeBalance","Poor work-life balance may push attrition"))
    if years_since_last_promotion >= 5: reasons.append(("YearsSinceLastPromotion","Long promotion gap may affect motivation"))
    if environment_satisfaction <= 2: reasons.append(("EnvironmentSatisfaction","Low environment satisfaction is a risk factor"))
    if distance_from_home >= 20: reasons.append(("DistanceFromHome","Long commuting distance may affect retention"))
    if num_companies_worked >= 5: reasons.append(("NumCompaniesWorked","Frequent job changes suggest higher switch tendency"))
    if not reasons: reasons.append(("General","Current profile shows relatively stable retention indicators"))
    return reasons[:5]

def generate_hr_notice(employee_name, probability, risk_level, issues, recommendations):
    notice = f"HR ALERT NOTICE\n" + "-"*40 + f"\nEmployee Name: {employee_name}\nAttrition Probability: {percent_text(probability)}\nRisk Level: {risk_level}\n\nDetected Issues:\n"
    for issue in issues: notice += f"- {issue}\n"
    notice += "\nRecommended HR Actions:\n"
    for rec in recommendations: notice += f"- {rec}\n"
    if risk_level == "High Risk": notice += "\nAction Required: Immediate HR intervention recommended."
    elif risk_level == "Medium Risk": notice += "\nAction Required: Monitor closely and schedule manager review."
    else: notice += "\nAction Required: Continue regular engagement and support."
    return notice

def create_pdf_report(employee_name, probability, risk_level, priority, hr_owner, escalation_status, reasons, recommendations):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    def clean(t):
        t = str(t).replace("\u2013","-").replace("\u2014","-").replace("\u2019","'")
        return t.encode("latin-1","replace").decode("latin-1")
    pdf.set_font("Arial","B",16)
    pdf.cell(0,10,clean("Employee Attrition Risk Report"),ln=True,align="C")
    pdf.ln(4)
    pdf.set_font("Arial",size=11)
    for label, val in [("Employee Name",employee_name),("Attrition Probability",percent_text(probability)),("Risk Level",risk_level),("Priority",priority),("HR Owner",hr_owner),("Escalation Status",escalation_status)]:
        pdf.cell(0,8,clean(f"{label}: {val}"),ln=True)
    pdf.ln(4)
    pdf.set_font("Arial","B",12); pdf.cell(0,8,"Top Risk Reasons",ln=True); pdf.set_font("Arial",size=11)
    for _,r in reasons: pdf.multi_cell(180,8,clean(f"- {r}")); pdf.ln(1)
    pdf.ln(2)
    pdf.set_font("Arial","B",12); pdf.cell(0,8,"Recommended Actions",ln=True); pdf.set_font("Arial",size=11)
    for rec in recommendations: pdf.multi_cell(180,8,clean(f"- {rec}")); pdf.ln(1)
    
    path = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf").name
    pdf.output(path)
    return path

def create_txt_report(employee_name, probability, label, ai_result, reasons, hr_owner, escalation_status):
    output = io.StringIO()
    output.write("EMPLOYEE ATTRITION RISK REPORT\n")
    output.write("=" * 45 + "\n\n")
    output.write(f"Employee Name: {employee_name}\n")
    output.write(f"Predicted Attrition Probability: {percent_text(probability)}\n")
    output.write(f"Risk Level: {label}\n")
    output.write(f"Priority Level: {ai_result['priority']}\n")
    output.write(f"Recommendation Confidence: {ai_result['confidence']}\n")
    output.write(f"Main Reason: {ai_result['main_reason']}\n")
    output.write(f"Secondary Reason: {ai_result['secondary_reason']}\n")
    output.write(f"Assigned HR Owner: {hr_owner}\n")
    output.write(f"Escalation Status: {escalation_status}\n\n")
    
    output.write("TOP RISK REASONS\n")
    output.write("-" * 22 + "\n")
    for _, reason_text in reasons:
        output.write(f"- {reason_text}\n")
        
    output.write("\nDETECTED ISSUES\n")
    output.write("-" * 17 + "\n")
    for issue in ai_result["issues"]:
        output.write(f"- {issue}\n")
        
    output.write("\nHR ACTIONS\n")
    output.write("-" * 17 + "\n")
    for rec in ai_result["hr_actions"]:
        output.write(f"- {rec}\n")
        
    output.write("\nMANAGER ACTIONS\n")
    output.write("-" * 17 + "\n")
    for rec in ai_result["manager_actions"]:
        output.write(f"- {rec}\n")
        
    output.write("\nRETENTION PLAN\n")
    output.write("-" * 17 + "\n")
    for step in ai_result["retention_plan"]:
        output.write(f"- {step}\n")

    path = tempfile.NamedTemporaryFile(delete=False, suffix=".txt").name
    with open(path, 'w') as f:
        f.write(output.getvalue())
    return path

def create_notice_file(hr_notice):
    path = tempfile.NamedTemporaryFile(delete=False, suffix=".txt").name
    with open(path, 'w') as f:
        f.write(hr_notice)
    return path

def load_action_tracker():
    if ACTION_TRACKER_PATH.exists(): return pd.read_csv(ACTION_TRACKER_PATH)
    return pd.DataFrame(columns=["Employee Name","Probability","Risk Level","Priority","HR Owner","Status"])

def save_action_tracker(df_): 
    ACTION_TRACKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_.to_csv(ACTION_TRACKER_PATH,index=False)

def load_prediction_history():
    if PREDICTION_HISTORY_PATH.exists(): return pd.read_csv(PREDICTION_HISTORY_PATH)
    return pd.DataFrame(columns=["Employee Name","Probability","Risk Level","Priority","HR Owner","Timestamp"])

def save_prediction_history(df_): 
    PREDICTION_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_.to_csv(PREDICTION_HISTORY_PATH,index=False)

def preprocess_bulk(bulk_df):
    drop_cols = ["EmployeeCount","EmployeeNumber","Over18","StandardHours","Attrition"]
    bulk_df = bulk_df.drop(columns=drop_cols,errors="ignore")
    bulk_df = add_engineered_features(bulk_df)
    bulk_df = pd.get_dummies(bulk_df,drop_first=True)
    for col in model_cols:
        if col not in bulk_df.columns: bulk_df[col] = 0
    return scale_model_input(bulk_df[model_cols])

def initialize_probability_calibration():
    global probability_calibration
    if model is None or df.empty:
        return
    try:
        model_input = preprocess_bulk(df.copy())
        raw_probs = attrition_probabilities(model.predict_proba(model_input))
        raw_min = float(np.nanmin(raw_probs))
        raw_max = float(np.nanmax(raw_probs))
        if raw_max > raw_min:
            probability_calibration = {"raw_min": raw_min, "raw_max": raw_max}
    except Exception:
        probability_calibration = {"raw_min": 0.0, "raw_max": 1.0}


def chatbot_response(message, history):
    import time
    q = str(message).lower().strip()
    
    # Define keywords and responses
    greetings = ["hi", "hello", "hey", "greetings", "good morning", "good afternoon", "who are you", "what are you"]
    attrition_terms = ["attrition", "turnover", "churn", "leaving", "quit", "resign", "resignation"]
    high_risk_terms = ["high risk", "critical", "red zone"]
    med_risk_terms = ["medium risk", "moderate", "amber zone", "yellow zone"]
    low_risk_terms = ["low risk", "stable", "green zone"]
    overtime_terms = ["overtime", "burnout", "workload", "hours", "over worked"]
    salary_terms = ["salary", "income", "compensation", "pay", "money", "wage"]
    promotion_terms = ["promotion", "career", "stagnation", "growth", "promote"]
    wlb_terms = ["work-life balance", "wlb", "flexible", "hybrid", "balance"]
    env_terms = ["environment", "satisfaction", "culture", "workspace", "office"]
    commute_terms = ["distance", "commute", "travel", "home"]
    bulk_terms = ["bulk", "batch", "csv", "upload", "template"]
    shap_terms = ["shap", "explain", "features", "importance", "influence"]
    dash_terms = ["dashboard", "analytics", "charts", "plots", "graphs"]
    tracker_terms = ["action tracker", "tracker", "history", "records", "save"]
    model_terms = ["model", "xgboost", "accuracy", "algorithm", "ml", "performance", "precision", "recall"]
    help_terms = ["help", "what can you do", "features", "capabilities", "instructions", "guide"]

    # Match queries
    if any(term in q for term in greetings):
        response = (
            "Hello! I am your HR Attrition Assistant. 🤖\n\n"
            "I can help you analyze employee attrition risk factors, understand machine learning predictions, "
            "and suggest retention strategies. Ask me about attrition, risk levels (high/medium/low), "
            "drivers like overtime or salary, or app features like bulk upload!"
        )
    elif any(term in q for term in help_terms):
        response = (
            "I can assist you with various HR tasks in this application:\n\n"
            "1. **Attrition Concepts**: Ask me about 'attrition', 'high risk', 'medium risk', or 'low risk'.\n"
            "2. **Retention Factors**: Ask me about 'overtime', 'salary', 'promotions', 'work-life balance', or 'environment'.\n"
            "3. **Application Features**: Ask me about 'bulk prediction', 'SHAP explainability', 'dashboard analytics', or the 'action tracker'.\n"
            "4. **Model Metrics**: Ask me about the 'accuracy' or 'XGBoost model performance'.\n\n"
            "Just type your question naturally, and I will guide you!"
        )
    elif any(term in q for term in high_risk_terms):
        response = (
            "**High Risk** profiles (attrition probability >= 65%) represent critical retention concerns.\n\n"
            "These employees usually exhibit multiple warning signs such as frequent overtime, low job satisfaction, "
            "and long promotion gaps. We recommend that HR schedules a priority retention discussion within 48 hours "
            "and works with their manager to rebalance workload or review compensation."
        )
    elif any(term in q for term in med_risk_terms):
        response = (
            "**Medium Risk** profiles (attrition probability between 35% and 65%) indicate moderate attrition concern.\n\n"
            "These employees are in a transition zone and are vulnerable to leaving. HR and managers should monitor them "
            "closely, conduct standard check-ins, and address specific dissatisfaction areas (like training or career growth) "
            "before they escalate to high risk."
        )
    elif any(term in q for term in low_risk_terms):
        response = (
            "**Low Risk** profiles (attrition probability < 35%) show stable retention indicators.\n\n"
            "No immediate HR action is required for these employees. Continue maintaining standard positive engagements, "
            "regular performance feedback, and periodic career development discussions to keep their satisfaction high."
        )
    elif any(term in q for term in attrition_terms):
        response = (
            "**Employee attrition** refers to the phenomenon of employees leaving the organization voluntarily. "
            "High attrition rates increase recruitment costs and disrupt business continuity.\n\n"
            "This application uses an XGBoost machine learning model trained on HR data to predict individual "
            "attrition risks based on features like salary, work-life balance, and distance from home, helping HR "
            "take preventative actions."
        )
    elif any(term in q for term in overtime_terms):
        response = (
            "Frequent **overtime** is a major driver of employee burnout and voluntary attrition.\n\n"
            "If an employee is flagged with high attrition risk and works overtime, we recommend that managers "
            "actively review their workload, rebalance task assignments, and implement flexible hours to protect "
            "their work-life balance."
        )
    elif any(term in q for term in salary_terms):
        response = (
            "**Salary and monthly income** are highly significant factors in employee retention.\n\n"
            "When an employee's monthly income is low compared to their job level or market averages, their attrition risk increases. "
            "For key talent in the high-risk category, HR should review compensation competitiveness and consider salary adjustments "
            "or retention bonuses."
        )
    elif any(term in q for term in promotion_terms):
        response = (
            "A long time since the last **promotion** (especially 5+ years) often leads to stagnation and a higher likelihood of resignation.\n\n"
            "To retain these employees, managers should discuss clear career progression paths, assign new project responsibilities, "
            "or explore internal mobility options within other departments."
        )
    elif any(term in q for term in wlb_terms):
        response = (
            "Poor **work-life balance (WLB)** is a top cause of employee churn.\n\n"
            "Managers can address this by setting clear boundaries on after-hours communication, offering hybrid/remote "
            "work options, and encouraging employees to take their accrued paid time off."
        )
    elif any(term in q for term in env_terms):
        response = (
            "Low **environment satisfaction** is often tied to team dynamics, office culture, or relationship issues with managers.\n\n"
            "HR should assess the team climate, conduct feedback sessions, and provide management coaching to ensure a "
            "supportive, collaborative workplace."
        )
    elif any(term in q for term in commute_terms):
        response = (
            "A long **distance from home** (especially over 20 miles) significantly increases commute stress, contributing to attrition.\n\n"
            "Offering hybrid work schedules, flexible start/end times, or travel allowances are highly effective ways to mitigate this risk."
        )
    elif any(term in q for term in bulk_terms):
        response = (
            "The **Bulk Prediction (CSV)** tab allows HR to upload a CSV file containing multiple employee records to run batch risk assessments.\n\n"
            "You can download our template CSV from the tab, populate it with employee data, and upload it. The app will return a "
            "fully analyzed table sorted with high-risk employees at the top, along with a downloadable results file."
        )
    elif any(term in q for term in shap_terms):
        response = (
            "**SHAP (SHapley Additive exPlanations)** is a method used to explain the predictions of machine learning models.\n\n"
            "In our app, SHAP values help HR see which features (e.g., OverTime=Yes, JobSatisfaction=Low) had the biggest impact "
            "in pushing an employee's risk prediction up or down, making the AI's logic fully transparent."
        )
    elif any(term in q for term in dash_terms):
        response = (
            "The **Dashboard Analytics** tab provides a high-level view of company-wide attrition metrics.\n\n"
            "It visualizes risk distribution by threshold, department-level distributions, overtime impact, and includes "
            "the full employee feature table where you can select rows to load into the manual predictor."
        )
    elif any(term in q for term in tracker_terms):
        response = (
            "The **Action Tracker** and **Prediction History** features log past predictions and HR intervention statuses.\n\n"
            "This enables HR teams to track whether recommended actions (like workload reviews or compensation adjustments) "
            "were completed and monitor follow-up dates."
        )
    elif any(term in q for term in model_terms):
        response = (
            "The core of this system is an **XGBoost Classifier model**.\n\n"
            "Under the 'Model Performance' tab, you can view accuracy, precision, recall, and F1-score metrics, "
            "as well as a confusion matrix, which validates the machine learning model's predictive power on the test dataset."
        )
    else:
        response = (
            f"I see you're asking about '{message}', but I couldn't match that to a specific topic in my database.\n\n"
            "If you want to learn more, try asking me about:\n"
            "• **Risk Levels**: 'Explain High Risk' or 'What is Medium Risk?'\n"
            "• **Attrition Drivers**: 'Tell me about overtime burnout' or 'How does salary affect retention?'\n"
            "• **Application Tabs**: 'How does bulk prediction work?' or 'What is shown on the dashboard?'\n"
            "• **System backend**: 'What model is used?' or 'Explain SHAP explainability.'"
        )

    current = ""
    for char in response:
        current += char
        yield current
        time.sleep(0.005)

USERS_DB = {
    "Admin":   {"username": "admin",   "password": "1234",   "gmail": "Naveenm240203@gmail.com", "gmail_app_password": "lhixanimmxgkdazd"},
    "HR":      {"username": "hr",      "password": "hr123",  "gmail": "Naveenm240203@gmail.com", "gmail_app_password": "lhixanimmxgkdazd"},
    "Manager": {"username": "manager", "password": "mgr123", "gmail": "Naveenm240203@gmail.com", "gmail_app_password": "lhixanimmxgkdazd"},
}

def send_email_alert(role, role_password, receiver_email, subject, body):
    import traceback

    # Find matching role by password — works even if session state is stale
    matched_user = None
    entered_pwd = str(role_password).strip() if role_password else ""

    # First try matching by role name + password
    if role and role in USERS_DB and entered_pwd == USERS_DB[role]["password"]:
        matched_user = USERS_DB[role]
    else:
        # Fallback: match by password alone across all roles
        for r, u in USERS_DB.items():
            if entered_pwd == u["password"]:
                matched_user = u
                break

    if not matched_user:
        return f"❌ Incorrect password. Enter the login password for your role (Admin: 1234 / HR: hr123 / Manager: mgr123)."

    sender_email   = matched_user.get("gmail", "")
    sender_app_pwd = matched_user.get("gmail_app_password", "")

    if not sender_email or not sender_app_pwd or "YOUR_" in sender_app_pwd:
        return "❌ Gmail App Password not configured. Please update USERS_DB with your Gmail App Password."
    if not receiver_email or not str(receiver_email).strip():
        return "❌ HR Recipient email is empty."
    if not body or not str(body).strip():
        return "❌ No HR notice content found. Please run a prediction first, then send."

    receiver_email = str(receiver_email).strip()
    subject = str(subject).strip() if subject else "HR Alert: Employee Attrition Risk Report"
    body    = str(body).strip()

    try:
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = subject
        msg["From"]    = sender_email
        msg["To"]      = receiver_email

        server = smtplib.SMTP("smtp.gmail.com", 587, timeout=15)
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(sender_email, sender_app_pwd)
        server.sendmail(sender_email, [receiver_email], msg.as_string())
        server.quit()
        return f"✅ HR mail report sent successfully to {receiver_email}."
    except smtplib.SMTPAuthenticationError:
        return "❌ Gmail authentication failed. The stored App Password in USERS_DB is incorrect."
    except smtplib.SMTPConnectError:
        return "❌ Could not connect to Gmail SMTP. Check your internet connection."
    except smtplib.SMTPRecipientsRefused:
        return f"❌ Recipient address refused: {receiver_email}. Check the email address."
    except smtplib.SMTPException as e:
        return f"❌ SMTP error: {e}"
    except Exception as e:
        return f"❌ Error: {e}\n{traceback.format_exc()}"

CSS = """
/* Ultra-Premium Static Corporate Theme */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700;800&display=swap');

* {
    font-family: 'Outfit', sans-serif !important;
}

.gradio-container {
    background: linear-gradient(135deg, #0b101e 0%, #1a233a 50%, #0b132b 100%) !important;
    color: #e2e8f0;
}

/* Glassmorphism Header */
.header-box { 
    background: rgba(15, 23, 42, 0.4);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    padding: 35px; 
    border-radius: 20px; 
    margin-bottom: 30px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.header-box::after {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.1) 0%, transparent 60%);
    animation: pulse 8s linear infinite;
    pointer-events: none;
}

@keyframes pulse {
    0% { transform: scale(1); opacity: 0.5; }
    50% { transform: scale(1.2); opacity: 0.8; }
    100% { transform: scale(1); opacity: 0.5; }
}

.header-title { 
    background: linear-gradient(to right, #00f2fe 0%, #4facfe 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 48px; 
    font-weight: 800; 
    margin: 0; 
    letter-spacing: -0.5px;
    text-transform: uppercase;
}
.header-subtitle { 
    color: #94a3b8; 
    font-size: 22px; 
    font-weight: 400;
    margin-top: 12px; 
    letter-spacing: 1px;
}

/* 3D Floating Metric Cards */
.metric-card {
    background: rgba(30, 41, 59, 0.6);
    backdrop-filter: blur(10px);
    border-radius: 18px;
    padding: 25px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2), inset 0 1px 0 rgba(255,255,255,0.1);
    text-align: center;
    border: 1px solid rgba(255,255,255,0.05);
    margin: 10px;
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
}
.metric-card:hover {
    transform: translateY(-8px) scale(1.02);
    box-shadow: 0 20px 40px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.2);
    background: rgba(30, 41, 59, 0.8);
    border-color: rgba(56, 189, 248, 0.3);
}
.metric-value { 
    font-size: 48px; 
    font-weight: 800; 
    background: linear-gradient(to right, #38bdf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-title { 
    font-size: 16px; 
    color: #cbd5e1; 
    margin-bottom: 10px; 
    text-transform: uppercase; 
    letter-spacing: 2px; 
    font-weight: 500;
}

.section-title { 
    font-size: 28px; 
    font-weight: 700; 
    color: #ffffff; 
    margin-bottom: 25px; 
    padding-bottom: 12px;
    border-bottom: 2px solid transparent;
    border-image: linear-gradient(to right, #38bdf8, transparent) 1;
    display: inline-block;
    width: 100%;
}

/* Beautiful Panels */
.info-panel { 
    background: linear-gradient(90deg, rgba(59,130,246,0.15) 0%, rgba(59,130,246,0.05) 100%);
    padding: 22px; 
    font-size: 18px;
    line-height: 1.6;
    border-radius: 14px; 
    border-left: 5px solid #3b82f6; 
    margin-bottom: 20px; 
    color: #e2e8f0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
}
.warning-panel { 
    background: linear-gradient(90deg, rgba(239,68,68,0.15) 0%, rgba(239,68,68,0.05) 100%);
    padding: 30px; 
    border-radius: 14px; 
    border-left: 5px solid #ef4444; 
    margin-bottom: 20px; 
    color: #fca5a5;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
}
.warning-panel h3 { color: #f87171; font-size: 24px; margin-bottom: 10px; }

/* Enhanced Buttons */
button { transition: all 0.3s ease !important; }
button.primary {
    background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
    border: none !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 15px rgba(14, 165, 233, 0.4), inset 0 1px 0 rgba(255,255,255,0.2) !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
    font-weight: bold !important;
}
button.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(14, 165, 233, 0.6), inset 0 1px 0 rgba(255,255,255,0.3) !important;
    background: linear-gradient(135deg, #38bdf8, #818cf8) !important;
}
button.stop {
    background: linear-gradient(90deg, #dc2626, #b91c1c) !important;
    border: none !important;
    box-shadow: 0 4px 15px rgba(220, 38, 38, 0.4) !important;
}
button.stop:hover {
    transform: scale(1.02) !important;
}

.modal-content textarea, .modal-content input {
    font-size: 20px !important;
    line-height: 1.6 !important;
    font-weight: 500 !important;
}   

.modal-content label span {
    font-size: 16px !important;
    font-weight: bold !important;
}

.modal-content .large-notice textarea {
    font-size: 22px !important;
}

div.tabs > div {
    border: 1px solid rgba(255,255,255,0.05) !important;
    background: rgba(15, 23, 42, 0.5) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(12px) !important;
}

/* Modal Dialog Styles */
.modal-container {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    background: rgba(11, 16, 30, 0.85) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    z-index: 9999 !important;
    display: none !important;
    justify-content: center !important;
    align-items: center !important;
}
.modal-container.show-modal {
    display: flex !important;
}
.modal-content {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%) !important;
    border: 1px solid rgba(56, 189, 248, 0.3) !important;
    border-radius: 20px !important;
    padding: 35px !important;
    max-width: 1000px !important;
    width: 95% !important;
    max-height: 90vh !important;
    overflow-y: auto !important;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5), 0 0 40px rgba(56, 189, 248, 0.15) !important;
    position: relative !important;
}
.close-btn {
    position: absolute !important;
    top: 20px !important;
    right: 20px !important;
    min-width: 40px !important;
    width: 40px !important;
    height: 40px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    font-size: 20px !important;
    z-index: 10 !important;
}

.risk-data-table {
    width: 100% !important;
    min-height: 360px !important;
}

.risk-data-table [data-testid="dataframe"],
.risk-data-table .wrap,
.risk-data-table .table-wrap {
    min-height: 340px !important;
}

/* Sleek ChatGPT-style Chatbot UI elements */
.chatbot-container {
    background: rgba(15, 23, 42, 0.4) !important;
    backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    padding: 16px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3) !important;
}

/* ChatGPT Message styling */
.message.user, [data-testid="user"] {
    background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
    color: #ffffff !important;
    border-radius: 18px 18px 2px 18px !important;
    box-shadow: 0 4px 15px rgba(14, 165, 233, 0.25) !important;
    padding: 12px 16px !important;
    font-size: 15px !important;
}

.message.bot, [data-testid="bot"], [data-testid="assistant"] {
    background: rgba(30, 41, 59, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    color: #f1f5f9 !important;
    border-radius: 18px 18px 18px 2px !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15) !important;
    padding: 12px 16px !important;
    font-size: 15px !important;
}

/* Chat Input Styling */
.gradio-container textarea {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #f8fafc !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}

.gradio-container textarea:focus {
    border-color: #0ea5e9 !important;
    box-shadow: 0 0 10px rgba(14, 165, 233, 0.3) !important;
}
"""


def get_role_updates(role):
    if role == "Admin":
        subtitle = "System Administrator | Full Access Granted"
    elif role == "HR":
        subtitle = "HR Management | Analytics & Prediction Access"
    else:
        subtitle = "Reporting Manager | Team Prediction Access"
        
    header_html = f"<div class='header-box'><div style='display: flex; justify-content: center; align-items: center; margin-bottom: 12px;'><span style='height: 10px; width: 10px; background-color: #10b981; border-radius: 50%; display: inline-block; margin-right: 8px; box-shadow: 0 0 10px #10b981; animation: pulse 2s infinite;'></span><span style='color: #10b981; font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 2px;'>Secure Connection • System Online</span></div><h1 class='header-title'>A Hybrid Deep Learning Approach for Employee Attrition Prediction with AI-Based Retention Strategies</h1><p class='header-subtitle'>Welcome, {subtitle}</p></div>"
    header_update = gr.update(value=header_html)
    
    if role == "Admin":
        updates = [
            gr.update(visible=True), gr.update(visible=True), gr.update(visible=True),
            gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
        ]
    elif role == "HR":
        updates = [
            gr.update(visible=True), gr.update(visible=False), gr.update(visible=False),
            gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
        ]
    else:
        updates = [
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)
        ]
    return header_update, updates

def auth(role, username, password):
    if role in USERS_DB:
        if username == USERS_DB[role]["username"] and password == USERS_DB[role]["password"]:
            header_update, updates = get_role_updates(role)
            return [gr.update(visible=False), gr.update(visible=True), "", header_update, role] + updates
    return [gr.update(visible=True), gr.update(visible=False), "❌ Invalid role, username, or password!", gr.update(), ""] + [gr.update(visible=False)]*6

def check_session(role):
    if not role or role not in USERS_DB:
        return [gr.update(visible=True), gr.update(visible=False), "", gr.update(), ""] + [gr.update(visible=False)]*6
    header_update, updates = get_role_updates(role)
    return [gr.update(visible=False), gr.update(visible=True), "", header_update, role] + updates

def logout():
    return [gr.update(visible=True), gr.update(visible=False), "", "", "", ""]

def get_pie_chart():
    global _pie_chart_cache
    if _pie_chart_cache is not None:
        return _pie_chart_cache
    fig, ax = plt.subplots(figsize=(4, 3))
    if "Attrition" in df.columns:
        df["Attrition"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax, textprops={'color':"w"})
        fig.patch.set_alpha(0.0)
        ax.set_ylabel("")
    _pie_chart_cache = fig
    return fig

def dept_chart():
    global _dept_chart_cache
    if _dept_chart_cache is not None:
        return _dept_chart_cache
    fig, ax = plt.subplots(figsize=(6, 4))
    if "Department" in df.columns and "Attrition" in df.columns:
        pd.crosstab(df["Department"], df["Attrition"]).plot(kind="bar", ax=ax)
        fig.patch.set_alpha(0.0)
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.title.set_color('white')
    _dept_chart_cache = fig
    return fig

def ovt_chart():
    global _ovt_chart_cache
    if _ovt_chart_cache is not None:
        return _ovt_chart_cache
    fig, ax = plt.subplots(figsize=(6, 4))
    if "OverTime" in df.columns and "Attrition" in df.columns:
        pd.crosstab(df["OverTime"], df["Attrition"]).plot(kind="bar", ax=ax)
        fig.patch.set_alpha(0.0)
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.title.set_color('white')
    _ovt_chart_cache = fig
    return fig

def get_corr():
    global _corr_chart_cache
    if _corr_chart_cache is not None:
        return _corr_chart_cache
    numeric_df = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(8, 6))
    if numeric_df.shape[1] > 1:
        corr = numeric_df.corr().round(2)
        im = ax.imshow(corr, aspect="auto", cmap="coolwarm")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90, color='white')
        ax.set_yticklabels(corr.columns, color='white')
        fig.colorbar(im, ax=ax)
        fig.patch.set_alpha(0.0)
    _corr_chart_cache = fig
    return fig

def get_conf_matrix():
    global _conf_matrix_chart_cache
    if _conf_matrix_chart_cache is not None:
        return _conf_matrix_chart_cache
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(conf_matrix, cmap="Blues")
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax.text(j, i, conf_matrix[i, j], ha="center", va="center")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No", "Yes"], color='white')
    ax.set_yticklabels(["No", "Yes"], color='white')
    fig.patch.set_alpha(0.0)
    _conf_matrix_chart_cache = fig
    return fig

def manual_predict(emp_name, age, dr, dist, edu, env_sat, job_inv, job_level, job_sat, minc, mrate, num_comp, pct_hike, perf, rel_sat, stock, twy, ttly, wlb, yac, yicr, yslp, ywcm, btravel, dept, efield, gender, jrole, mstatus, overtime):
    if model is None:
        details = "\n".join(LOAD_ERRORS) if LOAD_ERRORS else "Saved model file was not found."
        message = (
            "<div style='background:#7f1d1d33; border-left:5px solid #ef4444; "
            "padding:16px; border-radius:8px; color:#fecaca; font-weight:800;'>"
            "Model could not be loaded. Start the app with the project environment "
            "(myenv) and confirm dependencies are installed.</div>"
        )
        return [
            message,
            message,
            "Unavailable",
            "Unavailable",
            "",
            "Unavailable",
            details,
            "Prediction cannot run until the model loads successfully.",
            details,
            None,
            None,
            None,
        ]
    
    input_dict = {
        "Age": age, "DailyRate": dr, "DistanceFromHome": dist, "Education": edu, "EnvironmentSatisfaction": env_sat,
        "JobInvolvement": job_inv, "JobLevel": job_level, "JobSatisfaction": job_sat, "MonthlyIncome": minc,
        "MonthlyRate": mrate, "NumCompaniesWorked": num_comp, "PercentSalaryHike": pct_hike, "PerformanceRating": perf,
        "RelationshipSatisfaction": rel_sat, "StockOptionLevel": stock, "TotalWorkingYears": twy, "TrainingTimesLastYear": ttly,
        "WorkLifeBalance": wlb, "YearsAtCompany": yac, "YearsInCurrentRole": yicr, "YearsSinceLastPromotion": yslp, "YearsWithCurrManager": ywcm,
        "BusinessTravel_Travel_Frequently": 1 if btravel == "Travel_Frequently" else 0,
        "BusinessTravel_Travel_Rarely": 1 if btravel == "Travel_Rarely" else 0,
        "Department_Research & Development": 1 if dept == "Research & Development" else 0,
        "Department_Sales": 1 if dept == "Sales" else 0,
        "EducationField_Life Sciences": 1 if efield == "Life Sciences" else 0,
        "EducationField_Marketing": 1 if efield == "Marketing" else 0,
        "EducationField_Medical": 1 if efield == "Medical" else 0,
        "EducationField_Other": 1 if efield == "Other" else 0,
        "EducationField_Technical Degree": 1 if efield == "Technical Degree" else 0,
        "Gender_Male": 1 if gender == "Male" else 0,
        "JobRole_Human Resources": 1 if jrole == "Human Resources" else 0,
        "JobRole_Laboratory Technician": 1 if jrole == "Laboratory Technician" else 0,
        "JobRole_Manager": 1 if jrole == "Manager" else 0,
        "JobRole_Manufacturing Director": 1 if jrole == "Manufacturing Director" else 0,
        "JobRole_Research Director": 1 if jrole == "Research Director" else 0,
        "JobRole_Research Scientist": 1 if jrole == "Research Scientist" else 0,
        "JobRole_Sales Executive": 1 if jrole == "Sales Executive" else 0,
        "JobRole_Sales Representative": 1 if jrole == "Sales Representative" else 0,
        "MaritalStatus_Married": 1 if mstatus == "Married" else 0,
        "MaritalStatus_Single": 1 if mstatus == "Single" else 0,
        "OverTime_Yes": 1 if overtime == "Yes" else 0
    }
    
    input_df = pd.DataFrame([input_dict])
    input_df = add_engineered_features(input_df)
    for col in model_cols:
        if col not in input_df.columns: input_df[col] = 0
    input_df = input_df[model_cols]
    input_df = scale_model_input(input_df)
    
    raw_prob = attrition_probabilities(model.predict_proba(input_df))[0]
    prob = calibrate_attrition_probability(raw_prob)
    risk_row = manual_risk_row(emp_name, age, dr, dist, edu, env_sat, job_inv, job_level, job_sat, minc, mrate, num_comp, pct_hike, perf, rel_sat, stock, twy, ttly, wlb, yac, yicr, yslp, ywcm, btravel, dept, efield, gender, jrole, mstatus, overtime)
    label, risk_score = dataset_risk_assessment(risk_row, prob)
    
    # HTML Risk Badge Generation
    color = risk_color(label)
    risk_html = f"<div style='background-color: {color}15; border-left: 5px solid {color}; padding: 15px; border-radius: 8px; display: flex; justify-content: space-between; align-items: center;'><div style='color: {color}; font-size: 22px; font-weight: 800; margin:0;'>{label}</div><div style='display:flex; gap:8px; align-items:center;'><div style='background: {color}; color: white; padding: 4px 12px; border-radius: 99px; font-weight: bold;'>Predicted Risk Score {risk_score:.1f}</div><div style='background: #334155; color: white; padding: 4px 12px; border-radius: 99px; font-weight: bold;'>{percent_text(prob)} Model Prob</div></div></div>"
    
    reasons = generate_risk_reasons(overtime, job_sat, minc, wlb, yslp, env_sat, dist, num_comp)
    ai_result = generate_ai_recommendations(prob, overtime, job_sat, minc, wlb, ttly, yslp, env_sat, dist, num_comp)
    hr_owner = assign_hr_owner(label)
    esc_status = escalation_flag(prob, overtime, job_sat, wlb)
    priority_table = priority_result_table_html(ai_result["priority"], hr_owner, esc_status, label, prob, risk_score)
    
    all_recs = ai_result["hr_actions"] + ai_result["manager_actions"]
    hr_notice = generate_hr_notice(emp_name, prob, label, ai_result["issues"], all_recs)
    
    pdf_path = create_pdf_report(emp_name, prob, label, ai_result["priority"], hr_owner, esc_status, reasons, all_recs)
    txt_path = create_txt_report(emp_name, prob, label, ai_result, reasons, hr_owner, esc_status)
    notice_path = create_notice_file(hr_notice)
    
    # Save to history
    hist = load_prediction_history()
    new_hist = pd.DataFrame([{"Employee Name":emp_name, "Probability":percent_text(prob), "Predicted Risk Score":risk_score, "Risk Level":label, "Priority":ai_result["priority"], "HR Owner":hr_owner, "Timestamp":pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}])
    hist = pd.concat([hist, new_hist], ignore_index=True)
    save_prediction_history(hist)
    
    prob_val = prob * 100
    prob_str = percent_text(prob)
    prob_html = f"""
    <div style='background: rgba(15, 23, 42, 0.4); padding: 15px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); height: 100%; display: flex; flex-direction: column; justify-content: center;'>
        <div style='display: flex; justify-content: space-between; margin-bottom: 12px; align-items: center;'>
            <span style='background-color: #0ea5e9; color: white; padding: 6px 12px; border-radius: 6px; font-size: 18px; font-weight: bold;'>Attrition Probability</span>
            <span style='color: {color}; font-size: 26px; font-weight: 900;'>{prob_str}</span>
        </div>
        <div style='width: 100%; background: #334155; border-radius: 99px; height: 8px; position: relative; overflow: hidden; margin-bottom: 4px;'>
            <div style='position: absolute; left: 35%; top: 0; bottom: 0; width: 2px; background: rgba(255,255,255,0.7); z-index: 2;'></div>
            <div style='position: absolute; left: 65%; top: 0; bottom: 0; width: 2px; background: rgba(255,255,255,0.7); z-index: 2;'></div>
            <div style='width: {prob_val}%; background: {color}; height: 100%; border-radius: 99px;'></div>
        </div>
        <div style='display: flex; justify-content: space-between; font-size: 10px; color: #64748b; font-weight: bold;'>
            <span>0%</span>
            <span style='position: relative; left: -12px;'>35%</span>
            <span style='position: relative; left: 12px;'>65%</span>
            <span>100%</span>
        </div>
    </div>
    """
    
    return [
        prob_html, risk_html, ai_result["priority"], hr_owner, priority_table, esc_status, 
        "\n".join(ai_result["issues"]), "\n".join(ai_result["retention_plan"]),
        hr_notice, pdf_path, txt_path, notice_path
    ]

_categorized_df = None
_categorized_df_lock = threading.Lock()

def get_categorized_dataset(filter_level):
    global _categorized_df

    with _categorized_df_lock:
        if _categorized_df is None:
            try:
                proc_df = df.copy()
                if proc_df.empty:
                    return pd.DataFrame()

                X = preprocess_bulk(proc_df)
                raw_probs = attrition_probabilities(model.predict_proba(X))
                probs = calibrate_attrition_probability(raw_probs)

                proc_df["Attrition Probability Value"] = probs
                proc_df["Attrition Probability"] = [percent_text(p) for p in probs]
                assessments = [dataset_risk_assessment(row, prob) for (_, row), prob in zip(proc_df.iterrows(), probs)]
                proc_df["Risk Level"] = [label for label, _ in assessments]
                proc_df["Predicted Risk Score"] = [score for _, score in assessments]
                proc_df["Risk Color"] = proc_df["Risk Level"].map({"Low Risk": "Green", "Medium Risk": "Amber", "High Risk": "Red"})

                proc_df = proc_df.sort_values(by=["Attrition Probability Value", "Predicted Risk Score"], ascending=False)
                display_cols = [
                    "EmployeeNumber", "Risk Level", "Risk Color", "Predicted Risk Score", "Attrition Probability",
                    "Department", "JobRole", "Age", "MonthlyIncome", "OverTime",
                    "JobSatisfaction", "WorkLifeBalance", "YearsSinceLastPromotion",
                    "DistanceFromHome", "Attrition"
                ]
                display_cols = [c for c in display_cols if c in proc_df.columns]
                proc_df = proc_df[display_cols]

                _categorized_df = proc_df
            except Exception as e:
                return pd.DataFrame({"Error": [str(e)]})

        result = _categorized_df

    if filter_level == "All Employees":
        return result

    return result[result["Risk Level"] == filter_level]

def get_employee_feature_dataset():
    global _feature_dataset_cache
    if _feature_dataset_cache is not None:
        return _feature_dataset_cache
    try:
        feature_df = df.copy()
        if feature_df.empty:
            return pd.DataFrame()
        hidden_result_cols = [
            "Risk Level",
            "Risk Color",
            "Dataset Risk Score",
            "Predicted Risk Score",
            "Attrition Probability",
            "Attrition Probability Value",
            "Attrition",
        ]
        preferred_cols = [
            "EmployeeNumber", "Age", "Department", "JobRole", "MonthlyIncome",
            "OverTime", "DistanceFromHome", "EnvironmentSatisfaction",
            "JobSatisfaction", "WorkLifeBalance", "TotalWorkingYears",
            "YearsAtCompany", "YearsSinceLastPromotion",
        ]
        display_cols = [col for col in preferred_cols if col in feature_df.columns]
        feature_df = feature_df[display_cols]
        if "EmployeeNumber" in feature_df.columns:
            risk_df = get_categorized_dataset("All Employees")
            if not risk_df.empty and {"EmployeeNumber", "Risk Level"}.issubset(risk_df.columns):
                risk_order = ["High Risk", "Medium Risk", "Low Risk"]
                grouped_ids = {
                    risk: risk_df.loc[risk_df["Risk Level"].eq(risk), "EmployeeNumber"].tolist()
                    for risk in risk_order
                }
                ordered_ids = []
                max_group_size = max((len(ids) for ids in grouped_ids.values()), default=0)
                for index in range(max_group_size):
                    for risk in risk_order:
                        if index < len(grouped_ids[risk]):
                            ordered_ids.append(grouped_ids[risk][index])
                order_df = pd.DataFrame({"EmployeeNumber": ordered_ids, "_display_order": range(len(ordered_ids))})
                feature_df = (
                    feature_df.merge(order_df, on="EmployeeNumber", how="left")
                    .sort_values("_display_order", na_position="last")
                    .drop(columns="_display_order")
                )
        _feature_dataset_cache = feature_df
        return _feature_dataset_cache
    except Exception as e:
        return pd.DataFrame({"Error": [str(e)]})

def risk_distribution_chart():
    categorized_df = get_categorized_dataset("All Employees")
    fig, ax = plt.subplots(figsize=(7, 4))
    order = ["Low Risk", "Medium Risk", "High Risk"]
    colors = ["#10b981", "#f59e0b", "#ef4444"]

    if categorized_df.empty or "Risk Level" not in categorized_df.columns:
        counts = pd.Series([0, 0, 0], index=order)
    else:
        counts = categorized_df["Risk Level"].value_counts().reindex(order, fill_value=0)

    bars = ax.bar(order, counts.values, color=colors)
    ax.set_title("Employee Risk Distribution by Threshold", color="white", pad=14)
    ax.set_xlabel("Risk Level", color="white")
    ax.set_ylabel("Employee Count", color="white")
    ax.tick_params(colors="white")
    ax.set_facecolor("#0f172a")
    fig.patch.set_alpha(0.0)

    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(counts.max() * 0.02, 0.5),
            str(int(value)),
            ha="center",
            va="bottom",
            color="white",
            fontweight="bold"
        )

    return fig

def risk_distribution_chart_html():
    global _risk_distribution_html_cache
    if _risk_distribution_html_cache is not None:
        return _risk_distribution_html_cache
    categorized_df = get_categorized_dataset("All Employees")
    order = ["Low Risk", "Medium Risk", "High Risk"]
    colors = {"Low Risk": "#10b981", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"}

    if categorized_df.empty or "Risk Level" not in categorized_df.columns:
        counts = pd.Series([0, 0, 0], index=order)
    else:
        counts = categorized_df["Risk Level"].value_counts().reindex(order, fill_value=0)

    max_count = max(int(counts.max()), 1)
    cards = []
    for risk in order:
        value = int(counts[risk])
        width = max((value / max_count) * 100, 3 if value else 0)
        cards.append(f"""
        <div style='display: grid; grid-template-columns: 145px 1fr 90px; gap: 14px; align-items: center; margin: 18px 0;'>
            <div style='font-size: 18px; font-weight: 900; color: {colors[risk]};'>{risk}</div>
            <div style='height: 42px; background: rgba(148, 163, 184, 0.16); border-radius: 8px; overflow: hidden; border: 1px solid rgba(255,255,255,0.08);'>
                <div style='width: {width:.2f}%; height: 100%; background: {colors[risk]}; border-radius: 8px; box-shadow: 0 0 18px {colors[risk]}55;'></div>
            </div>
            <div style='font-size: 24px; font-weight: 900; color: #f8fafc; text-align: right;'>{value}</div>
        </div>
        """)

    _risk_distribution_html_cache = f"""
    <div style='width: 100%; background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(56,189,248,0.22); border-radius: 10px; padding: 24px; margin: 18px 0 22px 0;'>
        <div style='display: flex; justify-content: space-between; gap: 16px; align-items: flex-end; margin-bottom: 10px;'>
            <div>
                <div style='font-size: 24px; font-weight: 900; color: #f8fafc;'>Employee Risk Distribution by Threshold</div>
                <div style='font-size: 14px; color: #94a3b8; margin-top: 4px;'>Dataset employees grouped by attrition probability thresholds</div>
            </div>
            <div style='font-size: 16px; color: #cbd5e1; font-weight: 800;'>Total: {int(counts.sum())}</div>
        </div>
        {''.join(cards)}
        <div style='display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 18px;'>
            <div style='background: #10b98122; border-left: 5px solid #10b981; padding: 12px; border-radius: 8px; color: #d1fae5;'><b>Low:</b> 0% to &lt;35%</div>
            <div style='background: #f59e0b22; border-left: 5px solid #f59e0b; padding: 12px; border-radius: 8px; color: #fef3c7;'><b>Medium:</b> 35% to &lt;65%</div>
            <div style='background: #ef444422; border-left: 5px solid #ef4444; padding: 12px; border-radius: 8px; color: #fee2e2;'><b>High:</b> 65% to 100%</div>
        </div>
    </div>
    """
    return _risk_distribution_html_cache

def auto_predict(file_obj):
    if file_obj is None:
        return pd.DataFrame(), None, "⬆️ Upload a CSV file and click Run Automatic Prediction."
    if model is None:
        return pd.DataFrame({"Error": ["Model not loaded"]}), None, "❌ Model not loaded."
    try:
        raw_df = pd.read_csv(file_obj.name)
        total  = len(raw_df)

        processed  = preprocess_bulk(raw_df.copy())
        raw_probs  = attrition_probabilities(model.predict_proba(processed))
        probs      = calibrate_attrition_probability(raw_probs)

        assessments = [
            dataset_risk_assessment(row, prob)
            for (_, row), prob in zip(raw_df.iterrows(), probs)
        ]

        # Build clean output dataframe — key prediction columns first
        out = pd.DataFrame()

        # Identity columns (use whatever is available)
        for col in ["Emp_Name", "EmployeeNumber"]:
            if col in raw_df.columns:
                out[col] = raw_df[col].values

        out["Attrition_Probability"] = [percent_text(p) for p in probs]
        out["Risk_Level"]            = [label for label, _ in assessments]
        out["Predicted_Risk_Score"]  = [round(score, 1) for _, score in assessments]
        out["Priority"]              = [priority_label(p) for p in probs]
        out["HR_Owner"]              = [assign_hr_owner(label) for label, _ in assessments]
        out["Escalation"]            = [escalation_flag(p,
                                            str(raw_df.iloc[i].get("OverTime","No")),
                                            raw_df.iloc[i].get("JobSatisfaction", 3),
                                            raw_df.iloc[i].get("WorkLifeBalance", 3))
                                        for i, p in enumerate(probs)]

        # Key HR context columns if present
        for col in ["Department", "JobRole", "Age", "MonthlyIncome",
                    "OverTime", "JobSatisfaction", "WorkLifeBalance",
                    "YearsSinceLastPromotion", "DistanceFromHome"]:
            if col in raw_df.columns:
                out[col] = raw_df[col].values

        # Sort: High Risk first, then by probability descending
        risk_order = {"High Risk": 0, "Medium Risk": 1, "Low Risk": 2}
        out["_sort"] = out["Risk_Level"].map(risk_order)
        out = out.sort_values(["_sort", "Predicted_Risk_Score"],
                              ascending=[True, False]).drop(columns="_sort")
        out = out.reset_index(drop=True)

        # Summary counts
        high   = (out["Risk_Level"] == "High Risk").sum()
        medium = (out["Risk_Level"] == "Medium Risk").sum()
        low    = (out["Risk_Level"] == "Low Risk").sum()

        # Save full results CSV
        full_out = raw_df.copy()
        full_out["Attrition_Probability"] = [percent_text(p) for p in probs]
        full_out["Risk_Level"]            = out["Risk_Level"].values if len(out) == len(full_out) else [label for label, _ in assessments]
        full_out["Predicted_Risk_Score"]  = [round(score, 1) for _, score in assessments]
        full_out["Priority"]              = [priority_label(p) for p in probs]
        path = tempfile.NamedTemporaryFile(delete=False, suffix=".csv").name
        full_out.to_csv(path, index=False)

        status = (
            f"✅ Bulk prediction completed for **{total} employees**  |  "
            f"🔴 High Risk: **{high}**  |  "
            f"🟡 Medium Risk: **{medium}**  |  "
            f"🟢 Low Risk: **{low}**"
        )
        return out, path, status

    except Exception as e:
        return pd.DataFrame({"Error": [str(e)]}), None, f"❌ Error: {e}"

def _value_from_employee(row, column, fallback):
    value = row.get(column, fallback)
    if pd.isna(value):
        return fallback
    return value

def _text_from_employee(row, columns, fallback):
    for column in columns:
        value = row.get(column)
        if value is not None and not pd.isna(value) and str(value).strip():
            return str(value)
    return fallback

def bulk_predict_row(table_data, evt: gr.SelectData):
    """Click a row in bulk prediction table → run full prediction → show same modal as manual predict."""
    empty = ["", "", "N/A", "N/A", "", "N/A", "", "", "", None, None, None]
    try:
        if table_data is None or evt is None:
            return empty
        selected_index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        selected_table = pd.DataFrame(table_data)
        if selected_table.empty:
            return empty
        row = selected_table.iloc[int(selected_index)]

        # Try to get full row from original dataset via EmployeeNumber
        emp_num = row.get("EmployeeNumber") or row.get("Emp_Name")
        source_row = row
        if emp_num is not None and "EmployeeNumber" in df.columns:
            matched = df[df["EmployeeNumber"].astype(str) == str(emp_num)]
            if not matched.empty:
                source_row = matched.iloc[0]

        def v(col, fallback):
            val = source_row.get(col, fallback)
            try:
                return fallback if pd.isna(val) else val
            except Exception:
                return val if val is not None else fallback

        emp_name = str(v("Emp_Name", v("EmployeeNumber", "Selected Employee")))

        return manual_predict(
            emp_name,
            int(v("Age", 30)),
            int(v("DailyRate", 800)),
            int(v("DistanceFromHome", 5)),
            int(v("Education", 3)),
            int(v("EnvironmentSatisfaction", 3)),
            int(v("JobInvolvement", 3)),
            int(v("JobLevel", 2)),
            int(v("JobSatisfaction", 3)),
            int(v("MonthlyIncome", 5000)),
            int(v("MonthlyRate", 10000)),
            int(v("NumCompaniesWorked", 2)),
            int(v("PercentSalaryHike", 15)),
            int(v("PerformanceRating", 3)),
            int(v("RelationshipSatisfaction", 3)),
            int(v("StockOptionLevel", 1)),
            int(v("TotalWorkingYears", 10)),
            int(v("TrainingTimesLastYear", 2)),
            int(v("WorkLifeBalance", 3)),
            int(v("YearsAtCompany", 5)),
            int(v("YearsInCurrentRole", 3)),
            int(v("YearsSinceLastPromotion", 1)),
            int(v("YearsWithCurrManager", 3)),
            str(v("BusinessTravel", "Travel_Rarely")),
            str(v("Department", "Sales")),
            str(v("EducationField", "Life Sciences")),
            str(v("Gender", "Male")),
            str(v("JobRole", "Sales Executive")),
            str(v("MaritalStatus", "Single")),
            str(v("OverTime", "No")),
        )
    except Exception as e:
        return [f"<div style='color:red'>Error: {e}</div>", "", "N/A", "N/A", "", "N/A", "", "", "", None, None, None]


def load_employee_into_prediction(table_data, evt: gr.SelectData):
    empty_outputs = [gr.update()] * 30 + [
        gr.update(selected="prediction"),
        gr.update(selected="manual_prediction"),
        "Select an employee row to load details into Manual Prediction."
    ]

    try:
        if table_data is None:
            return empty_outputs

        selected_index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        selected_table = pd.DataFrame(table_data)
        if selected_table.empty or selected_index is None:
            return empty_outputs

        selected_row = selected_table.iloc[int(selected_index)]
        employee_number = selected_row.get("EmployeeNumber")
        source_rows = df[df["EmployeeNumber"].astype(str) == str(employee_number)] if pd.notna(employee_number) and "EmployeeNumber" in df.columns else pd.DataFrame()
        source_row = source_rows.iloc[0] if not source_rows.empty else selected_row

        employee_name = _text_from_employee(
            source_row,
            ["Emp_Name", "Employee Name", "EmployeeName", "Name", "Employee"],
            f"Employee {employee_number}" if pd.notna(employee_number) else "Selected Employee"
        )
        return [
            employee_name,
            int(_value_from_employee(source_row, "Age", 30)),
            int(_value_from_employee(source_row, "DailyRate", 800)),
            int(_value_from_employee(source_row, "DistanceFromHome", 5)),
            int(_value_from_employee(source_row, "Education", 3)),
            int(_value_from_employee(source_row, "EnvironmentSatisfaction", 3)),
            int(_value_from_employee(source_row, "JobInvolvement", 3)),
            int(_value_from_employee(source_row, "JobLevel", 2)),
            int(_value_from_employee(source_row, "JobSatisfaction", 3)),
            int(_value_from_employee(source_row, "MonthlyIncome", 5000)),
            int(_value_from_employee(source_row, "MonthlyRate", 10000)),
            int(_value_from_employee(source_row, "NumCompaniesWorked", 2)),
            int(_value_from_employee(source_row, "PercentSalaryHike", 15)),
            int(_value_from_employee(source_row, "PerformanceRating", 3)),
            int(_value_from_employee(source_row, "RelationshipSatisfaction", 3)),
            int(_value_from_employee(source_row, "StockOptionLevel", 1)),
            int(_value_from_employee(source_row, "TotalWorkingYears", 10)),
            int(_value_from_employee(source_row, "TrainingTimesLastYear", 2)),
            int(_value_from_employee(source_row, "WorkLifeBalance", 3)),
            int(_value_from_employee(source_row, "YearsAtCompany", 5)),
            int(_value_from_employee(source_row, "YearsInCurrentRole", 3)),
            int(_value_from_employee(source_row, "YearsSinceLastPromotion", 1)),
            int(_value_from_employee(source_row, "YearsWithCurrManager", 3)),
            str(_value_from_employee(source_row, "BusinessTravel", "Travel_Rarely")),
            str(_value_from_employee(source_row, "Department", "Sales")),
            str(_value_from_employee(source_row, "EducationField", "Life Sciences")),
            str(_value_from_employee(source_row, "Gender", "Male")),
            str(_value_from_employee(source_row, "JobRole", "Sales Executive")),
            str(_value_from_employee(source_row, "MaritalStatus", "Single")),
            str(_value_from_employee(source_row, "OverTime", "No")),
            gr.update(selected="prediction"),
            gr.update(selected="manual_prediction"),
            f"Loaded {employee_name}. Review the fields, then click Predict Attrition."
        ]
    except Exception as e:
        return [gr.update()] * 30 + [
            gr.update(selected="prediction"),
            gr.update(selected="employee_dataset"),
            f"Could not load selected employee: {e}"
        ]


def _background_init():
    """Pre-warm ALL caches in background so every tab loads instantly."""
    initialize_probability_calibration()
    if model is not None and not df.empty:
        for fn in [
            lambda: get_categorized_dataset("All Employees"),
            get_employee_feature_dataset,
            get_pie_chart,
            dept_chart,
            ovt_chart,
            get_corr,
            get_conf_matrix,
            risk_distribution_chart_html,
        ]:
            try:
                fn()
            except Exception:
                pass


_bg_thread = threading.Thread(target=_background_init, daemon=True)
_bg_thread.start()
# Wait for background init to finish before building the UI
# This ensures all value= calls below are instant cache reads
_bg_thread.join(timeout=60)


with gr.Blocks(theme=gr.themes.Soft(primary_hue="sky", neutral_hue="slate", text_size="lg")) as demo:
    
    user_session = gr.BrowserState("")
    
    with gr.Column(visible=True) as login_section:
        gr.Markdown("<div class='header-box'><h1 class='header-title'>Login Page</h1><p class='header-subtitle'>A Hybrid Deep Learning Approach for Employee Attrition Prediction with AI-Based Retention Strategies</p></div>")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Secure Login")
                role_select = gr.Dropdown(["Admin", "HR", "Manager"], label="Select Role", value="Admin")
                user = gr.Textbox(label="Username")
                pwd = gr.Textbox(label="Password", type="password")
                login_btn = gr.Button("Login", variant="primary")
                login_status = gr.Markdown(label="")
                
            with gr.Column(scale=2):
                gr.Markdown("""
                ### 🔐 Role-Based Access Control (RBAC)
                This enterprise system enforces strict role-based permissions to ensure data security and operational efficiency.
                
                <div class='info-panel' style='border-left: 5px solid #3b82f6;'>
                <b>🛡️ Admin (System Administrator)</b><br>
                <i>Access Level: Full System Access</i><br>
                • Unrestricted access to all dashboards and analytical tools.<br>
                • Can monitor raw Data Insights and Feature Correlation matrices.<br>
                • Authorized to evaluate core XGBoost Model Performance metrics.
                </div>
                
                <div class='info-panel' style='border-left: 5px solid #10b981; background: linear-gradient(90deg, rgba(16,185,129,0.15) 0%, rgba(16,185,129,0.05) 100%);'>
                <b>👥 HR (Human Resources)</b><br>
                <i>Access Level: Analytical & Operational Access</i><br>
                • Can view company-wide Dashboard Analytics and employee distributions.<br>
                • Authorized to run heavy Bulk CSV Predictions for entire departments.<br>
                • <b>Restricted:</b> Blocked from viewing backend Data Insights and Model metrics.
                </div>
                
                <div class='info-panel' style='border-left: 5px solid #f59e0b; background: linear-gradient(90deg, rgba(245,158,11,0.15) 0%, rgba(245,158,11,0.05) 100%);'>
                <b>🎯 Manager (Team Leader)</b><br>
                <i>Access Level: Restricted Operational Access</i><br>
                • Can perform Manual Predictions to assess immediate team members.<br>
                • Has access to AI Recommendations for drafting employee retention plans.<br>
                • <b>Restricted:</b> Blocked from company-wide Dashboards, Data Insights, and Model metrics.
                </div>
                """)
        
    with gr.Column(visible=False) as main_app:
        with gr.Row():
            with gr.Column(scale=9):
                welcome_header = gr.Markdown("<div class='header-box'><h1 class='header-title'>A Hybrid Deep Learning Approach for Employee Attrition Prediction with AI-Based Retention Strategies</h1><p class='header-subtitle'>Predict risk, recommend retention action, and notify HR for early intervention</p></div>")
            with gr.Column(scale=1, min_width=100):
                logout_btn = gr.Button("Logout", variant="stop")
        
        with gr.Tabs(selected="overview") as main_tabs:
            with gr.Tab("🏠 Project Overview", id="overview", render_children=True) as tab_overview:
                gr.Markdown("<div class='section-title'>Project Overview</div>")
                
                admin_panel = gr.Markdown("<div class='info-panel'><b>⚙️ Admin Control Center:</b> You have full system access. Monitor dataset pipelines, review the core XGBoost model parameters, and evaluate machine learning performance metrics across the organization.</div>", visible=False)
                hr_panel = gr.Markdown("<div class='info-panel'><b>👥 HR Command Center:</b> Utilize the Dashboard Analytics to identify company-wide attrition trends. Use the Bulk Prediction tool (CSV) to analyze entire departments at once.</div>", visible=False)
                manager_panel = gr.Markdown("<div class='info-panel'><b>🎯 Manager Dashboard:</b> Focus on your immediate team. Use the Manual Prediction tool to assess individual risk levels, and consult the AI Recommendations to draft effective retention plans.</div>", visible=False)
                
                with gr.Row():
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Total Employees</div><div class='metric-value'>{len(df)}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Total Features</div><div class='metric-value'>{df.shape[1]}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Selected Model</div><div class='metric-value'>XGBoost</div></div>")
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### Problem Statement\nEmployee attrition leads to higher hiring cost, loss of skilled workers, and lower productivity. This project predicts attrition risk and helps HR teams take early preventive action.")
                        gr.Markdown("### Objective\nTo predict employee attrition using machine learning and support HR through risk prioritization, retention recommendations, alert notices, action tracking, prediction history, chatbot support, and dashboard-based risky employee workflows.")
                    with gr.Column(scale=1):
                        overview_pie = gr.Plot(value=get_pie_chart())
                        
            with gr.Tab("📊 Dashboard Analytics", id="dashboard", render_children=True) as tab_dashboard:
                gr.Markdown("<div class='section-title'>Dashboard Analytics</div>")
                with gr.Row():
                    dash_dept_plot = gr.Plot(value=dept_chart())
                    dash_ovt_plot  = gr.Plot(value=ovt_chart())
                gr.Markdown("<div class='section-title' style='margin-top: 40px;'>Employee Feature Database (Full Dataset)</div>")
                gr.Markdown("<div class='info-panel'>This table shows employee input features only. Select a row and click Predict Attrition to generate probability, risk level, priority, and recommendations.</div>")
                gr.HTML(dataset_risk_reference_html())
                dash_risk_html   = gr.HTML(value=risk_distribution_chart_html())
                segmented_table  = gr.Dataframe(value=get_employee_feature_dataset(), interactive=False, elem_classes="risk-data-table", max_height=360)                
            with gr.Tab("🔍 Dataset Insights", id="insights", render_children=True) as tab_insights:
                gr.Markdown("<div class='section-title'>Dataset Insights</div>")
                gr.Dataframe(df.head(20), interactive=False)
                with gr.Row():
                    insights_corr_plot = gr.Plot(value=get_corr())
                    
            with gr.Tab("📈 Model Performance", id="model", render_children=True) as tab_model:
                gr.Markdown("<div class='section-title'>Model Performance</div>")
                with gr.Row():
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Accuracy</div><div class='metric-value'>{metrics.get('accuracy',0):.2f}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Precision</div><div class='metric-value'>{metrics.get('precision',0):.2f}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Recall</div><div class='metric-value'>{metrics.get('recall',0):.2f}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>F1 Score</div><div class='metric-value'>{metrics.get('f1_score',0):.2f}</div></div>")
                with gr.Row():
                    gr.Plot(get_conf_matrix())
                    
            with gr.Tab("🤖 Prediction", id="prediction", render_children=True) as tab_prediction:
                with gr.Tabs(selected="employee_dataset") as prediction_inner_tabs:
                    with gr.Tab("Employee Dataset", id="employee_dataset", render_children=True):
                        gr.Markdown("<div class='section-title'>Employee Feature Dataset</div>")
                        gr.Markdown("<div class='info-panel'>Select employee features from the dataset, then click Predict Attrition to run the ML model and generate the prediction result.</div>")
                        pred_data_table = gr.Dataframe(value=get_employee_feature_dataset(), interactive=False, elem_classes="risk-data-table", max_height=360)
                        employee_load_status = gr.Markdown("Click any employee row to load that employee into Manual Prediction.")

                    with gr.Tab("🖊️ Manual Prediction", id="manual_prediction", render_children=True):
                        with gr.Row():
                            with gr.Column():
                                emp_name = gr.Textbox(label="Employee Name", value="Employee 001")
                                age = gr.Slider(18, 60, 30, label="Age")
                                dr = gr.Number(label="Daily Rate", value=800, visible=False)
                                dist = gr.Slider(1, 30, 5, label="Distance From Home")
                                edu = gr.Slider(1, 5, 3, label="Education", visible=False)
                                env_sat = gr.Slider(1, 4, 2, label="Environment Satisfaction")
                                job_inv = gr.Slider(1, 4, 2, label="Job Involvement", visible=False)
                                job_level = gr.Slider(1, 5, 2, label="Job Level", visible=False)
                                job_sat = gr.Slider(1, 4, 2, label="Job Satisfaction")
                                minc = gr.Number(label="Monthly Income", value=5000)
                                mrate = gr.Number(label="Monthly Rate", value=10000, visible=False)
                            with gr.Column():
                                num_comp = gr.Slider(0, 10, 2, label="Num Companies Worked", visible=False)
                                pct_hike = gr.Slider(10, 30, 15, label="Percent Salary Hike", visible=False)
                                perf = gr.Slider(1, 4, 3, label="Performance Rating", visible=False)
                                rel_sat = gr.Slider(1, 4, 2, label="Relationship Satisfaction", visible=False)
                                stock = gr.Slider(0, 3, 1, label="Stock Option Level", visible=False)
                                twy = gr.Slider(0, 40, 10, label="Total Working Years")
                                ttly = gr.Slider(0, 10, 2, label="Training Times Last Year", visible=False)
                                wlb = gr.Slider(1, 4, 2, label="Work Life Balance")
                                yac = gr.Slider(0, 40, 5, label="Years At Company")
                                yicr = gr.Slider(0, 20, 3, label="Years In Current Role", visible=False)
                                yslp = gr.Slider(0, 15, 1, label="Years Since Last Promotion")
                                ywcm = gr.Slider(0, 20, 3, label="Years With Current Manager", visible=False)
                            with gr.Column():
                                btravel = gr.Dropdown(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], value="Travel_Rarely", label="Business Travel", visible=False)
                                dept = gr.Dropdown(["Sales", "Research & Development", "Human Resources"], value="Sales", label="Department")
                                efield = gr.Dropdown(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"], value="Life Sciences", label="Education Field", visible=False)
                                gender = gr.Dropdown(["Male", "Female"], value="Male", label="Gender", visible=False)
                                jrole = gr.Dropdown(["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Human Resources"], value="Sales Executive", label="Job Role")
                                mstatus = gr.Dropdown(["Single", "Married", "Divorced"], value="Single", label="Marital Status", visible=False)
                                overtime = gr.Dropdown(["Yes", "No"], value="No", label="OverTime")
                        
                        pred_btn = gr.Button("Predict Attrition", variant="primary")
                        
                    with gr.Tab("📂 Automatic Prediction (CSV)", id="auto_prediction", render_children=True):
                        gr.Markdown("<div class='section-title'>Bulk Prediction – Automatic CSV Analysis</div>")
                        gr.Markdown("<div class='info-panel'>Upload a CSV file with employee data to predict attrition risk for all employees at once. Results are sorted by risk level — High Risk employees appear first. Download the full results CSV for reporting.</div>")
                        with gr.Row():
                            upload = gr.File(label="📁 Upload Employee CSV", file_types=[".csv"])
                            template_dl = gr.File(label="📥 Download CSV Template", value=str(TEMPLATE_PATH))
                        auto_btn = gr.Button("🚀 Run Bulk Prediction", variant="primary")
                        auto_status = gr.Markdown("⬆️ Upload a CSV file and click Run Bulk Prediction.")

                        # ── Results Section ──
                        gr.Markdown("### 📊 Prediction Results")
                        gr.Markdown("<div class='info-panel' style='font-size:13px;'>Results are sorted by Risk Level (High → Medium → Low). Click any row to load that employee into Manual Prediction for detailed analysis.</div>")
                        bulk_table = gr.Dataframe(
                            interactive=False,
                            elem_classes="risk-data-table",
                            max_height=420,
                            wrap=False,
                        )
                        with gr.Row():
                            bulk_dl = gr.File(label="📥 Download Full Results CSV")

                        upload.change(auto_predict, inputs=[upload], outputs=[bulk_table, bulk_dl, auto_status])
                        auto_btn.click(auto_predict, inputs=[upload], outputs=[bulk_table, bulk_dl, auto_status])

            with gr.Tab("💡 AI Recommendations", render_children=True) as tab_ai:
                gr.Markdown("<div class='section-title'>AI-Based Recommendation Engine</div>")
                with gr.Row():
                    gr.Markdown("### Compensation Actions\n- Review salary for low-income profiles\n- Improve benefits and incentives")
                    gr.Markdown("### Career Growth Actions\n- Create promotion planning for stagnating employees\n- Offer internal mobility and skill growth")
                with gr.Row():
                    gr.Markdown("### Workload & Wellbeing Actions\n- Reduce overtime burden\n- Improve work-life balance support\n- Monitor burnout indicators")
                    gr.Markdown("### Managerial & Workplace Support\n- Improve team culture and manager support\n- Increase engagement and recognition")
                gr.Markdown("<div class='info-panel'>This makes the system stronger because it not only predicts attrition, but also recommends preventive actions for HR teams.</div>")
                
            with gr.Tab("💬 HR Chatbot", render_children=True) as tab_chatbot:
                gr.Markdown("<div class='section-title'>HR Chatbot Assistant</div>")
                
                custom_chatbot = gr.Chatbot(
                    placeholder=(
                        "<div style='display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; margin-top: 50px; text-align: center;'>"
                        "<div style='font-size: 64px; margin-bottom: 20px;'>🤖</div>"
                        "<h2 style='font-size: 28px; font-weight: 700; color: #f8fafc; margin-bottom: 8px;'>HR Attrition Assistant</h2>"
                        "<p style='font-size: 16px; color: #94a3b8; max-width: 500px;'>Ask me about employee attrition risks, retention strategies, bulk predictions, dashboard insights, or model performance.</p>"
                        "</div>"
                    ),
                    show_label=False,
                    buttons=["copy"],
                    height=500,
                    elem_classes=["chatbot-container"]
                )
                
                custom_textbox = gr.Textbox(
                    placeholder="Ask the HR Assistant...",
                    container=False,
                    scale=7,
                    submit_btn="Send"
                )
                
                gr.ChatInterface(
                    fn=chatbot_response,
                    chatbot=custom_chatbot,
                    textbox=custom_textbox,
                    examples=[
                        "What does Attrition mean?",
                        "What actions should HR take for High Risk employees?",
                        "How does Overtime impact employee attrition?",
                        "What is the accuracy and performance of the XGBoost model?",
                    ],
                )
                
    with gr.Column(visible=True, elem_classes="modal-container") as result_dialog:
        with gr.Column(elem_classes="modal-content"):
            close_btn = gr.Button("✖", variant="stop", elem_classes="close-btn")
            gr.Markdown("<div class='section-title'>Prediction Results Analysis</div>")
            
            out_risk = gr.HTML(label="Risk Indicator")
            with gr.Row():
                out_prob = gr.HTML(label="Attrition Probability")
                out_prio = gr.Textbox(label="Priority")
                out_hrowner = gr.Textbox(label="HR Owner")
            threshold_table = gr.HTML(threshold_reference_html())
            out_priority_table = gr.HTML(label="Priority Result Table")
            with gr.Row():
                out_esc = gr.Textbox(label="Escalation Status")
            with gr.Row():
                out_issues = gr.Textbox(label="Detected Issues", lines=3)
                out_retplan = gr.Textbox(label="Retention Plan", lines=3)
            with gr.Row():
                out_notice = gr.Textbox(label="HR Notice Message", lines=5, elem_classes="large-notice")
            with gr.Row():
                pdf_dl = gr.File(label="Download PDF Report")
                txt_dl = gr.File(label="Download Text Report")
                notice_dl = gr.File(label="Download HR Notice")

    # ── HR Mail Report panel — lives OUTSIDE the CSS modal so Gradio events work ──
    with gr.Column(visible=False) as mail_panel:
        gr.Markdown("---")
        gr.Markdown("### 📧 Send HR Mail Report")
        gr.Markdown(
            "<div class='info-panel' style='font-size:14px;'>"
            "Send the HR alert notice directly to the HR team via email. "
            "Enter your <b>role login password</b> to authorize sending."
            "</div>"
        )
        with gr.Row():
            mail_receiver = gr.Textbox(label="HR Recipient Email", placeholder="hr@company.com")
            mail_subject  = gr.Textbox(label="Email Subject", value="HR Alert: Employee Attrition Risk Report")
        with gr.Row():
            mail_role_password = gr.Textbox(label="Your Role Password", type="password", placeholder="Enter your login password to authorize")
        send_mail_btn = gr.Button("📤 Send HR Mail Report", variant="primary")
        mail_status   = gr.Textbox(label="Mail Status", interactive=False, lines=2)

    close_btn.click(
        fn=None, inputs=None, outputs=None,
        js="function() { document.querySelector('.modal-container').classList.remove('show-modal'); }"
    )
    pred_btn.click(
        manual_predict,
        inputs=[emp_name, age, dr, dist, edu, env_sat, job_inv, job_level, job_sat,
                minc, mrate, num_comp, pct_hike, perf, rel_sat, stock, twy, ttly,
                wlb, yac, yicr, yslp, ywcm, btravel, dept, efield, gender, jrole,
                mstatus, overtime],
        outputs=[out_prob, out_risk, out_prio, out_hrowner, out_priority_table,
                 out_esc, out_issues, out_retplan, out_notice, pdf_dl, txt_dl, notice_dl],
        js="function(...args) { document.querySelector('.modal-container').classList.add('show-modal'); return args; }"
    ).then(
        fn=lambda: gr.update(visible=True),
        inputs=None,
        outputs=[mail_panel]
    )
    send_mail_btn.click(
        send_email_alert,
        inputs=[user_session, mail_role_password, mail_receiver, mail_subject, out_notice],
        outputs=[mail_status]
    )

    login_btn.click(auth, inputs=[role_select, user, pwd], outputs=[login_section, main_app, login_status, welcome_header, user_session, tab_dashboard, tab_insights, tab_model, admin_panel, hr_panel, manager_panel])
    logout_btn.click(logout, inputs=None, outputs=[login_section, main_app, user, pwd, login_status, user_session])
    
    employee_prediction_outputs = [
        emp_name, age, dr, dist, edu, env_sat, job_inv, job_level, job_sat,
        minc, mrate, num_comp, pct_hike, perf, rel_sat, stock, twy, ttly,
        wlb, yac, yicr, yslp, ywcm, btravel, dept, efield, gender, jrole,
        mstatus, overtime, main_tabs, prediction_inner_tabs, employee_load_status
    ]
    pred_data_table.select(
        load_employee_into_prediction,
        inputs=[pred_data_table],
        outputs=employee_prediction_outputs
    )
    segmented_table.select(
        load_employee_into_prediction,
        inputs=[segmented_table],
        outputs=employee_prediction_outputs
    )
    bulk_table.select(
        bulk_predict_row,
        inputs=[bulk_table],
        outputs=[out_prob, out_risk, out_prio, out_hrowner, out_priority_table,
                 out_esc, out_issues, out_retplan, out_notice, pdf_dl, txt_dl, notice_dl],
        js="function(...args) { document.querySelector('.modal-container').classList.add('show-modal'); return args; }"
    )
    
    user_session.change(check_session, inputs=[user_session], outputs=[login_section, main_app, login_status, welcome_header, user_session, tab_dashboard, tab_insights, tab_model, admin_panel, hr_panel, manager_panel])


if __name__ == "__main__":
    demo.queue(max_size=10, default_concurrency_limit=4).launch(share=False, css=CSS)

