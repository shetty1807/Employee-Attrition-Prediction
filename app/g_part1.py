import io
import tempfile
import smtplib
from email.mime.text import MIMEText
from pathlib import Path
import gradio as gr
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
ACTION_TRACKER_PATH = BASE_DIR / "saved_models" / "hr_action_tracker.csv"
PREDICTION_HISTORY_PATH = BASE_DIR / "saved_models" / "prediction_history.csv"

def safe_load(path, loader, fallback):
    try:
        return loader(path) if Path(path).exists() else fallback
    except Exception:
        return fallback

df = safe_load(DATA_PATH, pd.read_csv, pd.DataFrame({"Age":[30,40],"MonthlyIncome":[5000,9000],"Department":["Sales","HR"],"Attrition":["No","Yes"],"OverTime":["No","Yes"]}))
model = safe_load(MODEL_PATH, joblib.load, None)
model_cols = safe_load(COLUMNS_PATH, joblib.load, [])
metrics = safe_load(METRICS_PATH, joblib.load, {"accuracy":0,"precision":0,"recall":0,"f1_score":0,"roc_auc":0})
conf_matrix = safe_load(CONF_MATRIX_PATH, np.load, np.zeros((2,2),int))

def risk_label(p):
    if p < 0.35: return "Low Risk"
    if p < 0.65: return "Medium Risk"
    return "High Risk"

def priority_label(p):
    if p >= 0.80: return "Critical"
    if p >= 0.65: return "High"
    if p >= 0.35: return "Medium"
    return "Low"

def assign_hr_owner(risk):
    if risk == "High Risk": return "HR Manager"
    if risk == "Medium Risk": return "Team Lead + HR Executive"
    return "Reporting Manager"

def escalation_flag(p, overtime, job_sat, wlb):
    if p >= 0.80 or (overtime == "Yes" and job_sat <= 2 and wlb <= 2): return "Escalate Immediately"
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
    
    if probability >= 0.80 or risk_score >= 8:
        priority, confidence = "Critical", "High"
        retention_plan = ["Within 48 hours: HR retention meeting","Within 3 days: Manager one-to-one discussion","Within 1 week: Workload/salary/promotion review","Within 2 weeks: Track improvement and follow-up"]
    elif probability >= 0.65 or risk_score >= 5:
        priority, confidence = "High", "High"
        retention_plan = ["Within 1 week: HR discussion","Within 1 week: Manager workload review","Within 2 weeks: Career growth or training plan","Within 1 month: Monitor retention signals"]
    elif probability >= 0.35 or risk_score >= 3:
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
    notice = f"HR ALERT NOTICE\n" + "-"*40 + f"\nEmployee Name: {employee_name}\nAttrition Probability: {probability:.2%}\nRisk Level: {risk_level}\n\nDetected Issues:\n"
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
    for label, val in [("Employee Name",employee_name),("Attrition Probability",f"{probability:.2%}"),("Risk Level",risk_level),("Priority",priority),("HR Owner",hr_owner),("Escalation Status",escalation_status)]:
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
    output.write(f"Predicted Attrition Probability: {probability:.4f}\n")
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
    bulk_df = pd.get_dummies(bulk_df,drop_first=True)
    for col in model_cols:
        if col not in bulk_df.columns: bulk_df[col] = 0
    return bulk_df[model_cols]

def chatbot_response(message, history):
    if history is None: history = []
    q = message.lower().strip()
    if "attrition" in q: reply = "Employee attrition means employees leaving the organization. This system predicts attrition risk and helps HR take preventive action."
    elif "high risk" in q: reply = "High Risk means the employee has a high probability of leaving. HR should review workload, job satisfaction, salary, promotion gap, and work-life balance."
    elif "medium risk" in q: reply = "Medium Risk means moderate attrition risk. HR should monitor and take supportive actions early."
    elif "low risk" in q: reply = "Low Risk means the employee currently shows stable retention signs. Regular support and engagement should continue."
    elif "overtime" in q: reply = "Frequent overtime may increase stress and burnout, which raises attrition risk."
    elif "salary" in q or "income" in q: reply = "Low income compared to workload or market expectation can reduce retention and increase attrition risk."
    elif "promotion" in q: reply = "A long gap since last promotion may reduce employee motivation and increase attrition risk."
    elif "work" in q and "balance" in q: reply = "Poor work-life balance is a major reason employees leave. Flexible policies and workload control help."
    elif "bulk" in q: reply = "Bulk Prediction allows HR to upload a CSV file and predict attrition risk for many employees at once."
    elif "shap" in q: reply = "SHAP Explainability shows which features influenced the model prediction the most."
    elif "dashboard" in q: reply = "Dashboard Analytics shows attrition trends, department-wise patterns, overtime impact, and other visual insights."
    elif "hello" in q or "hi" in q: reply = "Hello! I am your HR Attrition Assistant. Ask me about attrition, risk levels, HR actions, bulk prediction, or dashboard analytics."
    else: reply = "I can help with attrition, risk levels, HR actions, overtime, salary, promotions, dashboard analytics, SHAP, bulk prediction, and action tracker."
    history = history + [[message, reply]]
    return "", history

USERS = {"admin":"1234","hr":"hr123","manager":"mgr123"}
