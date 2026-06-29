CSS = """
.metric-card {
    background-color: #1e293b;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    text-align: center;
    border: 1px solid #334155;
    margin: 5px;
}
.metric-value { font-size: 28px; font-weight: bold; color: #38bdf8; }
.metric-title { font-size: 14px; color: #cbd5e1; margin-bottom: 5px; text-transform: uppercase; letter-spacing: 0.05em; }
.header-box { background: linear-gradient(90deg, #0f172a 0%, #1e1b4b 100%); padding: 25px; border-radius: 12px; border: 1px solid #312e81; margin-bottom: 20px;}
.header-title { color: #f8fafc; font-size: 28px; font-weight: 800; margin: 0; }
.header-subtitle { color: #94a3b8; font-size: 16px; margin-top: 8px; }
.section-title { font-size: 20px; font-weight: 600; color: #f1f5f9; margin-bottom: 15px; border-bottom: 2px solid #334155; padding-bottom: 5px;}
.badge-low { background-color: rgba(34, 197, 94, 0.2); color: #4ade80; padding: 4px 12px; border-radius: 9999px; font-weight: bold; font-size: 14px; border: 1px solid #22c55e;}
.badge-medium { background-color: rgba(245, 158, 11, 0.2); color: #fbbf24; padding: 4px 12px; border-radius: 9999px; font-weight: bold; font-size: 14px; border: 1px solid #f59e0b;}
.badge-high { background-color: rgba(239, 68, 68, 0.2); color: #f87171; padding: 4px 12px; border-radius: 9999px; font-weight: bold; font-size: 14px; border: 1px solid #ef4444;}
.info-panel { background-color: #1e293b; padding: 15px; border-radius: 8px; border-left: 4px solid #3b82f6; margin-bottom: 10px; }
.warning-panel { background-color: #451a03; padding: 15px; border-radius: 8px; border-left: 4px solid #f59e0b; margin-bottom: 10px; }
"""

def auth(username, password):
    if username in USERS and USERS[username] == password:
        return [gr.update(visible=False), gr.update(visible=True)]
    return [gr.update(visible=True), gr.update(visible=False)]

def get_pie_chart():
    fig, ax = plt.subplots(figsize=(4, 3))
    if "Attrition" in df.columns:
        df["Attrition"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax, textprops={'color':"w"})
        fig.patch.set_alpha(0.0)
        ax.set_ylabel("")
    return fig

def dept_chart():
    fig, ax = plt.subplots(figsize=(6, 4))
    if "Department" in df.columns and "Attrition" in df.columns:
        pd.crosstab(df["Department"], df["Attrition"]).plot(kind="bar", ax=ax)
        fig.patch.set_alpha(0.0)
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.title.set_color('white')
    return fig

def ovt_chart():
    fig, ax = plt.subplots(figsize=(6, 4))
    if "OverTime" in df.columns and "Attrition" in df.columns:
        pd.crosstab(df["OverTime"], df["Attrition"]).plot(kind="bar", ax=ax)
        fig.patch.set_alpha(0.0)
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.title.set_color('white')
    return fig

def get_corr():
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
    return fig

def get_conf_matrix():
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
    return fig

def manual_predict(emp_name, age, dr, dist, edu, env_sat, job_inv, job_level, job_sat, minc, mrate, num_comp, pct_hike, perf, rel_sat, stock, twy, ttly, wlb, yac, yicr, yslp, ywcm, btravel, dept, efield, gender, jrole, mstatus, overtime):
    if model is None: return ["Error: Model not loaded"]*9 + [None, None]
    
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
    for col in model_cols:
        if col not in input_df.columns: input_df[col] = 0
    input_df = input_df[model_cols]
    
    prob = model.predict_proba(input_df)[0][1]
    label = risk_label(prob)
    reasons = generate_risk_reasons(overtime, job_sat, minc, wlb, yslp, env_sat, dist, num_comp)
    ai_result = generate_ai_recommendations(prob, overtime, job_sat, minc, wlb, ttly, yslp, env_sat, dist, num_comp)
    hr_owner = assign_hr_owner(label)
    esc_status = escalation_flag(prob, overtime, job_sat, wlb)
    
    all_recs = ai_result["hr_actions"] + ai_result["manager_actions"]
    hr_notice = generate_hr_notice(emp_name, prob, label, ai_result["issues"], all_recs)
    
    pdf_path = create_pdf_report(emp_name, prob, label, ai_result["priority"], hr_owner, esc_status, reasons, all_recs)
    txt_path = create_txt_report(emp_name, prob, label, ai_result, reasons, hr_owner, esc_status)
    notice_path = create_notice_file(hr_notice)
    
    # Save to history
    hist = load_prediction_history()
    new_hist = pd.DataFrame([{"Employee Name":emp_name, "Probability":round(prob,4), "Risk Level":label, "Priority":ai_result["priority"], "HR Owner":hr_owner, "Timestamp":pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}])
    hist = pd.concat([hist, new_hist], ignore_index=True)
    save_prediction_history(hist)
    
    return [
        f"{prob:.2%}", label, ai_result["priority"], hr_owner, esc_status, 
        "\n".join(ai_result["issues"]), "\n".join(ai_result["retention_plan"]),
        hr_notice, pdf_path, txt_path, notice_path
    ]

def auto_predict(file_obj):
    if file_obj is None: return pd.DataFrame(), None
    try:
        raw_df = pd.read_csv(file_obj.name)
        processed = preprocess_bulk(raw_df.copy())
        probs = model.predict_proba(processed)[:, 1]
        raw_df["Attrition_Probability"] = probs
        raw_df["Risk_Level"] = raw_df["Attrition_Probability"].apply(risk_label)
        raw_df["Priority"] = raw_df["Attrition_Probability"].apply(priority_label)
        
        path = tempfile.NamedTemporaryFile(delete=False, suffix=".csv").name
        raw_df.to_csv(path, index=False)
        return raw_df, path
    except Exception as e:
        return pd.DataFrame({"Error":[str(e)]}), None
