with gr.Blocks(css=CSS, theme=gr.themes.Monochrome(primary_hue="blue", neutral_hue="slate")) as demo:
    
    with gr.Column(visible=True) as login_section:
        gr.Markdown("<div class='header-box'><h1 class='header-title'>Login Page</h1><p class='header-subtitle'>AI-Powered Employee Attrition & HR Alert System</p></div>")
        user = gr.Textbox(label="Username")
        pwd = gr.Textbox(label="Password", type="password")
        login_btn = gr.Button("Login", variant="primary")
        
    with gr.Column(visible=False) as main_app:
        gr.Markdown("<div class='header-box'><h1 class='header-title'>AI-Powered Employee Attrition & HR Alert System</h1><p class='header-subtitle'>Predict risk, recommend retention action, and notify HR for early intervention</p></div>")
        
        with gr.Tabs():
            with gr.Tab("🏠 Project Overview"):
                gr.Markdown("<div class='section-title'>Project Overview</div>")
                with gr.Row():
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Total Employees</div><div class='metric-value'>{len(df)}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Total Features</div><div class='metric-value'>{df.shape[1]}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Selected Model</div><div class='metric-value'>XGBoost</div></div>")
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### Problem Statement\nEmployee attrition leads to higher hiring cost, loss of skilled workers, and lower productivity. This project predicts attrition risk and helps HR teams take early preventive action.")
                        gr.Markdown("### Objective\nTo predict employee attrition using machine learning and support HR through risk prioritization, retention recommendations, alert notices, action tracking, prediction history, chatbot support, and dashboard-based risky employee workflows.")
                    with gr.Column(scale=1):
                        gr.Plot(get_pie_chart)
                        
            with gr.Tab("📊 Dashboard Analytics"):
                gr.Markdown("<div class='section-title'>Dashboard Analytics</div>")
                with gr.Row():
                    gr.Plot(dept_chart)
                    gr.Plot(ovt_chart)
                gr.Dataframe(df.head(50), interactive=False)
                
            with gr.Tab("🔍 Dataset Insights"):
                gr.Markdown("<div class='section-title'>Dataset Insights</div>")
                gr.Dataframe(df.head(20), interactive=False)
                with gr.Row():
                    gr.Plot(get_corr)
                    
            with gr.Tab("📈 Model Performance"):
                gr.Markdown("<div class='section-title'>Model Performance</div>")
                with gr.Row():
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Accuracy</div><div class='metric-value'>{metrics.get('accuracy',0):.2f}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Precision</div><div class='metric-value'>{metrics.get('precision',0):.2f}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>Recall</div><div class='metric-value'>{metrics.get('recall',0):.2f}</div></div>")
                    gr.Markdown(f"<div class='metric-card'><div class='metric-title'>F1 Score</div><div class='metric-value'>{metrics.get('f1_score',0):.2f}</div></div>")
                with gr.Row():
                    gr.Plot(get_conf_matrix)
                    
            with gr.Tab("🤖 Prediction"):
                with gr.Tabs():
                    with gr.Tab("🖊️ Manual Prediction"):
                        with gr.Row():
                            with gr.Column():
                                emp_name = gr.Textbox(label="Employee Name", value="Employee 001")
                                age = gr.Slider(18, 60, 30, label="Age")
                                dr = gr.Number(label="Daily Rate", value=800)
                                dist = gr.Slider(1, 30, 5, label="Distance From Home")
                                edu = gr.Slider(1, 5, 3, label="Education")
                                env_sat = gr.Slider(1, 4, 2, label="Environment Satisfaction")
                                job_inv = gr.Slider(1, 4, 2, label="Job Involvement")
                                job_level = gr.Slider(1, 5, 2, label="Job Level")
                                job_sat = gr.Slider(1, 4, 2, label="Job Satisfaction")
                                minc = gr.Number(label="Monthly Income", value=5000)
                                mrate = gr.Number(label="Monthly Rate", value=10000)
                            with gr.Column():
                                num_comp = gr.Slider(0, 10, 2, label="Num Companies Worked")
                                pct_hike = gr.Slider(10, 30, 15, label="Percent Salary Hike")
                                perf = gr.Slider(1, 4, 3, label="Performance Rating")
                                rel_sat = gr.Slider(1, 4, 2, label="Relationship Satisfaction")
                                stock = gr.Slider(0, 3, 1, label="Stock Option Level")
                                twy = gr.Slider(0, 40, 10, label="Total Working Years")
                                ttly = gr.Slider(0, 10, 2, label="Training Times Last Year")
                                wlb = gr.Slider(1, 4, 2, label="Work Life Balance")
                                yac = gr.Slider(0, 40, 5, label="Years At Company")
                                yicr = gr.Slider(0, 20, 3, label="Years In Current Role")
                                yslp = gr.Slider(0, 15, 1, label="Years Since Last Promotion")
                                ywcm = gr.Slider(0, 20, 3, label="Years With Current Manager")
                            with gr.Column():
                                btravel = gr.Dropdown(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], value="Travel_Rarely", label="Business Travel")
                                dept = gr.Dropdown(["Sales", "Research & Development", "Human Resources"], value="Sales", label="Department")
                                efield = gr.Dropdown(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"], value="Life Sciences", label="Education Field")
                                gender = gr.Dropdown(["Male", "Female"], value="Male", label="Gender")
                                jrole = gr.Dropdown(["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Human Resources"], value="Sales Executive", label="Job Role")
                                mstatus = gr.Dropdown(["Single", "Married", "Divorced"], value="Single", label="Marital Status")
                                overtime = gr.Dropdown(["Yes", "No"], value="No", label="OverTime")
                        
                        pred_btn = gr.Button("Predict Attrition", variant="primary")
                        
                        gr.Markdown("<div class='section-title'>Prediction Results</div>")
                        with gr.Row():
                            out_prob = gr.Textbox(label="Attrition Probability")
                            out_risk = gr.Textbox(label="Risk Level")
                            out_prio = gr.Textbox(label="Priority")
                            out_hrowner = gr.Textbox(label="HR Owner")
                        with gr.Row():
                            out_esc = gr.Textbox(label="Escalation Status")
                        with gr.Row():
                            out_issues = gr.Textbox(label="Detected Issues", lines=5)
                            out_retplan = gr.Textbox(label="Retention Plan", lines=5)
                        with gr.Row():
                            out_notice = gr.Textbox(label="HR Notice Message", lines=10)
                        with gr.Row():
                            pdf_dl = gr.File(label="Download PDF Report")
                            txt_dl = gr.File(label="Download Text Report")
                            notice_dl = gr.File(label="Download HR Notice")
                            
                        pred_btn.click(manual_predict, inputs=[emp_name, age, dr, dist, edu, env_sat, job_inv, job_level, job_sat, minc, mrate, num_comp, pct_hike, perf, rel_sat, stock, twy, ttly, wlb, yac, yicr, yslp, ywcm, btravel, dept, efield, gender, jrole, mstatus, overtime], outputs=[out_prob, out_risk, out_prio, out_hrowner, out_esc, out_issues, out_retplan, out_notice, pdf_dl, txt_dl, notice_dl])
                        
                    with gr.Tab("📂 Automatic Prediction (CSV)"):
                        gr.Markdown("### Upload a CSV for bulk predictions")
                        upload = gr.File(label="Upload Employee CSV")
                        auto_btn = gr.Button("Run Automatic Prediction", variant="primary")
                        bulk_table = gr.Dataframe(interactive=False)
                        bulk_dl = gr.File(label="Download Results")
                        auto_btn.click(auto_predict, inputs=[upload], outputs=[bulk_table, bulk_dl])
                        
            with gr.Tab("💡 AI Recommendations"):
                gr.Markdown("<div class='section-title'>AI-Based Recommendation Engine</div>")
                with gr.Row():
                    gr.Markdown("### Compensation Actions\n- Review salary for low-income profiles\n- Improve benefits and incentives")
                    gr.Markdown("### Career Growth Actions\n- Create promotion planning for stagnating employees\n- Offer internal mobility and skill growth")
                with gr.Row():
                    gr.Markdown("### Workload & Wellbeing Actions\n- Reduce overtime burden\n- Improve work-life balance support\n- Monitor burnout indicators")
                    gr.Markdown("### Managerial & Workplace Support\n- Improve team culture and manager support\n- Increase engagement and recognition")
                gr.Markdown("<div class='info-panel'>This makes the system stronger because it not only predicts attrition, but also recommends preventive actions for HR teams.</div>")
                
            with gr.Tab("💬 HR Chatbot"):
                gr.Markdown("<div class='section-title'>HR Chatbot Assistant</div>")
                chatbot = gr.Chatbot()
                msg = gr.Textbox(label="Ask HR Assistant (e.g., 'attrition', 'high risk', 'salary')")
                msg.submit(chatbot_response, [msg, chatbot], [msg, chatbot])
                
    login_btn.click(auth, inputs=[user, pwd], outputs=[login_section, main_app])

demo.launch(share=False)
