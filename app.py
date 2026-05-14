"""
app.py
Streamlit interface for the Clinical Trial Accelerator.
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pipeline import ClinicalTrialPipeline

# ─── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical Trial Accelerator",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/9/93/Amazon_Web_Services_Logo.svg",
             width=80)
    st.title("⚙️ Settings")
    use_rag = st.toggle("Use Knowledge Base (RAG)", value=False,
                        help="Requires Bedrock Knowledge Base configured in .env")
    st.divider()
    st.caption("Built by Halidou Abdoul Yasset, Ph.D.")
    st.caption("AWS Certified ML Engineer Associate")
    st.link_button("LinkedIn", "https://www.linkedin.com/in/halidouabdoulyasset")

# ─── Header ─────────────────────────────────────────────────────
st.title("🧬 Clinical Trial Accelerator")
st.caption("Multi-agent AI pipeline on AWS Bedrock — Protocol Analysis · Regulatory Compliance · Patient Matching")
st.divider()

# ─── Input tabs ─────────────────────────────────────────────────
tab_upload, tab_demo = st.tabs(["📤 Upload Protocol", "🎯 Run Demo"])

with tab_upload:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Clinical Protocol")
        pdf_file = st.file_uploader("Upload protocol PDF", type=["pdf"])
    with col2:
        st.subheader("Patient Profiles")
        patients_file = st.file_uploader("Upload patient CSV", type=["csv"])
        if st.button("Generate 20 synthetic patients", use_container_width=True):
            from data.generate_synthetic_patients import generate_patients
            st.session_state["patients_df"] = generate_patients(20)
            st.success("20 synthetic patients generated!")

    run_btn = st.button("🚀 Run Pipeline", type="primary",
                        use_container_width=True,
                        disabled=(pdf_file is None))

with tab_demo:
    st.info("Demo uses a built-in Type 2 Diabetes protocol with 3 sample patients.")
    demo_btn = st.button("▶ Run Demo Pipeline", type="primary", use_container_width=True)

# ─── Pipeline execution ─────────────────────────────────────────
pipeline = ClinicalTrialPipeline(use_rag=use_rag)

def run_pipeline_ui(pdf_bytes=None, patients_df=None, use_demo=False):
    with st.spinner("🔬 Agent 1: Analyzing protocol..."):
        progress = st.progress(0, text="Extracting protocol structure...")

        if use_demo:
            result = pipeline.run(
                protocol_text=DEMO_PROTOCOL,
                patients=DEMO_PATIENTS,
            )
        else:
            result = pipeline.run(
                pdf_bytes=pdf_bytes,
                patients=patients_df,
            )

        progress.progress(100, text="Pipeline complete!")

    display_results(result)


def display_results(result):
    st.success(f"✅ Pipeline completed in {result.duration_seconds:.1f}s")
    st.divider()

    # ── Agent 1 results ──────────────────────────────────────────
    st.subheader("📋 Agent 1 — Protocol Analysis")
    p = result.protocol
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Phase", p.phase or "N/A")
    col2.metric("Sample Size", p.sample_size or "N/A")
    col3.metric("Duration", f"{p.duration_weeks}w" if p.duration_weeks else "N/A")
    col4.metric("Confidence", f"{p.confidence_score:.0%}")

    with st.expander("Inclusion / Exclusion Criteria", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✅ Inclusion Criteria**")
            for crit in p.inclusion_criteria:
                st.markdown(f"- {crit}")
        with c2:
            st.markdown("**❌ Exclusion Criteria**")
            for crit in p.exclusion_criteria:
                st.markdown(f"- {crit}")

    # ── Agent 2 results ──────────────────────────────────────────
    st.divider()
    st.subheader("🔍 Agent 2 — Regulatory Compliance")

    c = result.compliance
    score_color = "green" if c.overall_compliance_score > 0.7 else \
                  "orange" if c.overall_compliance_score > 0.4 else "red"

    col1, col2, col3 = st.columns(3)
    col1.metric("Compliance Score", f"{c.overall_compliance_score:.0%}")
    col2.metric("Status", c.overall_status)
    col3.metric("Total Gaps", len(c.gaps))

    if c.gaps:
        gaps_df = pd.DataFrame(c.gaps)
        severity_counts = gaps_df["severity"].value_counts()

        fig = px.bar(
            x=severity_counts.index,
            y=severity_counts.values,
            color=severity_counts.index,
            color_discrete_map={"CRITICAL": "#EF4444", "MAJOR": "#F97316", "MINOR": "#FBBF24"},
            labels={"x": "Severity", "y": "Count"},
            title="Regulatory Gaps by Severity",
        )
        fig.update_layout(showlegend=False, height=250)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View all gaps"):
            for gap in c.gaps:
                severity_emoji = {"CRITICAL": "🔴", "MAJOR": "🟠", "MINOR": "🟡"}.get(
                    gap.get("severity", ""), "⚪"
                )
                st.markdown(
                    f"{severity_emoji} **{gap.get('area')}** — `{gap.get('guideline')}`  \n"
                    f"*{gap.get('issue')}*  \n"
                    f"→ {gap.get('recommendation')}"
                )
                st.divider()

    # ── Agent 3 results ──────────────────────────────────────────
    if result.matching.total_patients > 0:
        st.divider()
        st.subheader("👥 Agent 3 — Patient Matching")

        m = result.matching
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Evaluated", m.total_patients)
        col2.metric("Eligible", m.eligible_count,
                    delta=f"{m.eligible_count/m.total_patients*100:.0f}%")
        col3.metric("Excluded", m.excluded_count)
        col4.metric("Screen Further", m.screen_further_count)

        # Eligibility donut chart
        fig = go.Figure(go.Pie(
            labels=["Eligible", "Screen Further", "Excluded"],
            values=[m.eligible_count, m.screen_further_count, m.excluded_count],
            hole=0.5,
            marker_colors=["#10B981", "#F59E0B", "#EF4444"],
        ))
        fig.update_layout(height=280, title="Patient Eligibility Distribution")
        st.plotly_chart(fig, use_container_width=True)

        # Patient table
        df = m.to_dataframe()
        df["eligible"] = df["eligible"].map({True: "✅ Yes", False: "❌ No"})
        df["score"] = df["score"].apply(lambda x: f"{x:.0%}")
        st.dataframe(
            df[["patient_id", "eligible", "score", "recommended_action", "explanation"]],
            use_container_width=True,
        )


# ─── Demo data ──────────────────────────────────────────────────
DEMO_PROTOCOL = """
Protocol Title: A Phase II Study of Drug X in Adult Patients with Type 2 Diabetes
Phase: II | Sponsor: PharmaCorp Inc. | Target enrollment: 120 patients

Primary Endpoint: Change from baseline in HbA1c at 24 weeks
Secondary Endpoints: Change in fasting plasma glucose; Proportion achieving HbA1c < 7%

Inclusion Criteria:
- Adults aged 18-75 years
- Type 2 Diabetes Mellitus diagnosed for ≥ 6 months
- HbA1c between 7.5% and 10.5%
- BMI between 22 and 40 kg/m²
- Stable metformin dose for ≥ 3 months

Exclusion Criteria:
- Type 1 diabetes or LADA
- Severe renal impairment (eGFR < 30 mL/min)
- Pregnancy or breastfeeding
- Active liver disease
- Recent cardiovascular event (< 6 months)
- Current use of insulin
"""

DEMO_PATIENTS = pd.DataFrame([
    {"patient_id": "P001", "age": 58, "gender": "Female",
     "hba1c": 8.2, "bmi": 28.5, "egfr": 75,
     "medications": "Metformin 1000mg", "comorbidities": "Hypertension"},
    {"patient_id": "P002", "age": 45, "gender": "Male",
     "hba1c": 9.8, "bmi": 33.2, "egfr": 85,
     "medications": "Metformin 500mg, Insulin", "comorbidities": "None"},
    {"patient_id": "P003", "age": 82, "gender": "Female",
     "hba1c": 7.8, "bmi": 26.1, "egfr": 25,
     "medications": "Metformin 1000mg", "comorbidities": "Chronic Kidney Disease"},
])

# ─── Trigger runs ───────────────────────────────────────────────
if "run_btn" in dir() and run_btn:
    patients_df = None
    if patients_file:
        patients_df = pd.read_csv(patients_file)
    elif "patients_df" in st.session_state:
        patients_df = st.session_state["patients_df"]

    run_pipeline_ui(
        pdf_bytes=pdf_file.read() if pdf_file else None,
        patients_df=patients_df,
    )

if "demo_btn" in dir() and demo_btn:
    run_pipeline_ui(use_demo=True)
