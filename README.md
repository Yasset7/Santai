# 🧬 Clinical Trial Accelerator

**An AWS Bedrock multi-agent system that accelerates the transition from preclinical to human trials.**

Built by [Halidou Abdoul Yasset](https://www.linkedin.com/in/halidouabdoulyasset) — PhD Physicist | AWS Certified ML Engineer Associate

---

## 🎯 Problem

Clinical trials take **12 years on average** and cost **$2 billion** per drug. A significant share of this time is lost to:

1. **Manual protocol reading** — hundreds of pages of complex documents
2. **Regulatory compliance verification** — EMA, FDA, ICH guidelines checked by hand
3. **Patient recruitment** — matching criteria takes 2–3 years on average

This project automates all three bottlenecks using a **multi-agent AI pipeline on AWS Bedrock**.

---

## 🏗 Architecture

```
PDF Clinical Protocol
        ↓
┌─────────────────────┐
│  Agent 1            │  → Extracts structured data (criteria, endpoints, phase)
│  Protocol Analyzer  │
└─────────────────────┘
        ↓
┌─────────────────────┐
│  Agent 2            │  → Checks EMA / FDA / ICH compliance
│  Regulatory Checker │  → Generates gap report
└─────────────────────┘
        ↓
┌─────────────────────┐
│  Agent 3            │  → Matches patients to eligibility criteria
│  Patient Matcher    │  → Scores & explains each decision
└─────────────────────┘
        ↓
  Streamlit Dashboard
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | AWS Bedrock — Claude 3 Sonnet |
| RAG | AWS Bedrock Knowledge Bases |
| Agents | AWS Bedrock Agents + boto3 |
| Data | ClinicalTrials.gov public API |
| Interface | Streamlit |
| Language | Python 3.11+ |

---

## 🚀 Quick Start

### Prerequisites
- AWS account with Bedrock access enabled
- Python 3.11+
- AWS CLI configured (`aws configure`)

### Installation

```bash
git clone https://github.com/yourusername/clinical-trial-accelerator
cd clinical-trial-accelerator
pip install -r requirements.txt
cp .env.example .env   # Add your AWS credentials
```

### Run the app

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
clinical-trial-accelerator/
├── agents/
│   ├── protocol_analyzer.py     # Agent 1 — PDF extraction
│   ├── regulatory_checker.py    # Agent 2 — EMA/FDA compliance
│   └── patient_matcher.py       # Agent 3 — Patient eligibility scoring
├── data/
│   ├── sample_protocol.json     # Example extracted protocol
│   └── synthetic_patients.csv   # 100 synthetic patient profiles
├── notebooks/
│   └── demo_pipeline.ipynb      # End-to-end demo notebook
├── utils/
│   ├── bedrock_client.py        # AWS Bedrock connection
│   ├── pdf_parser.py            # PDF text extraction
│   └── clinicaltrials_api.py    # ClinicalTrials.gov API wrapper
├── tests/
│   ├── test_protocol_analyzer.py
│   ├── test_regulatory_checker.py
│   └── test_patient_matcher.py
├── app.py                       # Streamlit interface
├── pipeline.py                  # End-to-end orchestrator
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📊 Results (on sample protocols)

| Metric | Manual | ClinTrialAgent |
|--------|--------|----------------|
| Protocol extraction | ~4 hours | ~45 seconds |
| Regulatory gap report | ~2 days | ~3 minutes |
| Patient matching (100 patients) | ~1 week | ~2 minutes |

---

## 🔬 Author

**Halidou Abdoul Yasset, Ph.D.**
- PhD in Applied Physics — Aix-Marseille University
- AWS Certified Machine Learning Engineer – Associate
- Former visiting researcher — MESA+ Institute (Netherlands)
- Collaborations: CNES, CEA

[LinkedIn](https://www.linkedin.com/in/halidouabdoulyasset) · [Email](mailto:habdoulyasset@icloud.com)

---

## 📄 License

MIT License — feel free to use and contribute.
