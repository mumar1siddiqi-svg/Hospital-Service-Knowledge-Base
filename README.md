# KRR-A02: Hospital Service Knowledge Base

**Course:** Knowledge Representation and Reasoning (KRR) — BS Artificial Intelligence (5th Semester)  
**Student Name:** Muhammad Umar Siddiqi  
**Registration Number:** 15959  
**Project Code:** KRR-A02  
**External Dataset Source:** Wikidata Query Service (`https://query.wikidata.org/`)

---

## Project Overview

A hospital information desk must route visitors quickly and accurately to appropriate departments, specialists, services, facilities, and appointment slots using **structured knowledge — never medical diagnosis**. This project implements a complete, **Neuro-Symbolic Knowledge Representation and Reasoning (KRR) + Machine Learning** product in Python integrating:

1. **Relational Fact Base (`src/facts.py`):** 465 ground relational assertions with provenance tracking, wildcard lookup, live booking synchronization, and Prolog-style conjunctive variable unification.
2. **Minsky Frame System (`src/frames.py`):** 16 Class Frames and 93 Instance Frames featuring named slots, default facets, domain constraints, single/multiple inheritance (`IS_A` / `INSTANCE_OF`), explicit slot overriding provenance, and live procedural `if_needed` demons.
3. **Labelled Knowledge Graph / Semantic Network (`src/semantic_network.py`):** 109 typed nodes and 260 directed labelled weighted edges supporting BFS shortest-hop traversal, Any-to-Any Dijkstra minimum walking-distance wayfinding, bounded DFS enumeration, and 2-hop to 4-hop relational pattern traversal.
4. **Forward-Chaining Production Rule Engine (`src/rule_engine.py`):** 22 priority-ordered non-diagnostic administrative routing, eligibility, accessibility, facility-support, and appointment-policy rules (exceeding the >=16 rule scope requirement) with full reasoning traces.
5. **Trained Multi-Task NLP/ML Router & NLU Extractor (`src/ml_router.py`, `src/train_model.py`):** Word (1–2) + Character (3–5) TF-IDF Hybrid Ensemble (L2 Softmax Logistic Regression + Multinomial Naive Bayes) trained with zero-leakage Stratified Group Split + 5-Fold CV (**98.5%** Safety Intent test accuracy, **82.0%** 12-Dept test accuracy, **85.2%** Service 5-Fold CV), typo resilience, and automatic NLU extraction of age, day, language, wheelchair, insurance, and visit hour.
6. **Neuro-Symbolic Safety Guardrails & Live Appointment Booking (`src/safety_guardrails.py`, `src/knowledge_base.py`):** Dual Symbolic + ML refusal of diagnosis/prescriptions, immediate 24/7 Emergency redirects, symbolic age-consistency constraints, and live appointment slot booking/cancellation (`APT-2026-XXXX`) synchronized across all KRR layers.

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── data/
│   ├── wikidata_sparql_queries.rq      # Documented SPARQL queries for query.wikidata.org
│   ├── prepare_dataset.py              # Live Wikidata SPARQL ETL & operational enrichment
│   ├── DATASET_PREPARATION.md          # Dataset preparation documentation
│   ├── raw_wikidata_healthcare.json    # Live Wikidata SPARQL JSON capture (36 resolved QIDs)
│   ├── hospital_entities.csv           # 93 cleaned hospital entities
│   ├── hospital_relationships.csv      # 200 cleaned semantic relationships
│   └── hospital_kb_prepared.json       # Unified structured KB input
├── src/
│   ├── facts.py                        # Relational Fact Base & conjunctive unification
│   ├── frames.py                       # Minsky Frames, inheritance, overriding & demons
│   ├── semantic_network.py             # Labelled Knowledge Graph, BFS, DFS, Dijkstra, multi-hop
│   ├── rule_engine.py                  # 22 forward-chaining non-diagnostic routing rules
│   ├── safety_guardrails.py            # Non-diagnostic policy & emergency redirect guardrails
│   ├── knowledge_base.py               # Unified HospitalServiceKB engine
│   └── visualizer.py                   # Generates 8 high-resolution figures & CLI captures
├── app/
│   ├── cli_demo.py                     # Interactive CLI Information Desk & scripted demo runner
│   └── web_demo.py                     # Live Web Dashboard (http://127.0.0.1:8050) for class viva
├── tests/
│   └── test_hospital_kb.py             # 18 automated pytest test cases (18/18 PASS)
├── outputs/
│   ├── logs/                           # Dataset prep, CLI demo, multi-hop & pytest logs
│   ├── tables/                         # Entity table, relationship table, and 22-rule catalog CSVs
│   └── figures/                        # 8 high-res (300 DPI) diagrams, charts & screenshots
└── report/
    ├── generate_report.py              # Reproducible 25–30 page academic report generator
    ├── KRR_A02_Hospital_Service_Knowledge_Base_Report.docx
    ├── KRR_A02_Hospital_Service_Knowledge_Base_Report.pdf
    ├── generate_progress_report.py     # Plain-English 4-page progress update generator
    ├── KRR_A02_Progress_Report.docx
    ├── KRR_A02_Progress_Report.pdf
    ├── generate_presentation.py        # 14-slide fun & clear class presentation generator
    └── KRR_A02_Hospital_Service_KB_Presentation.pptx
```

---

## Quick Start & Live Class Demonstration

### 0. One-Click Standalone Windows Executable (Fastest for Viva & Presentation!)
Simply double-click **`Hospital_Service_KB_KRR_A02.exe`** in the project root folder!
- Zero Python setup required (works even on another Windows PC).
- Launches the branded **KRR-A02 Desktop Control Center**, starts the local Neuro-Symbolic Web Server automatically (port `8050` or next free port), and opens the **7-Tab Web Dashboard** in your browser automatically.
- Includes one-click **Open Dashboard**, **Run 34-Input Verification**, **Open Sample Inputs (.txt)**, **Copy URL**, and **Stop Server & Exit**.
- To rebuild the `.exe` anytime: `.\.venv\Scripts\python.exe build_exe.py`

### 1. Re-run Dataset Preparation (Wikidata SPARQL ETL)
```powershell
.\.venv\Scripts\python.exe data\prepare_dataset.py
```

### 2. Run All 27 Automated Test Cases & 34 Sample Inputs
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests\test_hospital_kb.py
.\.venv\Scripts\python.exe app\cli_demo.py --test-inputs sample_test_inputs.txt
```

### 3. Re-Train the Multi-Task ML/NLP Router (~20s)
```powershell
.\.venv\Scripts\python.exe data\build_training_data.py
.\.venv\Scripts\python.exe src\train_model.py
```

### 4. Launch Live 7-Tab Web Application (Recommended for Class Presentation & Viva)
```powershell
.\.venv\Scripts\python.exe app\web_demo.py
```
Then open **http://127.0.0.1:8050** in your browser for Smart Desk & Live Booking, Interactive SVG Floorplan & Knowledge Graph, Frame Inspector, Multi-Hop & FactBase Explorer, ML Metrics & `sample_test_inputs.txt` Batch Tester, and all 22 Production Rules.

### 5. Plain-English Guide & Academic Deliverables
- Plain-English Guide: `PROJECT_COMPLETE_SIMPLE_GUIDE.md` & `report/KRR_A02_Complete_Simple_Guide.docx` / `.pdf`
- Final Academic Report: `report/KRR_A02_Hospital_Service_Knowledge_Base_Report.docx` / `.pdf`
- Progress Report: `report/KRR_A02_Progress_Report.docx` / `.pdf`
- 15-Slide Class Presentation: `report/KRR_A02_Hospital_Service_KB_Presentation.pptx` / `.pdf`
