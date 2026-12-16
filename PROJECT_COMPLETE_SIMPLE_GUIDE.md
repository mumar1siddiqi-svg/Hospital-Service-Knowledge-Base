# KRR-A02: Hospital Service Knowledge Base — The Complete Project Explained in the Simplest Possible Words

**Student:** Muhammad Umar Siddiqi (Reg# 15959)  
**Course:** Knowledge Representation & Reasoning (KRR) — BS Artificial Intelligence (5th Semester)  
**Project Type:** Full Neuro-Symbolic AI Product (Trained Machine Learning + Symbolic Knowledge Base + Live Appointment Booking + Interactive Web App)

---

## 1. What Is This Project? (The 30-Second Explanation)

Imagine you walk into a huge, busy hospital. You are confused and stressed. You walk up to the **Main Information Desk** and ask:
- *"My 74-year-old dad is in a wheelchair and needs a knee checkup. We have EFU insurance."*
- *"I need an MRI scan before seeing my doctor."*
- *"Can you tell me if I have heart disease and which pills to take?"*
- *"Help! My father has severe chest pain and can't breathe!"*

Normally, a human receptionist has to remember 12 departments, 16 doctors, 27 appointment times, 8 floor zones, insurance rules, wheelchair elevators, visiting hours, and safety rules all in their head.

**Our project is a smart AI Hospital Information Desk** that does all of that automatically, accurately, and safely — **in less than 1 second** — and explains *why* it gave every single answer!

---

## 2. The Golden Rule of Our Project (Safety First!)

> **Our system NEVER acts like a doctor.**  
> It **NEVER** diagnoses diseases, **NEVER** reads/interprets lab or MRI reports, and **NEVER** prescribes medicines or dosages.

Instead, it strictly acts like a **super-smart, super-safe hospital receptionist**:
1. **If you ask for a diagnosis or medicine** (e.g., *"Do I have diabetes? What pills should I take?"*), it **politely refuses to diagnose** and immediately points you to the right licensed clinic/doctor.
2. **If there is an emergency** (e.g., *"severe chest pain"*, *"collapsed"*, *"heavy bleeding"*, *"can't breathe"*), it **skips all normal queues** and immediately sends you to the **24/7 Emergency Department (Block A, Ground Floor, Entrance E1)**.
3. **For normal visits**, it finds the right department, checks rules (age, wheelchair, referral, insurance, after-hours, language), shows the shortest walking route in meters, and lets you **book an appointment live on the spot**!

---

## 3. How Does the Brain Work? (6 Simple Building Blocks)

Most small student projects only use one simple trick (like `if/else` keywords). Our upgraded product is **Neuro-Symbolic AI**, meaning it combines a **Trained Machine Learning Brain** (for understanding messy human English + typos) with a **Symbolic KRR Brain** (for 100% logical, explainable hospital rules and maps).

Here is every single part explained like talking to a friend:

### Part 1: The Cleaned Hospital Dataset (`data/`)
Think of this as the **hospital's official directory book**.
- We connected to **Wikidata** (a trusted global encyclopedia of structured facts) using SPARQL queries to get official definitions and QIDs for medical departments, services, and facilities.
- We cleaned and combined that with local hospital details:
  - **12 Departments** (Cardiology, Pediatrics, Orthopedics, Neurology, Oncology, Radiology, Emergency, Dermatology, Ophthalmology, ENT, Internal Medicine, OB-GYN)
  - **16 Services** (ECG, Echo, MRI, CT Scan, Ultrasound, X-Ray, Vaccination, Physiotherapy, EEG, Chemotherapy, Radiotherapy, Blood Test, Endoscopy, Eye Exam, Audiometry, Prenatal Check)
  - **10 Facilities** (Emergency Bay, ICU, NICU, Operating Theater, 24/7 Pharmacy, Central Lab, Imaging Suite, OPD Wing, Rehab Center, Blood Bank)
  - **8 Physical Locations** (Main Lobby + Blocks A, B Floors 1–3, C Ground & Floor 3, D) with real walking distances in meters
  - **16 Medical Specialists** (with room numbers, spoken languages like Urdu/Arabic/Punjabi/Pashto/Sindhi, and years of experience)
  - **27 Appointment Slots** (`AVAILABLE`, `LIMITED`, or `BOOKED`, with fees in PKR)
  - **4 Approved Insurance Panels** (State Life, EFU Health Care, Jubilee Life, Sehat Sahulat Card)
  - **Total:** 93 entities and 200 semantic relationships.

---

### Part 2: The Trained Machine Learning / NLP Brain (`src/ml_router.py` & `src/train_model.py`)
**Why did we need ML?**  
Real people don't type exact robotic keywords. They write messy sentences like *"I twisted my ankle playing cricket"* or make spelling mistakes like *"cardiolgy"*, *"ortopedic"*, *"dermatologst"*, or *"blury vision"*. Simple keyword matching fails on those!

**How did we train our model properly?**
1. **Training Dataset (`data/training_queries.json`):** We built **1,264 realistic hospital visitor questions** covering all 12 departments, 16 services, diagnostic traps, emergency alerts, and realistic spelling typos.
2. **Smart Feature Extraction (Word + Character TF-IDF):** The model looks at both **whole words/phrases** (1–2 words) AND **small chunks of letters** (3–5 letter pieces called character n-grams). Because it learns letter chunks like `cardi`, `ortho`, `derma`, it still understands misspelled words!
3. **Three Trained Models Compared:** Following real ML best practices, we split the data **strictly by base-question groups (70% Train / 15% Validation / 15% Held-Out Test)** so zero augmented copies leak into the test set. We trained and compared:
   - **Multinomial Naive Bayes**
   - **L2-Regularized Softmax Logistic Regression** (trained with Adam optimizer + early stopping)
   - **Calibrated Hybrid Ensemble** (combining both models — our winner!)
4. **Three Jobs Predicted at Once (Multi-Task Learning):**
   - **Job 1 — Safety Intent:** Is this a normal visit (`ROUTINE_ROUTING`), a diagnosis request (`DIAGNOSTIC_REFUSAL`), or an emergency (`EMERGENCY_REDIRECT`)?  
     *Real Held-Out Test Score:* **98.5% Accuracy** (5-Fold CV: **98.2%**)
   - **Job 2 — Department Routing:** Which of the 12 departments fits best (plus Top-3 confidence % bars)?  
     *Real Held-Out Test Score:* **82.0% Accuracy** across 12 unseen classes (5-Fold CV: **83.8%**)
   - **Job 3 — Service Detection:** Does the visitor want a specific test/service like MRI, ECG, or Vaccination?  
     *Real 5-Fold CV Score:* **85.2% Accuracy**
5. **Auto-Reading Hidden Details (NLU Extractor):** Even if the user doesn't touch any dropdowns, our NLU automatically reads hidden details straight from their sentence — like **Age** (*"age 74"*), **Day** (*"on Monday"*), **Language** (*"speaks Arabic"*), **Wheelchair**, **Insurance** (*"EFU"*), **Time** (*"at 21:00"*), **Doctor name** (*"Dr. Farooq"*), **Walk-in**, or **No referral**.
6. **Saved Trained Weights:** Stored in `models/hospital_nlp_router.npz` and `models/hospital_nlp_router_meta.json`, with full metrics in `models/model_evaluation_report.json`.

---

### Part 3: Relational Fact Base (`src/facts.py`)
Think of the Fact Base as a **giant notebook of simple 3-word truths**, written like Prolog logic:
- `offers_service(DEPT_CARDIOLOGY, SVC_ECG)` → *"Cardiology offers ECG."*
- `performed_by(SVC_ECG, SPEC_DR_SANA)` → *"ECG is performed by Dr. Sana."*
- `speaks_language(SPEC_DR_SANA, Arabic)` → *"Dr. Sana speaks Arabic."*
- `slot_status(SLOT_03, AVAILABLE)` → *"Slot 03 is currently available."*

We have **465+ ground facts**. You can ask questions with variables (like `?spec`, `?slot`) using **Conjunctive Unification** — for example: *"Find every specialist who performs ECG, speaks Arabic, and has an AVAILABLE slot!"* — and it finds the exact answer logically.

---

### Part 4: Minsky Frames, Inheritance, Overriding & Demons (`src/frames.py`)
Think of a **Frame** as a **smart profile card** (like a template form) for every concept and object in the hospital:
- **Class Frames (16 templates):** e.g., `HospitalEntity` → `Department` → `ClinicalDepartment` or `DiagnosticDepartment`.
- **Instance Frames (93 real items):** e.g., `DEPT_CARDIOLOGY`, `DEPT_EMERGENCY`, `SVC_MRI`, `FAC_ICU`.

Three classic KRR superpowers work inside Frames:
1. **Inheritance (Saving Work):** `Department` has a default rule `open_24_7 = False` and `HospitalEntity` has `wheelchair_accessible = True`. So `DEPT_CARDIOLOGY` automatically inherits both without repeating them!
2. **Slot Overriding (Exceptions to the Rule):** Most departments close at 5 PM (`open_24_7 = False`), **EXCEPT** `DEPT_EMERGENCY`, which **overrides** it to `open_24_7 = True`! And `DEPT_ONCOLOGY` overrides `referral_required` from `False` to `True`. Our Frame Inspector shows a bright badge proving *which ancestor default was overridden*.
3. **Procedural `if_needed` Demons (Live Self-Calculating Slots):** Instead of storing a stale number for `available_slot_count`, the `Department` and `MedicalSpecialist` frames attach a live Python function (a **demon**). Whenever you inspect `DEPT_CARDIOLOGY`, the demon counts open slots in real time! If you book a slot in the Web UI, the count drops live from `3` to `2`!

---

### Part 5: Labelled Knowledge Graph / Semantic Network (`src/semantic_network.py`)
Think of the Semantic Network as a **giant spiderweb map** connecting everything in the hospital:
- **109 Nodes** (Departments, Services, Doctors, Slots, Facilities, Floors, Classes)
- **260 Labelled Weighted Edges** (arrows like `OFFERS_SERVICE`, `PERFORMED_BY`, `HAS_APPOINTMENT_SLOT`, `LOCATED_IN`, `ADJACENT_TO`, `CONNECTED_BY_ELEVATOR`, `REFERS_TO_SUPPORT`)

Four graph algorithms run on this map:
1. **Dijkstra's Algorithm (Any-to-Any Wayfinding):** Finds the **shortest walking path in meters** between ANY two places in the hospital (e.g., Main Lobby → Neurology = 65 meters, ~1 min walk; or Cardiology → 24/7 Pharmacy).
2. **Multi-Hop Traversal (2-Hop to 4-Hop):** Follows chains of arrows to answer deep questions, e.g. `Cardiology → OFFERS_SERVICE → ECG → PERFORMED_BY → Dr. Sana → HAS_APPOINTMENT_SLOT → SLOT_03`.
3. **BFS (Breadth-First Search):** Finds the fewest hops between any two nodes.
4. **DFS (Depth-First Search):** Lists all possible connection routes up to a depth limit.

---

### Part 6: Forward-Chaining Production Rule Engine (`src/rule_engine.py`) & Safety Guardrails (`src/safety_guardrails.py`)
Think of this as **22 official hospital policy rules (R01 to R22)** sorted by priority (highest priority = 100 runs first!).
Whenever a visitor asks a question, the engine runs **Forward Chaining**: it checks every `IF` condition, fires all matching `THEN` actions, derives new facts, and records a complete step-by-step **Reasoning Trace** so you can see *exactly* which rules fired and why!

Here is what the 22 rules cover in plain English:
- **R01 (Priority 100):** Emergency red flag → Send straight to 24/7 Emergency, skip queues.
- **R02 (Priority 95):** Diagnosis/medicine request → Refuse diagnosis safely, route to clinic.
- **R03 (Priority 85):** Age under 18 → Route to Pediatrics / require parent or guardian check-in.
- **R04 (Priority 80):** Senior citizen (Age 65+) → Fast-track Priority Counter P1 + elevator route.
- **R05 (Priority 79):** Wheelchair / mobility needed → Verify step-free ramp M1 + central elevator.
- **R06 (Priority 75):** Referral-required clinic (e.g. Oncology, Neurology, Radiology) with no slip → Advise General Internal Medicine first.
- **R07 (Priority 74):** Walk-in check → Check frame's `accepts_walkin` slot (issue token vs require booking).
- **R08 (Priority 73):** After-hours visit (before 8 AM or after 5 PM) → Check `open_24_7`; if closed, guide to 24/7 units.
- **R09 (Priority 70):** Procedure prep instructions (e.g. remove metal before MRI, wash hair before EEG).
- **R10 (Priority 68):** Multi-hop slot matcher → Finds open doctor appointment slots matching day & language.
- **R11 (Priority 65):** Insurance check → Verify panel in FactBase (Counter I-2 for cashless vs Billing B-1).
- **R12 (Priority 64):** OB-GYN / Maternity → Direct access to Women's Wing (Block C, Floor 3) + NICU link.
- **R13 (Priority 60):** Post-visit Pharmacy → Attach 24/7 Hospital Pharmacy directions automatically.
- **R14 (Priority 59):** Central Lab link → Attach Central Medical Lab when department uses lab support.
- **R15 (Priority 58):** Non-English language → Match speaking doctors or offer free Interpreter Desk.
- **R16 (Priority 57):** Fully-booked doctor fallback → If your chosen doctor (e.g. Dr. Farooq on Monday) is BOOKED, automatically recommend an open peer in the same department (Dr. Sana Qureshi)!
- **R17 (Priority 56):** ICU / NICU visiting → Show visiting hours, bed limit, and Security Desk S1 Visitor Pass rule.
- **R18 (Priority 55):** Blood Bank / Donor → Direct route to Block C Room C-04 + Photo ID notice.
- **R19 (Priority 54):** Rehab support → Link Orthopedics/Neurology to Block D Physiotherapy & Rehab Center.
- **R20 (Priority 52):** Early check-in → Advise arriving 20 minutes early for `LIMITED` or diagnostic slots.
- **R21 (Priority 51):** Pediatric Immunization → Room B-204, bring vaccination card, hours 09:00–14:00.
- **R22 (Priority 50):** Multi-service sequencing → Do your scan (e.g. MRI) 45–60 min BEFORE your specialist review!

---

## 4. What Makes This a Full Product (Not Just a Demo)?

1. **Neuro-Symbolic Consistency:** What if a user says *"My 72 year old father needs a knee checkup"*? Pure ML might get confused by the words *"year old"* (common in Pediatrics). Our Symbolic KB knows Pediatrics only serves age < 18, so it **automatically enforces age consistency** and routes to **Orthopedics**!
2. **Live Appointment Booking & Cancellation:** You can actually click **"Book Slot"** in the Web App, enter a visitor's name, and get a real confirmation slip (`APT-2026-0001`). That booking is saved to `data/bookings.json` and updates **Frames, FactBase, Semantic Network, and the `if_needed` demon live**! Cancelling restores the slot immediately.
3. **Interactive Visual Web Dashboard (`app/web_demo.py`) with 7 Tabs:**
   - **Tab 1 — Smart Desk & Booking:** Natural-language search, ML confidence bars, NLU auto-extracted chips, Dijkstra route, live booking modal, and fired rules trace.
   - **Tab 2 — Floorplan & Knowledge Graph:** Clickable SVG Hospital Map highlighting shortest walking routes + interactive clickable Semantic Network graph!
   - **Tab 3 — Live Bookings:** View confirmation slips and cancel bookings live.
   - **Tab 4 — Frame & Inheritance Inspector:** Search all 109 frames, inspect inheritance chains, overrides, and live demon counts.
   - **Tab 5 — Multi-Hop & FactBase:** Run 2-hop to 4-hop graph queries AND search all 465+ Prolog-style facts.
   - **Tab 6 — Trained ML Model & Batch Tester:** View real model comparison tables, 5-fold CV scores, Confusion Matrix heatmap, and click one button to run all 34 tests from `sample_test_inputs.txt`!
   - **Tab 7 — All 22 Production Rules:** Searchable and filterable by category.
4. **Verified Test Suite (`tests/test_hospital_kb.py`) & Sample Inputs (`sample_test_inputs.txt`):**
   - **27 / 27 automated pytest tests PASS** in under 0.4 seconds.
   - **34 / 34 real-world test inputs in `sample_test_inputs.txt` PASS (100%)**.

---

## 5. Complete Map of Project Files (What Every File Does)

| File / Folder | Plain-English Purpose |
|---|---|
| `sample_test_inputs.txt` | **34 verified ready-to-use test inputs** (routine, typos, guardrails, emergencies, complex multi-rule queries) that work 100% with the trained model. |
| `PROJECT_COMPLETE_SIMPLE_GUIDE.md` | This simple plain-English guide explaining the entire project. |
| `report/KRR_A02_Complete_Simple_Guide.docx` | Formatted Microsoft Word version of this simple guide (easy to print or share!). |
| `data/prepare_dataset.py` | Fetches & cleans Wikidata healthcare entities + builds `hospital_kb_prepared.json` and CSV tables. |
| `data/build_training_data.py` | Builds the 1,264-sample grouped NLP training dataset (`data/training_queries.json`). |
| `data/hospital_kb_prepared.json` | Clean master database of all 93 hospital entities and 200 relations. |
| `src/ml_router.py` | The trained Word+Char TF-IDF + Hybrid Ensemble ML model + NLU entity extractor. |
| `src/train_model.py` | Trains, cross-validates (5-fold zero-leakage), compares 3 models, and saves weights to `models/`. |
| `models/hospital_nlp_router.npz` | Saved trained ML model weights (fast, portable, zero external ML dependencies). |
| `models/model_evaluation_report.json` | Full ML evaluation report (accuracy, Macro-F1, model comparison, confusion matrices). |
| `src/facts.py` | Relational Fact Base (465+ facts, wildcard search, Prolog-style conjunctive unification). |
| `src/frames.py` | Minsky Frame System (16 Class Frames, 93 Instance Frames, inheritance, overrides, `if_needed` demons). |
| `src/semantic_network.py` | Labelled Knowledge Graph (109 nodes, 260 edges, BFS, DFS, Dijkstra, 2–4 hop traversal). |
| `src/rule_engine.py` | Forward-Chaining Production Rule Engine with all 22 non-diagnostic routing rules. |
| `src/safety_guardrails.py` | Neuro-Symbolic Safety Guardrails (blocks diagnosis/prescriptions, catches emergencies). |
| `src/knowledge_base.py` | The master brain uniting ML + KRR + Any-to-Any Wayfinding + Live Booking Engine. |
| `app/web_demo.py` | The full 7-tab Interactive Web Application (`http://127.0.0.1:8050`). |
| `app/cli_demo.py` | Terminal Information Desk, scripted demo runner (`--demo`), and batch input tester (`--test-inputs`). |
| `tests/test_hospital_kb.py` | 27 automated pytest tests verifying every KRR, ML, safety, wayfinding, and booking feature. |

---

## 6. How to Run Everything (Copy-Paste Commands)

Open PowerShell in `g:\KRR Major Project` and run:

1. **Launch the Live Web Application (Best for Demo & Viva):**
   ```powershell
   .\.venv\Scripts\python.exe app\web_demo.py
   ```
   Then open **http://127.0.0.1:8050** in Chrome or Edge!

2. **Test All 34 Sample Inputs from `sample_test_inputs.txt`:**
   ```powershell
   .\.venv\Scripts\python.exe app\cli_demo.py --test-inputs sample_test_inputs.txt
   ```

3. **Run All 27 Automated Unit & Integration Tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests\test_hospital_kb.py
   ```

4. **Re-Train the ML Model Anytime (Takes ~20 seconds):**
   ```powershell
   .\.venv\Scripts\python.exe data\build_training_data.py
   .\.venv\Scripts\python.exe src\train_model.py
   ```

5. **Run Interactive Terminal Desk or Refresh Demo Logs:**
   ```powershell
   .\.venv\Scripts\python.exe app\cli_demo.py
   .\.venv\Scripts\python.exe app\cli_demo.py --demo
   ```

---

## 7. Quick Viva / Presentation Cheat Sheet (Common Questions & Simple Answers)

- **Q1: Why did you combine Machine Learning with KRR (Neuro-Symbolic AI)?**  
  *Simple Answer:* Machine Learning is great at understanding messy human language and typos (like *"cardiolgy"* or *"twisted my ankle"*), while Symbolic KRR (Frames, Facts, Graph, 22 Rules) is 100% explainable, logical, and safe. Together, ML understands *what* the visitor is asking, and KRR proves *where* they should go and *why*!

- **Q2: How do you guarantee the system never gives medical diagnoses?**  
  *Simple Answer:* We use a two-layer Neuro-Symbolic Safety Guardrail. Both our symbolic policy rules AND our trained ML Safety Intent classifier (98.5% held-out test accuracy) screen every message. If either detects diagnosis or prescription intent, Rule `R02` fires, refuses diagnosis, and routes to a licensed clinic.

- **Q3: Can you show an example of Frame Inheritance, Overriding, and a Demon?**  
  *Simple Answer:* Open **Tab 4 (Frame Inspector)**:
  - **Inheritance:** `DEPT_CARDIOLOGY` inherits `open_24_7 = False` from `Department` and `wheelchair_accessible = True` from `HospitalEntity`.
  - **Overriding:** `DEPT_EMERGENCY` overrides `open_24_7` from `False` to `True`, and `DEPT_ONCOLOGY` overrides `referral_required` from `False` to `True`.
  - **Demon (`if_needed`):** `available_slot_count` on `DEPT_CARDIOLOGY` calculates live open slots dynamically. If we book a slot in Tab 1, it immediately drops from `3` to `2`!

- **Q4: How did you prevent data leakage when training your ML model?**  
  *Simple Answer:* Every base query and its variations share a `group_id`. We used **Stratified Group Splitting (70/15/15)** and **5-Fold Stratified Group Cross-Validation**, fitting the TF-IDF vectorizer **only on the training fold**. That means every validation and test query came from a completely unseen base sentence!

- **Q5: Show me a Multi-Hop Query and Dijkstra Wayfinding!**  
  *Simple Answer:* Open **Tab 2** to click two locations on the Hospital Floorplan SVG and see the glowing Dijkstra shortest walking path in meters, or open **Tab 5** to run the 3-hop query `DEPT_CARDIOLOGY → OFFERS_SERVICE → PERFORMED_BY → HAS_APPOINTMENT_SLOT`!
