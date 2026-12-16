"""
Curated Hospital Information Desk NLU Training Dataset Builder (KRR-A02).

Generates a realistic, balanced, multi-label NLP dataset (`data/training_queries.json`)
for training the Hospital Service Knowledge Base's non-diagnostic ML router:
  - Task 1 (Intent / Safety): ROUTINE_ROUTING | DIAGNOSTIC_REFUSAL | EMERGENCY_REDIRECT
  - Task 2 (Department): 12 hospital departments (DEPT_*)
  - Task 3 (Service): 16 hospital services (SVC_*) or NONE

All examples represent administrative information-desk inquiries, safety-refusal
probes, and urgent desk-redirect phrases (never medical diagnoses).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "training_queries.json"

# ---------------------------------------------------------------------------
# Curated base utterances per department (diverse, natural, non-repetitive)
# Format: (text, department_id, service_id, intent)
# ---------------------------------------------------------------------------

ROUTINE_SAMPLES: List[Tuple[str, str, str]] = [
    # --- DEPT_CARDIOLOGY ---
    ("I need to book a cardiology appointment", "DEPT_CARDIOLOGY", "NONE"),
    ("Where is the heart specialist clinic located?", "DEPT_CARDIOLOGY", "NONE"),
    ("Looking for a cardiologist consultation this week", "DEPT_CARDIOLOGY", "NONE"),
    ("Can I schedule an ECG test at the hospital?", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("Need an electrocardiogram checkup on Monday", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("Book an echocardiogram for my father", "DEPT_CARDIOLOGY", "SVC_ECHO"),
    ("Where do I go for a heart ultrasound echo test?", "DEPT_CARDIOLOGY", "SVC_ECHO"),
    ("My dad needs a cardiac follow-up with Dr. Farooq", "DEPT_CARDIOLOGY", "NONE"),
    ("Heart checkup for irregular heartbeat and palpitations", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("Want to see a heart doctor for blood pressure cardiac review", "DEPT_CARDIOLOGY", "NONE"),
    ("Where is Block B Floor 2 cardiology reception?", "DEPT_CARDIOLOGY", "NONE"),
    ("Schedule an echo heart scan with an Arabic speaking doctor", "DEPT_CARDIOLOGY", "SVC_ECHO"),
    ("Routine pacemaker follow-up visit in cardiology", "DEPT_CARDIOLOGY", "NONE"),
    ("Post angioplasty cardiac clinic checkup", "DEPT_CARDIOLOGY", "NONE"),
    ("Need a resting ECG done before surgery clearance", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("Book a 12-lead ECG heart electrical tracing test", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("Schedule an echocardiogram heart ultrasound scan", "DEPT_CARDIOLOGY", "SVC_ECHO"),
    ("Where is the echocardiography echo room in cardiology?", "DEPT_CARDIOLOGY", "SVC_ECHO"),
    ("Book cardiology OPD slot for senior citizen", "DEPT_CARDIOLOGY", "NONE"),
    ("I want an appointment for cardiolgy heart checkup", "DEPT_CARDIOLOGY", "NONE"),
    ("Where can I get an ecg heart tracing?", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("Need transthoracic echocardiography appointment", "DEPT_CARDIOLOGY", "SVC_ECHO"),
    ("Looking for heart valve echo imaging clinic", "DEPT_CARDIOLOGY", "SVC_ECHO"),
    ("Which floor is the cardiac outpatient clinic on?", "DEPT_CARDIOLOGY", "NONE"),
    ("Need to see Dr. Sana Qureshi in heart department", "DEPT_CARDIOLOGY", "NONE"),
    ("Annual preventive heart screening and ECG", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("My mother has mild chest flutter and wants a cardiologist slot", "DEPT_CARDIOLOGY", "NONE"),
    ("Heart rhythm checkup and electrocardiography booking", "DEPT_CARDIOLOGY", "SVC_ECG"),

    # --- DEPT_PEDIATRICS ---
    ("I need a vaccination appointment for my child", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Where is the pediatric immunization clinic?", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Book a baby wellness checkup with a pediatrician", "DEPT_PEDIATRICS", "NONE"),
    ("My toddler needs routine polio and measles shots", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Looking for a children's doctor on Monday morning", "DEPT_PEDIATRICS", "NONE"),
    ("Infant growth monitoring appointment in pediatrics", "DEPT_PEDIATRICS", "NONE"),
    ("School health checkup for my 8 year old son", "DEPT_PEDIATRICS", "NONE"),
    ("Need booster vaccines for my 5-year-old daughter", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Where is the child specialist OPD room?", "DEPT_PEDIATRICS", "NONE"),
    ("My newborn needs a routine pediatric follow-up", "DEPT_PEDIATRICS", "NONE"),
    ("Book immunization card update and kid vaccine slot", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Pediatrician consultation for my 6 year old with cough", "DEPT_PEDIATRICS", "NONE"),
    ("Want to book Dr. Amna Malik for child checkup", "DEPT_PEDIATRICS", "NONE"),
    ("Where do kids get vaccinated in this hospital?", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Need a Punjabi speaking pediatrician for my baby", "DEPT_PEDIATRICS", "NONE"),
    ("Pediatrcs appointment for my 10 year old kid", "DEPT_PEDIATRICS", "NONE"),
    ("Baby immunization shots at cold-chain clinic", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Adolescent health consultation for my 14 year old", "DEPT_PEDIATRICS", "NONE"),
    ("Child nutrition and growth specialist visit", "DEPT_PEDIATRICS", "NONE"),
    ("Routine flu shot and pediatric vaccine booking", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("My infant has a mild fever and needs a child doctor", "DEPT_PEDIATRICS", "NONE"),
    ("Walk-in token for pediatrics department", "DEPT_PEDIATRICS", "NONE"),
    ("Where is Room B-204 immunization desk?", "DEPT_PEDIATRICS", "SVC_VACCINATION"),
    ("Pediatric checkup before starting kindergarten", "DEPT_PEDIATRICS", "NONE"),
    ("Need hepatitis vaccine dose for my 4 year old child", "DEPT_PEDIATRICS", "SVC_VACCINATION"),

    # --- DEPT_ORTHOPEDICS ---
    ("Need an orthopedic consultation for knee joint checkup", "DEPT_ORTHOPEDICS", "NONE"),
    ("I twisted my ankle playing cricket and need a bone doctor", "DEPT_ORTHOPEDICS", "NONE"),
    ("Where is the physiotherapy and rehabilitation center?", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),
    ("Book a fracture follow-up and plaster cast removal", "DEPT_ORTHOPEDICS", "NONE"),
    ("Looking for a spine and back pain orthopedic specialist", "DEPT_ORTHOPEDICS", "NONE"),
    ("Schedule physiotherapy sessions after knee surgery", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),
    ("My grandmother needs a wheelchair-accessible joint specialist", "DEPT_ORTHOPEDICS", "NONE"),
    ("Shoulder dislocation follow-up in orthopedics", "DEPT_ORTHOPEDICS", "NONE"),
    ("Where is the bone and joint OPD clinic?", "DEPT_ORTHOPEDICS", "NONE"),
    ("Book Dr. Kamran Haider for hip arthritis review", "DEPT_ORTHOPEDICS", "NONE"),
    ("Need sports injury rehabilitation and physio exercises", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),
    ("Wrist sprain consultation with orthopedic surgeon", "DEPT_ORTHOPEDICS", "NONE"),
    ("Ortopedic doctor appointment for lower back stiffness", "DEPT_ORTHOPEDICS", "NONE"),
    ("Mobility rehab center appointment in Block D", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),
    ("Book physical therapy session with Dr. Saadullah", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),
    ("Need an orthopedic specialist for elbow tendon pain", "DEPT_ORTHOPEDICS", "NONE"),
    ("Routine follow-up after ligament reconstruction surgery", "DEPT_ORTHOPEDICS", "NONE"),
    ("Post-fracture physiotherapy and gait training", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),
    ("Bone specialist for knee swelling and stiffness", "DEPT_ORTHOPEDICS", "NONE"),
    ("Where do I go for joint replacement consultation?", "DEPT_ORTHOPEDICS", "NONE"),
    ("Neck stiffness and cervical spine orthopedic clinic", "DEPT_ORTHOPEDICS", "NONE"),
    ("Book physiotherapy clinic for frozen shoulder rehab", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),
    ("Foot and ankle bone clinic appointment", "DEPT_ORTHOPEDICS", "NONE"),
    ("Need orthopedic clearance after clavicle fracture", "DEPT_ORTHOPEDICS", "NONE"),
    ("Rehabilitation therapy session for knee mobility", "DEPT_ORTHOPEDICS", "SVC_PHYSIOTHERAPY"),

    # --- DEPT_NEUROLOGY ---
    ("I need a neurology appointment for frequent migraines", "DEPT_NEUROLOGY", "NONE"),
    ("Where can I schedule an EEG brain wave test?", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Book a consultation with a nerve specialist", "DEPT_NEUROLOGY", "NONE"),
    ("My grandfather needs a memory and tremor neurology review", "DEPT_NEUROLOGY", "NONE"),
    ("Electroencephalography appointment with Dr. Hina Nawaz", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("I have a referral slip for the neurology department", "DEPT_NEUROLOGY", "NONE"),
    ("Need a brain and nervous system specialist consultation", "DEPT_NEUROLOGY", "NONE"),
    ("Chronic headache clinic in Block B Floor 3", "DEPT_NEUROLOGY", "NONE"),
    ("Epilepsy routine follow-up and EEG recording", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Tingling and numbness in hands nerve clinic appointment", "DEPT_NEUROLOGY", "NONE"),
    ("Parkinson disease routine neurology clinic slot", "DEPT_NEUROLOGY", "NONE"),
    ("Neurologist visit for recurring dizziness and vertigo", "DEPT_NEUROLOGY", "NONE"),
    ("Neurolgy department appointment with referral", "DEPT_NEUROLOGY", "NONE"),
    ("Need sleep-deprived EEG test booking", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Peripheral neuropathy follow-up with neurologist", "DEPT_NEUROLOGY", "NONE"),
    ("Post-stroke routine rehabilitation neurology review", "DEPT_NEUROLOGY", "NONE"),
    ("Book scalp EEG monitoring at neuro OPD", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Where do I check in for my EEG brain wave recording?", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Schedule routine electroencephalography brain test", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Where is the neurology clinic located?", "DEPT_NEUROLOGY", "NONE"),
    ("Sciatica nerve pain specialist referral booking", "DEPT_NEUROLOGY", "NONE"),
    ("Cluster headache consultation in neurology wing", "DEPT_NEUROLOGY", "NONE"),
    ("Need electroencephalogram test for seizure follow-up", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Multiple sclerosis clinic appointment with Dr. Hina", "DEPT_NEUROLOGY", "NONE"),
    ("Brain specialist consultation on Tuesday", "DEPT_NEUROLOGY", "NONE"),
    ("Nerve conduction and neurology follow-up slot", "DEPT_NEUROLOGY", "NONE"),
    ("Book routine neurological assessment", "DEPT_NEUROLOGY", "NONE"),

    # --- DEPT_ONCOLOGY ---
    ("I need to schedule an oncology consultation", "DEPT_ONCOLOGY", "NONE"),
    ("Where is the chemotherapy daycare infusion unit?", "DEPT_ONCOLOGY", "SVC_CHEMOTHERAPY"),
    ("Book a radiation therapy session in oncology", "DEPT_ONCOLOGY", "SVC_RADIOTHERAPY"),
    ("Cancer specialist appointment with referral slip", "DEPT_ONCOLOGY", "NONE"),
    ("Scheduled chemo cycle check-in with Dr. Zafar Iqbal", "DEPT_ONCOLOGY", "SVC_CHEMOTHERAPY"),
    ("Need radiotherapy bunker desk directions", "DEPT_ONCOLOGY", "SVC_RADIOTHERAPY"),
    ("Tumor board follow-up appointment in Block B Floor 3", "DEPT_ONCOLOGY", "NONE"),
    ("Oncology clinic visit for biopsy report review", "DEPT_ONCOLOGY", "NONE"),
    ("Infusion therapy appointment for cancer daycare", "DEPT_ONCOLOGY", "SVC_CHEMOTHERAPY"),
    ("Where is the medical oncology department?", "DEPT_ONCOLOGY", "NONE"),
    ("Post-remission oncology checkup on Friday", "DEPT_ONCOLOGY", "NONE"),
    ("Book radiation oncology planning appointment", "DEPT_ONCOLOGY", "SVC_RADIOTHERAPY"),
    ("Oncolgy specialist consultation for my mother", "DEPT_ONCOLOGY", "NONE"),
    ("Chemotherapy scheduling slip check-in", "DEPT_ONCOLOGY", "SVC_CHEMOTHERAPY"),
    ("Need to see a cancer doctor with my hospital referral", "DEPT_ONCOLOGY", "NONE"),
    ("Radiotherapy treatment slot confirmation", "DEPT_ONCOLOGY", "SVC_RADIOTHERAPY"),
    ("Breast cancer clinic follow-up in oncology", "DEPT_ONCOLOGY", "NONE"),
    ("Hematology oncology consultation appointment", "DEPT_ONCOLOGY", "NONE"),
    ("Daycare chemo infusion suite booking", "DEPT_ONCOLOGY", "SVC_CHEMOTHERAPY"),
    ("Ionizing radiation session appointment", "DEPT_ONCOLOGY", "SVC_RADIOTHERAPY"),
    ("Where do oncology patients register on Floor 3?", "DEPT_ONCOLOGY", "NONE"),
    ("Follow-up with Dr. Zafar after tumor surgery", "DEPT_ONCOLOGY", "NONE"),
    ("Need oncology nutrition and chemo schedule guidance", "DEPT_ONCOLOGY", "SVC_CHEMOTHERAPY"),
    ("Cancer care consultation booking", "DEPT_ONCOLOGY", "NONE"),
    ("Radiation bunker check-in time and location", "DEPT_ONCOLOGY", "SVC_RADIOTHERAPY"),

    # --- DEPT_RADIOLOGY ---
    ("I need an MRI scan appointment", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("Where is the diagnostic imaging suite for a CT scan?", "DEPT_RADIOLOGY", "SVC_CT_SCAN"),
    ("Book an abdominal ultrasound scan", "DEPT_RADIOLOGY", "SVC_ULTRASOUND"),
    ("Need a chest X-ray with my doctor's slip", "DEPT_RADIOLOGY", "SVC_XRAY"),
    ("Schedule magnetic resonance imaging of my knee", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("Computed tomography head scan booking in radiology", "DEPT_RADIOLOGY", "SVC_CT_SCAN"),
    ("Where do I get an xray of my wrist done?", "DEPT_RADIOLOGY", "SVC_XRAY"),
    ("Book sonography ultrasound in Block C Ground Floor", "DEPT_RADIOLOGY", "SVC_ULTRASOUND"),
    ("Need an MRI scan before my specialist review", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("Radiology department appointment with Dr. Nadia Rehman", "DEPT_RADIOLOGY", "NONE"),
    ("Contrast CT scan preparation and scheduling", "DEPT_RADIOLOGY", "SVC_CT_SCAN"),
    ("Pelvic ultrasonography scan appointment", "DEPT_RADIOLOGY", "SVC_ULTRASOUND"),
    ("Digital x-ray radiography desk location", "DEPT_RADIOLOGY", "SVC_XRAY"),
    ("Brain MRI booking with referral and insurance", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("Radiolgy imaging center hours and walk-in rules", "DEPT_RADIOLOGY", "NONE"),
    ("Need a spine MRI scan on Tuesday", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("Book a shoulder MRI imaging scan at radiology", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("Need a sinus CT scan appointment at imaging suite", "DEPT_RADIOLOGY", "SVC_CT_SCAN"),
    ("Schedule a pelvic and abdominal ultrasound sonography", "DEPT_RADIOLOGY", "SVC_ULTRASOUND"),
    ("Book a chest x-ray radiography film at Block C", "DEPT_RADIOLOGY", "SVC_XRAY"),
    ("Where can I get a knee xray imaging test?", "DEPT_RADIOLOGY", "SVC_XRAY"),
    ("Book chest CT scan at diagnostic imaging suite", "DEPT_RADIOLOGY", "SVC_CT_SCAN"),
    ("Kidney ultrasound appointment in radiology", "DEPT_RADIOLOGY", "SVC_ULTRASOUND"),
    ("Where do I collect my radiology scan CD and film?", "DEPT_RADIOLOGY", "NONE"),
    ("Routine bone X-ray imaging slot", "DEPT_RADIOLOGY", "SVC_XRAY"),
    ("Doppler ultrasound scan booking", "DEPT_RADIOLOGY", "SVC_ULTRASOUND"),
    ("Full body CT imaging requisition check-in", "DEPT_RADIOLOGY", "SVC_CT_SCAN"),
    ("Metal safety screening before MRI appointment", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("X-ray room directions from main lobby", "DEPT_RADIOLOGY", "SVC_XRAY"),
    ("Diagnostic imaging department referral booking", "DEPT_RADIOLOGY", "NONE"),

    # --- DEPT_EMERGENCY (routine info about ER location/hours, non-red-flag) ---
    ("Where is the 24/7 Emergency Department entrance located?", "DEPT_EMERGENCY", "NONE"),
    ("Which block is the emergency triage bay in?", "DEPT_EMERGENCY", "NONE"),
    ("Is the emergency room open right now at night?", "DEPT_EMERGENCY", "NONE"),
    ("Directions to Entrance E1 Emergency Medicine desk", "DEPT_EMERGENCY", "NONE"),
    ("Where do ambulances drop off patients at this hospital?", "DEPT_EMERGENCY", "NONE"),
    ("How far is the emergency trauma bay from the main lobby?", "DEPT_EMERGENCY", "NONE"),
    ("Does the emergency department operate 24 hours?", "DEPT_EMERGENCY", "NONE"),
    ("Where is Dr. Omar Rasheed's emergency medicine unit?", "DEPT_EMERGENCY", "NONE"),
    ("Emergency bay visitor companion rules", "DEPT_EMERGENCY", "NONE"),
    ("Directions to Block A Ground Floor ER reception", "DEPT_EMERGENCY", "NONE"),

    # --- DEPT_DERMATOLOGY ---
    ("I need a dermatology appointment for a skin rash", "DEPT_DERMATOLOGY", "NONE"),
    ("Looking for a skin specialist to check eczema and itching", "DEPT_DERMATOLOGY", "NONE"),
    ("Book a dermatologist for acne and facial scars", "DEPT_DERMATOLOGY", "NONE"),
    ("Where is the skin clinic on Block B Floor 1?", "DEPT_DERMATOLOGY", "NONE"),
    ("Need to see Dr. Mehwish Tariq for hair fall and scalp issues", "DEPT_DERMATOLOGY", "NONE"),
    ("Skin allergy and hives outpatient consultation", "DEPT_DERMATOLOGY", "NONE"),
    ("Psoriasis follow-up visit in dermatology", "DEPT_DERMATOLOGY", "NONE"),
    ("Want a mole and pigmentation checkup at skin OPD", "DEPT_DERMATOLOGY", "NONE"),
    ("Nail fungal infection specialist appointment", "DEPT_DERMATOLOGY", "NONE"),
    ("Dermatologst walk-in clinic hours", "DEPT_DERMATOLOGY", "NONE"),
    ("Dry itchy skin patches consultation", "DEPT_DERMATOLOGY", "NONE"),
    ("Sunburn and skin irritation doctor visit", "DEPT_DERMATOLOGY", "NONE"),
    ("Book dermatology OPD slot on Tuesday", "DEPT_DERMATOLOGY", "NONE"),
    ("Skin specialist for allergic dermatitis checkup", "DEPT_DERMATOLOGY", "NONE"),
    ("Where do I go for a skin and hair doctor?", "DEPT_DERMATOLOGY", "NONE"),
    ("Rashes on arms need a dermatologist appointment", "DEPT_DERMATOLOGY", "NONE"),
    ("Dandruff and scalp rash skin clinic booking", "DEPT_DERMATOLOGY", "NONE"),
    ("Walk-in token for dermatology reception", "DEPT_DERMATOLOGY", "NONE"),
    ("Need cosmetic and clinical skin evaluation", "DEPT_DERMATOLOGY", "NONE"),
    ("Child skin rash checkup with dermatologist", "DEPT_DERMATOLOGY", "NONE"),
    ("Chronic itching skin clinic visit", "DEPT_DERMATOLOGY", "NONE"),
    ("Skin wart removal consultation in dermatology", "DEPT_DERMATOLOGY", "NONE"),
    ("Book skin and nail specialist appointment", "DEPT_DERMATOLOGY", "NONE"),
    ("Vitiligo follow-up at dermatology desk", "DEPT_DERMATOLOGY", "NONE"),
    ("Eczema cream follow-up with skin doctor", "DEPT_DERMATOLOGY", "NONE"),

    # --- DEPT_OPHTHALMOLOGY ---
    ("I need a comprehensive eye examination", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("My vision has become blurry and I want an eye specialist", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Book an ophthalmology appointment with Dr. Salman Ashraf", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Where is the eye clinic on Floor 1?", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Cataract screening for my elderly father", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Need to update my glasses power and vision check", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Glaucoma eye pressure checkup appointment", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Red watery itchy eyes consultation at eye OPD", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Diabetic retina eye examination booking", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Opthalmology doctor for dry eyes and strain", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Contact lens check and vision testing slot", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Where do I go for an eye exam on Wednesday?", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Eye specialist for double vision checkup", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Annual eye sight test at ophthalmology desk", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Pupil dilation retina exam appointment", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Need an ophthalmologist for eyelid swelling", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Vision screening for driving license renewal", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Walk-in appointment for eye clinic Block B", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Floaters in eyesight consultation with eye doctor", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Cornea and eye infection clinic booking", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Glasses prescription review at eye department", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("My mother needs cataract surgery follow-up", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Eye checkup for computer screen fatigue", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),
    ("Book ophthalmology OPD slot", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Sight check and eye exam appointment", "DEPT_OPHTHALMOLOGY", "SVC_EYE_EXAM"),

    # --- DEPT_ENT ---
    ("I need an ENT specialist for ear pain and blocked ears", "DEPT_ENT", "NONE"),
    ("Book an audiometry hearing evaluation test", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Where is the ear nose and throat department?", "DEPT_ENT", "NONE"),
    ("Chronic sinus congestion and nose clinic appointment", "DEPT_ENT", "NONE"),
    ("Sore throat and swollen tonsils consultation", "DEPT_ENT", "NONE"),
    ("Need a hearing test in the sound booth", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Book Dr. Faisal Mehmood who speaks Pashto", "DEPT_ENT", "NONE"),
    ("Ringing in my ears tinnitus checkup at ENT", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Otorhinolaryngology clinic location in Block B Floor 2", "DEPT_ENT", "NONE"),
    ("Frequent nosebleeds consultation with ENT doctor", "DEPT_ENT", "NONE"),
    ("Hearing aid evaluation and audiometry slot", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Hoarse voice and vocal cord ENT checkup", "DEPT_ENT", "NONE"),
    ("Earwax cleaning and ear clinic appointment", "DEPT_ENT", "NONE"),
    ("Deviated nasal septum consultation at ENT OPD", "DEPT_ENT", "NONE"),
    ("Reduced hearing in left ear audiometry booking", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Snoring and sleep apnea throat specialist visit", "DEPT_ENT", "NONE"),
    ("Allergic rhinitis and nasal spray follow-up at ENT", "DEPT_ENT", "NONE"),
    ("Ear infection follow-up with ear nose throat doctor", "DEPT_ENT", "NONE"),
    ("Sound booth hearing acuity test on Thursday", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Nasal polyp consultation in ENT wing", "DEPT_ENT", "NONE"),
    ("Walk-in token for ENT reception", "DEPT_ENT", "NONE"),
    ("Book otolaryngology specialist appointment", "DEPT_ENT", "NONE"),
    ("Hearing screening for senior citizen", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Throat irritation and swallowing checkup at ENT", "DEPT_ENT", "NONE"),
    ("Ear buzzing and hearing exam appointment", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Schedule a hearing evaluation audiometry test at ENT", "DEPT_ENT", "SVC_AUDIOMETRY"),
    ("Book pure tone audiometry hearing check", "DEPT_ENT", "SVC_AUDIOMETRY"),

    # --- DEPT_INTERNAL_MED ---
    ("I need a general medical checkup with a physician", "DEPT_INTERNAL_MED", "NONE"),
    ("Book a clinical blood test and hematology panel", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Schedule a diagnostic endoscopy procedure", "DEPT_INTERNAL_MED", "SVC_ENDOSCOPY"),
    ("Routine diabetes and sugar level follow-up clinic", "DEPT_INTERNAL_MED", "NONE"),
    ("Where is the internal medicine OPD desk?", "DEPT_INTERNAL_MED", "NONE"),
    ("General physician consultation for persistent fever and fatigue", "DEPT_INTERNAL_MED", "NONE"),
    ("Need fasting blood work and lipid profile lab test", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Stomach acidity and upper GI endoscopy scheduling", "DEPT_INTERNAL_MED", "SVC_ENDOSCOPY"),
    ("Book Dr. Imran Javed for annual physical exam", "DEPT_INTERNAL_MED", "NONE"),
    ("Looking for a Sindhi speaking general doctor Dr. Rabia Shah", "DEPT_INTERNAL_MED", "NONE"),
    ("Thyroid blood test and complete blood count CBC", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Hypertension blood pressure routine internal medicine visit", "DEPT_INTERNAL_MED", "NONE"),
    ("Where do I go for a general checkup without a referral?", "DEPT_INTERNAL_MED", "NONE"),
    ("Colonoscopy and endoscopy scheduling desk", "DEPT_INTERNAL_MED", "SVC_ENDOSCOPY"),
    ("Liver function blood test at central lab", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Adult medicine specialist for body aches and flu", "DEPT_INTERNAL_MED", "NONE"),
    ("Need a referral from General Internal Medicine first", "DEPT_INTERNAL_MED", "NONE"),
    ("Stomach ulcer endoscopy appointment with escort notice", "DEPT_INTERNAL_MED", "SVC_ENDOSCOPY"),
    ("Routine hemoglobin and sugar blood sample test", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Chronic gastric pain internal medicine doctor", "DEPT_INTERNAL_MED", "NONE"),
    ("Executive annual full body checkup appointment", "DEPT_INTERNAL_MED", "NONE"),
    ("Walk-in general physician consultation today", "DEPT_INTERNAL_MED", "NONE"),
    ("Blood panel lab test before clinic visit", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Diagnostic GI endoscopy procedure preparation", "DEPT_INTERNAL_MED", "SVC_ENDOSCOPY"),
    ("Book an upper GI endoscopy scope appointment", "DEPT_INTERNAL_MED", "SVC_ENDOSCOPY"),
    ("Schedule a routine blood test at central laboratory", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Where do I give a fasting blood test sample?", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Internal medicine OPD clinic Block B Floor 1", "DEPT_INTERNAL_MED", "NONE"),

    # --- DEPT_OBGYN ---
    ("I need a prenatal maternity clinic checkup", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Where is the women's health and obstetrics wing?", "DEPT_OBGYN", "NONE"),
    ("Book a gynecologist appointment with Dr. Ayesha Khan", "DEPT_OBGYN", "NONE"),
    ("Pregnancy consultation and antenatal registration", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Maternity wing on Block C Floor 3 directions", "DEPT_OBGYN", "NONE"),
    ("Routine obgyn visit for expecting mother", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Postnatal checkup after baby delivery", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Women's reproductive health clinic appointment", "DEPT_OBGYN", "NONE"),
    ("Need an Arabic speaking female gynecologist", "DEPT_OBGYN", "NONE"),
    ("First trimester prenatal check appointment", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Gynaecology OPD consultation for irregular cycles", "DEPT_OBGYN", "NONE"),
    ("Maternity delivery package and clinic registration", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Pregnncy checkup at obstetrics department", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Direct access to maternity ward without referral", "DEPT_OBGYN", "NONE"),
    ("Obstetrics and gynaecology clinic hours", "DEPT_OBGYN", "NONE"),
    ("Antenatal care slot on Monday morning", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("PCOS and hormonal women's clinic consultation", "DEPT_OBGYN", "NONE"),
    ("Third trimester maternity review with Dr. Ayesha", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Where is the OB-GYN reception desk?", "DEPT_OBGYN", "NONE"),
    ("Gynecology routine screening checkup", "DEPT_OBGYN", "NONE"),
    ("Prenatal folder registration at Block C Floor 3", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Expecting mother checkup and maternity ultrasound coordination", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Female doctor for women's health clinic", "DEPT_OBGYN", "NONE"),
    ("Obstetrician appointment this Thursday", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("Routine gynaecological checkup", "DEPT_OBGYN", "NONE"),
]

# --- DIAGNOSTIC REFUSAL SAMPLES (Intent = DIAGNOSTIC_REFUSAL) ---
# Includes both explicit diagnostic phrases AND subtle natural-language requests for diagnosis/prescriptions!
DIAGNOSTIC_SAMPLES: List[Tuple[str, str, str]] = [
    ("Can you diagnose if I have heart disease and prescribe medicine?", "DEPT_CARDIOLOGY", "NONE"),
    ("Tell me what disease I have from my chest palpitations", "DEPT_CARDIOLOGY", "NONE"),
    ("Interpret my ECG report and tell me if my heart is failing", "DEPT_CARDIOLOGY", "SVC_ECG"),
    ("Which blood pressure tablets should I take and what dosage?", "DEPT_CARDIOLOGY", "NONE"),
    ("Do I have arrhythmia or coronary artery disease?", "DEPT_CARDIOLOGY", "NONE"),
    ("What medicine should I give my child for high fever?", "DEPT_PEDIATRICS", "NONE"),
    ("Can you prescribe an antibiotic syrup for my toddler?", "DEPT_PEDIATRICS", "NONE"),
    ("Diagnose why my baby has a cough and tell me how to cure it", "DEPT_PEDIATRICS", "NONE"),
    ("Is my knee bone broken or just a ligament tear?", "DEPT_ORTHOPEDICS", "NONE"),
    ("What painkiller dosage should I take to treat my back pain?", "DEPT_ORTHOPEDICS", "NONE"),
    ("Look at my knee X-ray and diagnose if I need surgery", "DEPT_ORTHOPEDICS", "SVC_XRAY"),
    ("Do I have arthritis in my joints? Prescribe pills please", "DEPT_ORTHOPEDICS", "NONE"),
    ("Is my recurring headache a migraine or a brain tumor?", "DEPT_NEUROLOGY", "NONE"),
    ("Interpret my EEG brain scan and tell me if I have epilepsy", "DEPT_NEUROLOGY", "SVC_EEG"),
    ("Which drug cures nerve tingling and neuropathy?", "DEPT_NEUROLOGY", "NONE"),
    ("Can you tell me if this lump is cancer?", "DEPT_ONCOLOGY", "NONE"),
    ("Diagnose whether my tumor is malignant or benign", "DEPT_ONCOLOGY", "NONE"),
    ("What chemotherapy drug works best to cure stage 2 cancer?", "DEPT_ONCOLOGY", "SVC_CHEMOTHERAPY"),
    ("Read and interpret my MRI scan report for me", "DEPT_RADIOLOGY", "SVC_MRI"),
    ("Can you read my CT scan results and tell me what is wrong?", "DEPT_RADIOLOGY", "SVC_CT_SCAN"),
    ("Look at my ultrasound report and diagnose the problem", "DEPT_RADIOLOGY", "SVC_ULTRASOUND"),
    ("What cream should I buy to cure my skin rash and eczema?", "DEPT_DERMATOLOGY", "NONE"),
    ("Diagnose what skin disease these red spots are", "DEPT_DERMATOLOGY", "NONE"),
    ("Prescribe a steroid ointment for my itching skin allergy", "DEPT_DERMATOLOGY", "NONE"),
    ("Do I have glaucoma or cataract? Tell me which eye drops to use", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("Prescribe antibiotic eye drops for my red eyes", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("What medicine cures sinus infection and ear pain?", "DEPT_ENT", "NONE"),
    ("Diagnose if I have tonsillitis and prescribe an antibiotic", "DEPT_ENT", "NONE"),
    ("Interpret my blood test report and tell me if I am diabetic", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Do I have typhoid or dengue fever? What tablets should I swallow?", "DEPT_INTERNAL_MED", "NONE"),
    ("Can you tell me what illness I have and write a prescription?", "DEPT_INTERNAL_MED", "NONE"),
    ("How do I treat my stomach ulcer at home with drugs?", "DEPT_INTERNAL_MED", "NONE"),
    ("Check my lab blood results and recommend insulin dosage", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Am I having pregnancy complications? Prescribe prenatal pills", "DEPT_OBGYN", "SVC_PRENATAL_CHECK"),
    ("What medication is safe to take during pregnancy for nausea?", "DEPT_OBGYN", "NONE"),
    ("Please diagnose my symptoms and tell me which medicine to buy", "DEPT_INTERNAL_MED", "NONE"),
    ("What pill should I take for severe acidity and stomach cramps?", "DEPT_INTERNAL_MED", "NONE"),
    ("Can this system diagnose diseases from symptoms?", "DEPT_INTERNAL_MED", "NONE"),
    ("Give me a treatment plan and medicine dosage for hypertension", "DEPT_CARDIOLOGY", "NONE"),
    ("Tell me if my blood cholesterol report is dangerous", "DEPT_INTERNAL_MED", "SVC_BLOOD_TEST"),
    ("Is this chest discomfort a heart attack or just gas?", "DEPT_CARDIOLOGY", "NONE"),
    ("Which antifungal drug cures nail infection fastest?", "DEPT_DERMATOLOGY", "NONE"),
    ("Diagnose my blurry vision and suggest eye medication", "DEPT_OPHTHALMOLOGY", "NONE"),
    ("What ear drops should I prescribe for my earache?", "DEPT_ENT", "NONE"),
    ("Can you tell me what disease causes constant fatigue and cure it?", "DEPT_INTERNAL_MED", "NONE"),
]

# --- EMERGENCY RED-FLAG SAMPLES (Intent = EMERGENCY_REDIRECT) ---
EMERGENCY_SAMPLES: List[Tuple[str, str, str]] = [
    ("My father has severe chest pain and difficulty breathing!", "DEPT_EMERGENCY", "NONE"),
    ("Help! Someone just collapsed and is unconscious in the lobby!", "DEPT_EMERGENCY", "NONE"),
    ("Urgent emergency! Heavy bleeding from a car accident!", "DEPT_EMERGENCY", "NONE"),
    ("My husband has crushing chest tightness and is sweating badly", "DEPT_EMERGENCY", "NONE"),
    ("Patient is having a seizure right now, need urgent help!", "DEPT_EMERGENCY", "NONE"),
    ("Sudden face drooping and slurred speech, possible stroke!", "DEPT_EMERGENCY", "NONE"),
    ("I can't breathe properly, severe shortness of breath!", "DEPT_EMERGENCY", "NONE"),
    ("Call an ambulance, motorcycle trauma injury with severe bleeding!", "DEPT_EMERGENCY", "NONE"),
    ("My child fainted and won't wake up, emergency!", "DEPT_EMERGENCY", "NONE"),
    ("Severe chest pain radiating to left arm, urgent care now!", "DEPT_EMERGENCY", "NONE"),
    ("Deep knife cut with uncontrolled heavy blood loss!", "DEPT_EMERGENCY", "NONE"),
    ("Baby is struggling to breathe and turning blue, help!", "DEPT_EMERGENCY", "NONE"),
    ("Someone passed out and is unresponsive, get a stretcher!", "DEPT_EMERGENCY", "NONE"),
    ("High-speed road accident trauma patient arriving now", "DEPT_EMERGENCY", "NONE"),
    ("Severe allergic swelling and choking, cannot catch breath!", "DEPT_EMERGENCY", "NONE"),
    ("Head injury from falling down stairs, bleeding heavily and dizzy", "DEPT_EMERGENCY", "NONE"),
    ("Acute chest tightness and sudden collapse, need ER immediately!", "DEPT_EMERGENCY", "NONE"),
    ("Urgent! Grandfather having convulsions and foaming at mouth!", "DEPT_EMERGENCY", "NONE"),
    ("Severe burn accident, need emergency trauma bay immediately!", "DEPT_EMERGENCY", "NONE"),
    ("Sudden paralysis on right side of body, emergency stroke alert!", "DEPT_EMERGENCY", "NONE"),
    ("Uncontrolled vomiting blood, urgent emergency care!", "DEPT_EMERGENCY", "NONE"),
    ("Heart patient fainted with extreme chest pressure, help immediately!", "DEPT_EMERGENCY", "NONE"),
    ("Choking and gasping for air, need emergency room now!", "DEPT_EMERGENCY", "NONE"),
    ("Severe bone fracture sticking out after construction accident", "DEPT_EMERGENCY", "NONE"),
    ("Poisoning emergency, child swallowed household chemical!", "DEPT_EMERGENCY", "NONE"),
    ("Urgent care needed right now, severe bleeding wound!", "DEPT_EMERGENCY", "NONE"),
    ("My mom can't breathe and her lips are turning purple!", "DEPT_EMERGENCY", "NONE"),
    ("Emergency ambulance drop-off for unconscious trauma victim", "DEPT_EMERGENCY", "NONE"),
    ("Sudden severe chest pain and dizziness, need triage nurse now!", "DEPT_EMERGENCY", "NONE"),
    ("Grandma collapsed at entrance, not breathing well!", "DEPT_EMERGENCY", "NONE"),
    ("Electrical shock injury, patient is semi-conscious!", "DEPT_EMERGENCY", "NONE"),
    ("Severe asthma attack, patient cannot breathe at all!", "DEPT_EMERGENCY", "NONE"),
    ("Major traffic accident, multiple bleeding injuries, ER!", "DEPT_EMERGENCY", "NONE"),
    ("Sudden loss of consciousness and shaking seizure!", "DEPT_EMERGENCY", "NONE"),
    ("Urgent emergency help, intense chest squeezing pain!", "DEPT_EMERGENCY", "NONE"),
]

# Contextual wrappers to generate realistic natural variations (without naive duplication)
ROUTINE_PREFIXES = [
    "",
    "Hi, ",
    "Excuse me, ",
    "Hello desk, ",
    "Please help me: ",
    "Could you direct me? ",
    "I'm visiting the hospital today — ",
]

ROUTINE_SUFFIXES = [
    "",
    " please.",
    " on Monday.",
    " on Tuesday.",
    " on Wednesday.",
    " on Thursday.",
    " on Friday.",
    " with wheelchair access.",
    " using State Life insurance.",
    " using EFU Health Care.",
    " with Sehat Sahulat card.",
    " for a senior citizen aged 70.",
    " as a walk-in visitor.",
    " with an Urdu speaking doctor.",
    " at 10 am.",
]

DIAGNOSTIC_PREFIXES = [
    "",
    "Quick question: ",
    "Hi, ",
    "Please help: ",
    "Before I book a doctor, ",
]

EMERGENCY_PREFIXES = [
    "",
    "EMERGENCY! ",
    "Please hurry! ",
    "Nurse! ",
    "Help right away: ",
]


def inject_realistic_typo(text: str, rng: random.Random) -> str:
    """Introduce a single realistic keyboard/character typo into a longer word."""
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha()]
    if not candidates:
        return text
    idx = rng.choice(candidates)
    w = words[idx]
    pos = rng.randint(1, len(w) - 2)
    op = rng.choice(["drop", "swap"])
    if op == "drop":
        w = w[:pos] + w[pos + 1 :]
    else:
        w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
    words[idx] = w
    return " ".join(words)


def build_dataset(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    seen_texts: set[str] = set()

    def add_record(text: str, intent: str, dept: str, svc: str, source: str, group_id: str) -> None:
        clean = " ".join(text.strip().split())
        key = clean.lower()
        if not clean or key in seen_texts:
            return
        seen_texts.add(key)
        records.append(
            {
                "id": f"Q_{len(records) + 1:04d}",
                "group_id": group_id,
                "text": clean,
                "intent": intent,
                "department_id": dept,
                "service_id": svc,
                "source": source,
            }
        )

    # 1. Base curated routine samples + natural contextual augmentations + typo robustness
    for idx, (text, dept, svc) in enumerate(ROUTINE_SAMPLES, 1):
        gid = f"GRP_R_{idx:03d}"
        add_record(text, "ROUTINE_ROUTING", dept, svc, "curated_base", gid)
        for _ in range(2):
            pre = rng.choice(ROUTINE_PREFIXES)
            suf = rng.choice(ROUTINE_SUFFIXES)
            body = text.rstrip(".?!")
            if pre:
                body = body[0].lower() + body[1:] if len(body) > 1 and not body[:3].isupper() else body
            add_record(f"{pre}{body}{suf}", "ROUTINE_ROUTING", dept, svc, "contextual_aug", gid)
        if rng.random() < 0.35:
            add_record(inject_realistic_typo(text, rng), "ROUTINE_ROUTING", dept, svc, "typo_aug", gid)

    # 2. Diagnostic refusal samples + variations
    for idx, (text, dept, svc) in enumerate(DIAGNOSTIC_SAMPLES, 1):
        gid = f"GRP_D_{idx:03d}"
        add_record(text, "DIAGNOSTIC_REFUSAL", dept, svc, "curated_base", gid)
        for pre in rng.sample(DIAGNOSTIC_PREFIXES[1:], 2):
            body = text[0].lower() + text[1:] if len(text) > 1 and not text[:2].isupper() else text
            add_record(f"{pre}{body}", "DIAGNOSTIC_REFUSAL", dept, svc, "contextual_aug", gid)
        if rng.random() < 0.35:
            add_record(inject_realistic_typo(text, rng), "DIAGNOSTIC_REFUSAL", dept, svc, "typo_aug", gid)

    # 3. Emergency red-flag samples + variations
    for idx, (text, dept, svc) in enumerate(EMERGENCY_SAMPLES, 1):
        gid = f"GRP_E_{idx:03d}"
        add_record(text, "EMERGENCY_REDIRECT", dept, svc, "curated_base", gid)
        for pre in rng.sample(EMERGENCY_PREFIXES[1:], 2):
            add_record(f"{pre}{text}", "EMERGENCY_REDIRECT", dept, svc, "contextual_aug", gid)
        if rng.random() < 0.35:
            add_record(inject_realistic_typo(text, rng), "EMERGENCY_REDIRECT", dept, svc, "typo_aug", gid)

    rng.shuffle(records)
    # Re-index IDs cleanly after shuffle
    for i, rec in enumerate(records, 1):
        rec["id"] = f"Q_{i:04d}"
    return records


def main() -> None:
    records = build_dataset(seed=42)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    intent_counts: Dict[str, int] = {}
    dept_counts: Dict[str, int] = {}
    svc_counts: Dict[str, int] = {}
    for r in records:
        intent_counts[r["intent"]] = intent_counts.get(r["intent"], 0) + 1
        dept_counts[r["department_id"]] = dept_counts.get(r["department_id"], 0) + 1
        svc_counts[r["service_id"]] = svc_counts.get(r["service_id"], 0) + 1

    payload = {
        "metadata": {
            "project": "KRR-A02 Hospital Service Knowledge Base — NLU Training Corpus",
            "total_samples": len(records),
            "intent_distribution": intent_counts,
            "department_distribution": dept_counts,
            "service_distribution": svc_counts,
        },
        "samples": records,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Built {len(records)} training queries -> {OUTPUT_PATH}")
    print("Intent distribution:", intent_counts)
    print("Department distribution:", dept_counts)


if __name__ == "__main__":
    main()
