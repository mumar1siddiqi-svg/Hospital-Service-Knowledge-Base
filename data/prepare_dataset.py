"""
Wikidata Healthcare Dataset Preparation & ETL Pipeline (KRR-A02).

Queries the Wikidata Query Service (https://query.wikidata.org/sparql) for
authoritative healthcare entities (medical specialties, clinical services,
hospital facilities), cleans and normalizes labels/descriptions, integrates
hospital operational data (locations, specialists, appointment slots, insurance
panels), and exports clean CSV & JSON tables for the Hospital Service KB.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import requests
except ImportError:
    requests = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
LOGS_DIR = PROJECT_ROOT / "outputs" / "logs"

WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "HospitalServiceKB-KRR-A02/1.0 (BS-AI Academic Project; mailto:student@university.edu)"

# Authoritative Wikidata QIDs queried from https://query.wikidata.org/
WIKIDATA_SPECIALTIES: Dict[str, Dict[str, Any]] = {
    "DEPT_CARDIOLOGY": {
        "qid": "Q10379",
        "fallback_label": "Cardiology",
        "fallback_desc": "branch of medicine dealing with disorders of the heart and blood vessels",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F2",
        "block": "Block B",
        "floor": "Floor 2",
        "room_range": "B-201 to B-210",
        "open_24_7": False,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "2201",
        "age_groups": ["Adult", "Senior"],
    },
    "DEPT_PEDIATRICS": {
        "qid": "Q123028",
        "fallback_label": "Pediatrics",
        "fallback_desc": "branch of medicine that involves the medical care of infants, children, and adolescents",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F2",
        "block": "Block B",
        "floor": "Floor 2",
        "room_range": "B-211 to B-220",
        "open_24_7": False,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "2211",
        "age_groups": ["Infant", "Child", "Adolescent"],
    },
    "DEPT_ORTHOPEDICS": {
        "qid": "Q216888",
        "fallback_label": "Orthopedics",
        "fallback_desc": "branch of surgery concerned with conditions involving the musculoskeletal system",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F1",
        "block": "Block B",
        "floor": "Floor 1",
        "room_range": "B-101 to B-108",
        "open_24_7": False,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "2101",
        "age_groups": ["Child", "Adult", "Senior"],
    },
    "DEPT_NEUROLOGY": {
        "qid": "Q83042",
        "fallback_label": "Neurology",
        "fallback_desc": "medical specialty dealing with disorders of the nervous system",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F3",
        "block": "Block B",
        "floor": "Floor 3",
        "room_range": "B-301 to B-308",
        "open_24_7": False,
        "referral_required": True,
        "accepts_walkin": False,
        "wheelchair_accessible": True,
        "ext": "2301",
        "age_groups": ["Adult", "Senior"],
    },
    "DEPT_ONCOLOGY": {
        "qid": "Q162555",
        "fallback_label": "Oncology",
        "fallback_desc": "branch of medicine that deals with the prevention, diagnosis, and treatment of cancer",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F3",
        "block": "Block B",
        "floor": "Floor 3",
        "room_range": "B-309 to B-318",
        "open_24_7": False,
        "referral_required": True,
        "accepts_walkin": False,
        "wheelchair_accessible": True,
        "ext": "2309",
        "age_groups": ["Adult", "Senior"],
    },
    "DEPT_RADIOLOGY": {
        "qid": "Q77604",
        "fallback_label": "Radiology",
        "fallback_desc": "medical specialty that uses medical imaging to diagnose and treat diseases",
        "class_frame": "DiagnosticDepartment",
        "location_id": "LOC_BLOCK_C_G",
        "block": "Block C",
        "floor": "Ground Floor",
        "room_range": "C-010 to C-024",
        "open_24_7": True,
        "referral_required": True,
        "accepts_walkin": False,
        "wheelchair_accessible": True,
        "ext": "3010",
        "age_groups": ["Infant", "Child", "Adult", "Senior"],
    },
    "DEPT_EMERGENCY": {
        "qid": "Q2861470",
        "fallback_label": "Emergency Medicine",
        "fallback_desc": "medical specialty concerned with care for illnesses or injuries requiring immediate attention",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_A_G",
        "block": "Block A",
        "floor": "Ground Floor",
        "room_range": "A-001 to A-015 (Entrance E1)",
        "open_24_7": True,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "1111",
        "age_groups": ["Infant", "Child", "Adult", "Senior"],
    },
    "DEPT_DERMATOLOGY": {
        "qid": "Q171171",
        "fallback_label": "Dermatology",
        "fallback_desc": "branch of medicine dealing with the skin, nails, hair, and its diseases",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F1",
        "block": "Block B",
        "floor": "Floor 1",
        "room_range": "B-109 to B-114",
        "open_24_7": False,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "2109",
        "age_groups": ["Child", "Adult", "Senior"],
    },
    "DEPT_OPHTHALMOLOGY": {
        "qid": "Q161437",
        "fallback_label": "Ophthalmology",
        "fallback_desc": "branch of medicine and surgery that deals with the diagnosis and treatment of eye disorders",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F1",
        "block": "Block B",
        "floor": "Floor 1",
        "room_range": "B-115 to B-120",
        "open_24_7": False,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "2115",
        "age_groups": ["Child", "Adult", "Senior"],
    },
    "DEPT_ENT": {
        "qid": "Q189553",
        "fallback_label": "Otorhinolaryngology (ENT)",
        "fallback_desc": "surgical subspecialty dealing with conditions of the ear, nose, and throat",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F2",
        "block": "Block B",
        "floor": "Floor 2",
        "room_range": "B-221 to B-226",
        "open_24_7": False,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "2221",
        "age_groups": ["Child", "Adult", "Senior"],
    },
    "DEPT_INTERNAL_MED": {
        "qid": "Q11180",
        "fallback_label": "Internal Medicine",
        "fallback_desc": "medical specialty dealing with the prevention, diagnosis, and treatment of adult diseases",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_B_F1",
        "block": "Block B",
        "floor": "Floor 1",
        "room_range": "B-121 to B-132",
        "open_24_7": False,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "2121",
        "age_groups": ["Adult", "Senior"],
    },
    "DEPT_OBGYN": {
        "qid": "Q1221899",
        "fallback_label": "Obstetrics and Gynaecology",
        "fallback_desc": "medical specialty encompassing pregnancy, childbirth, and female reproductive health",
        "class_frame": "ClinicalDepartment",
        "location_id": "LOC_BLOCK_C_F3",
        "block": "Block C",
        "floor": "Floor 3",
        "room_range": "C-301 to C-315",
        "open_24_7": True,
        "referral_required": False,
        "accepts_walkin": True,
        "wheelchair_accessible": True,
        "ext": "3301",
        "age_groups": ["Adult"],
    },
}

WIKIDATA_SERVICES: Dict[str, Dict[str, Any]] = {
    "SVC_ECG": {
        "qid": "Q79785",
        "fallback_label": "Electrocardiography (ECG)",
        "fallback_desc": "process of recording the electrical activity of the heart over a period of time",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_CARDIOLOGY",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 20,
        "prep_instructions": "Wear a loose two-piece shirt; avoid skin lotions before chest electrode placement.",
    },
    "SVC_ECHO": {
        "qid": "Q216933",
        "fallback_label": "Echocardiography",
        "fallback_desc": "sonogram of the heart using standard ultrasound techniques",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_CARDIOLOGY",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 40,
        "prep_instructions": "Bring prior cardiac reports if available; no fasting required for standard transthoracic echo.",
    },
    "SVC_MRI": {
        "qid": "Q161238",
        "fallback_label": "Magnetic Resonance Imaging (MRI)",
        "fallback_desc": "medical imaging technique using strong magnetic fields and radio waves",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_RADIOLOGY",
        "facility_id": "FAC_IMAGING_SUITE",
        "duration_min": 45,
        "prep_instructions": "Remove all metallic jewelry/watches; complete metal-implant safety screening form at Radiology Desk.",
    },
    "SVC_CT_SCAN": {
        "qid": "Q32566",
        "fallback_label": "Computed Tomography (CT Scan)",
        "fallback_desc": "medical imaging procedure utilizing computer-processed X-ray measurements",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_RADIOLOGY",
        "facility_id": "FAC_IMAGING_SUITE",
        "duration_min": 30,
        "prep_instructions": "Bring clinician requisition slip; confirm contrast-fasting requirement (4 hours) with Radiology Desk.",
    },
    "SVC_ULTRASOUND": {
        "qid": "Q234904",
        "fallback_label": "Medical Ultrasonography (Ultrasound)",
        "fallback_desc": "diagnostic imaging technique based on the application of ultrasound",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_RADIOLOGY",
        "facility_id": "FAC_IMAGING_SUITE",
        "duration_min": 25,
        "prep_instructions": "Check reception desk for abdominal fasting or full-bladder preparation depending on scan type.",
    },
    "SVC_XRAY": {
        "qid": "Q34777",
        "fallback_label": "X-ray Radiography",
        "fallback_desc": "imaging technique using X-rays to view the internal form of an object or body",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_RADIOLOGY",
        "facility_id": "FAC_IMAGING_SUITE",
        "duration_min": 15,
        "prep_instructions": "Bring clinician order slip and inform technologist of any pregnancy prior to imaging.",
    },
    "SVC_VACCINATION": {
        "qid": "Q192995",
        "fallback_label": "Pediatric Vaccination & Immunization",
        "fallback_desc": "administration of antigenic material to stimulate an individual's immune system",
        "class_frame": "TherapeuticService",
        "department_id": "DEPT_PEDIATRICS",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 20,
        "prep_instructions": "Bring child's official immunization booklet and guardian photo ID.",
    },
    "SVC_PHYSIOTHERAPY": {
        "qid": "Q186005",
        "fallback_label": "Physiotherapy & Rehabilitation",
        "fallback_desc": "physical medicine and rehabilitation specialty improving mobility and function",
        "class_frame": "TherapeuticService",
        "department_id": "DEPT_ORTHOPEDICS",
        "facility_id": "FAC_REHAB_CENTER",
        "duration_min": 45,
        "prep_instructions": "Wear comfortable athletic clothing and closed-toe shoes; bring orthopedic notes.",
    },
    "SVC_EEG": {
        "qid": "Q179965",
        "fallback_label": "Electroencephalography (EEG)",
        "fallback_desc": "electrophysiological monitoring method to record electrical activity of the brain",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_NEUROLOGY",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 60,
        "prep_instructions": "Wash hair the night before; avoid hair oils, gels, or sprays prior to scalp sensor placement.",
    },
    "SVC_CHEMOTHERAPY": {
        "qid": "Q974135",
        "fallback_label": "Oncology Infusion & Chemotherapy Daycare",
        "fallback_desc": "scheduled oncology infusion administration supervised by oncology specialists",
        "class_frame": "TherapeuticService",
        "department_id": "DEPT_ONCOLOGY",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 120,
        "prep_instructions": "Bring oncology scheduling slip, recent blood count printout, and companion contact info.",
    },
    "SVC_RADIOTHERAPY": {
        "qid": "Q180507",
        "fallback_label": "Radiation Therapy Scheduling",
        "fallback_desc": "therapy using ionizing radiation as part of oncology care",
        "class_frame": "TherapeuticService",
        "department_id": "DEPT_ONCOLOGY",
        "facility_id": "FAC_IMAGING_SUITE",
        "duration_min": 40,
        "prep_instructions": "Check in at Oncology Radiation Bunker Desk (Block C, Basement B1) 20 minutes early.",
    },
    "SVC_BLOOD_TEST": {
        "qid": "Q886837",
        "fallback_label": "Clinical Blood Panel & Hematology Lab",
        "fallback_desc": "laboratory analysis performed on a blood sample",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_INTERNAL_MED",
        "facility_id": "FAC_CENTRAL_LAB",
        "duration_min": 15,
        "prep_instructions": "Verify with lab reception whether your requisition requires 8–12 hours fasting.",
    },
    "SVC_ENDOSCOPY": {
        "qid": "Q212809",
        "fallback_label": "Diagnostic Endoscopy Scheduling",
        "fallback_desc": "medical procedure looking inside the body using an endoscope",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_INTERNAL_MED",
        "facility_id": "FAC_OPERATING_THEATER",
        "duration_min": 60,
        "prep_instructions": "Strict pre-procedure fasting instructions are provided on your endoscopy scheduling packet; arrange an adult escort.",
    },
    "SVC_EYE_EXAM": {
        "qid": "Q2397848",
        "fallback_label": "Comprehensive Eye & Vision Examination",
        "fallback_desc": "series of tests assessing vision and ability to focus on and discern objects",
        "class_frame": "ConsultationService",
        "department_id": "DEPT_OPHTHALMOLOGY",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 30,
        "prep_instructions": "Bring current prescription glasses or contact lens box; sunglasses advised if pupil dilation is scheduled.",
    },
    "SVC_AUDIOMETRY": {
        "qid": "Q758909",
        "fallback_label": "Audiometry & Hearing Evaluation",
        "fallback_desc": "testing of hearing acuity for variations in sound intensity and pitch",
        "class_frame": "DiagnosticProcedure",
        "department_id": "DEPT_ENT",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 30,
        "prep_instructions": "Avoid loud noise exposure for 12 hours prior to sound-booth audiometry check.",
    },
    "SVC_PRENATAL_CHECK": {
        "qid": "Q1221899",
        "fallback_label": "Prenatal & Maternity Clinic Consultation",
        "fallback_desc": "routine maternity clinic registration and scheduled prenatal checkups",
        "class_frame": "ConsultationService",
        "department_id": "DEPT_OBGYN",
        "facility_id": "FAC_OPD_CLINIC",
        "duration_min": 30,
        "prep_instructions": "Bring maternity registration folder and previous ultrasound printouts.",
    },
}

WIKIDATA_FACILITIES: Dict[str, Dict[str, Any]] = {
    "FAC_EMERGENCY_BAY": {
        "qid": "Q1295316",
        "fallback_label": "Emergency Triage & Trauma Bay",
        "fallback_desc": "medical treatment facility specializing in acute care without prior appointment",
        "class_frame": "CriticalCareUnit",
        "location_id": "LOC_BLOCK_A_G",
        "room": "A-001 (Entrance E1)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "1 companion allowed at triage; subject to clinical clearance",
        "max_visitors_per_bed": 1,
    },
    "FAC_ICU": {
        "qid": "Q5094647",
        "fallback_label": "Intensive Care Unit (ICU)",
        "fallback_desc": "special hospital department providing intensive care medicine",
        "class_frame": "CriticalCareUnit",
        "location_id": "LOC_BLOCK_A_G",
        "room": "A-101 (Block A, Level 1)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "11:00–13:00 and 17:00–19:00 daily",
        "max_visitors_per_bed": 2,
    },
    "FAC_NICU": {
        "qid": "Q2884880",
        "fallback_label": "Neonatal Intensive Care Unit (NICU)",
        "fallback_desc": "intensive care unit specializing in the care of ill or premature newborn infants",
        "class_frame": "CriticalCareUnit",
        "location_id": "LOC_BLOCK_C_F3",
        "room": "C-320 (Block C, Floor 3)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "Parents 24/7 with NICU Wristband; Grandparents 16:00–18:00",
        "max_visitors_per_bed": 2,
    },
    "FAC_OPERATING_THEATER": {
        "qid": "Q1060822",
        "fallback_label": "Surgical Operating Theater Complex",
        "fallback_desc": "facility within a hospital where surgical operations are carried out",
        "class_frame": "CriticalCareUnit",
        "location_id": "LOC_BLOCK_C_F3",
        "room": "C-201 (Block C, Floor 2)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "Restricted sterile zone; family waiting lounge at Room C-205",
        "max_visitors_per_bed": 0,
    },
    "FAC_PHARMACY_247": {
        "qid": "Q13107184",
        "fallback_label": "24/7 Hospital Pharmacy",
        "fallback_desc": "hospital pharmacy dispensing prescribed medications to inpatients and outpatients",
        "class_frame": "SupportFacility",
        "location_id": "LOC_BLOCK_A_G",
        "room": "A-018 (Adjacent to Main Lobby)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "Open 24/7",
        "max_visitors_per_bed": 0,
    },
    "FAC_CENTRAL_LAB": {
        "qid": "Q483242",
        "fallback_label": "Central Medical Laboratory",
        "fallback_desc": "laboratory where clinical pathology tests are carried out on clinical specimens",
        "class_frame": "ImagingAndLabFacility",
        "location_id": "LOC_BLOCK_C_G",
        "room": "C-002 (Block C, Ground Floor)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "Sample Collection 07:00–22:00; Emergency Lab 24/7",
        "max_visitors_per_bed": 0,
    },
    "FAC_IMAGING_SUITE": {
        "qid": "Q77604",
        "fallback_label": "Diagnostic Imaging Suite (MRI/CT/X-Ray)",
        "fallback_desc": "hospital radiology imaging suite housing MRI, CT, ultrasound, and X-ray units",
        "class_frame": "ImagingAndLabFacility",
        "location_id": "LOC_BLOCK_C_G",
        "room": "C-010 (Block C, Ground Floor)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "Scheduled Scans 08:00–20:00; Emergency CT/X-Ray 24/7",
        "max_visitors_per_bed": 0,
    },
    "FAC_OPD_CLINIC": {
        "qid": "Q1774898",
        "fallback_label": "Outpatient Consultation Wing (OPD)",
        "fallback_desc": "part of a hospital designed for the treatment of outpatients",
        "class_frame": "SupportFacility",
        "location_id": "LOC_BLOCK_B_F1",
        "room": "Block B, Floors 1–3",
        "open_24_7": False,
        "wheelchair_accessible": True,
        "visiting_hours": "Monday–Saturday 08:00–17:00",
        "max_visitors_per_bed": 0,
    },
    "FAC_REHAB_CENTER": {
        "qid": "Q1350328",
        "fallback_label": "Physiotherapy & Rehabilitation Center",
        "fallback_desc": "facility dedicated to physical rehabilitation and mobility restoration",
        "class_frame": "SupportFacility",
        "location_id": "LOC_BLOCK_D_G",
        "room": "D-001 (Block D, Ground Floor)",
        "open_24_7": False,
        "wheelchair_accessible": True,
        "visiting_hours": "Monday–Saturday 08:00–18:00",
        "max_visitors_per_bed": 0,
    },
    "FAC_BLOOD_BANK": {
        "qid": "Q886839",
        "fallback_label": "Hospital Blood Bank & Donor Center",
        "fallback_desc": "center where blood gathered from donations is stored and preserved for medical use",
        "class_frame": "SupportFacility",
        "location_id": "LOC_BLOCK_C_G",
        "room": "C-004 (Block C, Ground Floor)",
        "open_24_7": True,
        "wheelchair_accessible": True,
        "visiting_hours": "Cross-Match 24/7; Voluntary Donors 08:00–20:00",
        "max_visitors_per_bed": 0,
    },
}

LOCATIONS: List[Dict[str, Any]] = [
    {"id": "LOC_MAIN_LOBBY", "label": "Main Information Desk & Lobby", "block": "Central", "floor": "Ground Floor", "wheelchair_accessible": True},
    {"id": "LOC_BLOCK_A_G", "label": "Block A — Ground Floor (Emergency & Pharmacy)", "block": "Block A", "floor": "Ground Floor", "wheelchair_accessible": True},
    {"id": "LOC_BLOCK_B_F1", "label": "Block B — Floor 1 (Internal Med, Ortho, Derm, Eye)", "block": "Block B", "floor": "Floor 1", "wheelchair_accessible": True},
    {"id": "LOC_BLOCK_B_F2", "label": "Block B — Floor 2 (Cardiology, Pediatrics, ENT)", "block": "Block B", "floor": "Floor 2", "wheelchair_accessible": True},
    {"id": "LOC_BLOCK_B_F3", "label": "Block B — Floor 3 (Neurology & Oncology)", "block": "Block B", "floor": "Floor 3", "wheelchair_accessible": True},
    {"id": "LOC_BLOCK_C_G", "label": "Block C — Ground Floor (Radiology, Lab, Blood Bank)", "block": "Block C", "floor": "Ground Floor", "wheelchair_accessible": True},
    {"id": "LOC_BLOCK_C_F3", "label": "Block C — Floor 3 (OB-GYN & NICU Wing)", "block": "Block C", "floor": "Floor 3", "wheelchair_accessible": True},
    {"id": "LOC_BLOCK_D_G", "label": "Block D — Ground Floor (Rehabilitation Center)", "block": "Block D", "floor": "Ground Floor", "wheelchair_accessible": True},
]

# Walking distances in meters between hospital locations (for Dijkstra wayfinding)
LOCATION_LINKS: List[Tuple[str, str, str, float]] = [
    ("LOC_MAIN_LOBBY", "ADJACENT_TO", "LOC_BLOCK_A_G", 25.0),
    ("LOC_MAIN_LOBBY", "ADJACENT_TO", "LOC_BLOCK_B_F1", 35.0),
    ("LOC_MAIN_LOBBY", "ADJACENT_TO", "LOC_BLOCK_C_G", 40.0),
    ("LOC_MAIN_LOBBY", "ADJACENT_TO", "LOC_BLOCK_D_G", 55.0),
    ("LOC_BLOCK_B_F1", "CONNECTED_BY_ELEVATOR", "LOC_BLOCK_B_F2", 15.0),
    ("LOC_BLOCK_B_F2", "CONNECTED_BY_ELEVATOR", "LOC_BLOCK_B_F3", 15.0),
    ("LOC_BLOCK_C_G", "CONNECTED_BY_ELEVATOR", "LOC_BLOCK_C_F3", 20.0),
    ("LOC_BLOCK_A_G", "ADJACENT_TO", "LOC_BLOCK_C_G", 30.0),
    ("LOC_BLOCK_C_G", "ADJACENT_TO", "LOC_BLOCK_D_G", 35.0),
]

SPECIALISTS: List[Dict[str, Any]] = [
    {"id": "SPEC_DR_FAROOQ", "name": "Dr. Tariq Farooq", "title": "Senior Consultant Cardiologist", "department_id": "DEPT_CARDIOLOGY", "services": ["SVC_ECG", "SVC_ECHO"], "room": "B-202", "languages": ["English", "Urdu"], "experience_years": 18},
    {"id": "SPEC_DR_SANA", "name": "Dr. Sana Qureshi", "title": "Interventional Cardiologist", "department_id": "DEPT_CARDIOLOGY", "services": ["SVC_ECG", "SVC_ECHO"], "room": "B-205", "languages": ["English", "Urdu", "Arabic"], "experience_years": 12},
    {"id": "SPEC_DR_AMNA", "name": "Dr. Amna Malik", "title": "Consultant Pediatrician", "department_id": "DEPT_PEDIATRICS", "services": ["SVC_VACCINATION"], "room": "B-212", "languages": ["English", "Urdu", "Punjabi"], "experience_years": 14},
    {"id": "SPEC_DR_BILAL", "name": "Dr. Bilal Siddiqui", "title": "Pediatric Specialist", "department_id": "DEPT_PEDIATRICS", "services": ["SVC_VACCINATION"], "room": "B-215", "languages": ["English", "Urdu"], "experience_years": 9},
    {"id": "SPEC_DR_KAMRAN", "name": "Dr. Kamran Haider", "title": "Consultant Orthopedic Surgeon", "department_id": "DEPT_ORTHOPEDICS", "services": ["SVC_PHYSIOTHERAPY", "SVC_XRAY"], "room": "B-102", "languages": ["English", "Urdu"], "experience_years": 16},
    {"id": "SPEC_DR_HINA", "name": "Dr. Hina Nawaz", "title": "Senior Neurologist", "department_id": "DEPT_NEUROLOGY", "services": ["SVC_EEG", "SVC_MRI"], "room": "B-302", "languages": ["English", "Urdu"], "experience_years": 15},
    {"id": "SPEC_DR_ZAFAR", "name": "Dr. Zafar Iqbal", "title": "Medical Oncologist", "department_id": "DEPT_ONCOLOGY", "services": ["SVC_CHEMOTHERAPY", "SVC_RADIOTHERAPY"], "room": "B-310", "languages": ["English", "Urdu"], "experience_years": 19},
    {"id": "SPEC_DR_NADIA", "name": "Dr. Nadia Rehman", "title": "Chief Radiologist", "department_id": "DEPT_RADIOLOGY", "services": ["SVC_MRI", "SVC_CT_SCAN", "SVC_ULTRASOUND", "SVC_XRAY"], "room": "C-012", "languages": ["English", "Urdu"], "experience_years": 13},
    {"id": "SPEC_DR_OMAR", "name": "Dr. Omar Rasheed", "title": "Emergency Medicine Lead", "department_id": "DEPT_EMERGENCY", "services": ["SVC_ECG", "SVC_XRAY"], "room": "A-002", "languages": ["English", "Urdu", "Arabic"], "experience_years": 11},
    {"id": "SPEC_DR_MEHWISH", "name": "Dr. Mehwish Tariq", "title": "Consultant Dermatologist", "department_id": "DEPT_DERMATOLOGY", "services": [], "room": "B-110", "languages": ["English", "Urdu"], "experience_years": 10},
    {"id": "SPEC_DR_SALMAN", "name": "Dr. Salman Ashraf", "title": "Consultant Ophthalmologist", "department_id": "DEPT_OPHTHALMOLOGY", "services": ["SVC_EYE_EXAM"], "room": "B-116", "languages": ["English", "Urdu"], "experience_years": 14},
    {"id": "SPEC_DR_FAISAL", "name": "Dr. Faisal Mehmood", "title": "ENT Specialist", "department_id": "DEPT_ENT", "services": ["SVC_AUDIOMETRY"], "room": "B-222", "languages": ["English", "Urdu", "Pashto"], "experience_years": 12},
    {"id": "SPEC_DR_IMRAN", "name": "Dr. Imran Javed", "title": "Consultant Internal Medicine", "department_id": "DEPT_INTERNAL_MED", "services": ["SVC_BLOOD_TEST", "SVC_ENDOSCOPY"], "room": "B-122", "languages": ["English", "Urdu"], "experience_years": 17},
    {"id": "SPEC_DR_AYESHA", "name": "Dr. Ayesha Khan", "title": "Senior OB-GYN Consultant", "department_id": "DEPT_OBGYN", "services": ["SVC_PRENATAL_CHECK", "SVC_ULTRASOUND"], "room": "C-302", "languages": ["English", "Urdu", "Arabic"], "experience_years": 16},
    {"id": "SPEC_DR_SAAD", "name": "Dr. Saadullah Baig", "title": "Physical Medicine & Rehab Specialist", "department_id": "DEPT_ORTHOPEDICS", "services": ["SVC_PHYSIOTHERAPY"], "room": "D-003", "languages": ["English", "Urdu"], "experience_years": 8},
    {"id": "SPEC_DR_RABIA", "name": "Dr. Rabia Shah", "title": "General Physician (Internal Med)", "department_id": "DEPT_INTERNAL_MED", "services": ["SVC_BLOOD_TEST"], "room": "B-126", "languages": ["English", "Urdu", "Sindhi"], "experience_years": 7},
]

# Appointment Slots (note: Dr. Tariq Farooq has BOOKED Monday slots so Rule R16 can demonstrate fallback to Dr. Sana Qureshi!)
APPOINTMENT_SLOTS: List[Dict[str, Any]] = [
    {"id": "SLOT_01", "specialist_id": "SPEC_DR_FAROOQ", "day": "Monday", "time": "09:00-10:00", "status": "BOOKED", "fee_pkr": 3000},
    {"id": "SLOT_02", "specialist_id": "SPEC_DR_FAROOQ", "day": "Wednesday", "time": "10:00-11:30", "status": "AVAILABLE", "fee_pkr": 3000},
    {"id": "SLOT_03", "specialist_id": "SPEC_DR_SANA", "day": "Monday", "time": "10:30-12:00", "status": "AVAILABLE", "fee_pkr": 2800},
    {"id": "SLOT_04", "specialist_id": "SPEC_DR_SANA", "day": "Thursday", "time": "14:00-16:00", "status": "LIMITED", "fee_pkr": 2800},
    {"id": "SLOT_05", "specialist_id": "SPEC_DR_AMNA", "day": "Monday", "time": "09:00-12:00", "status": "AVAILABLE", "fee_pkr": 2000},
    {"id": "SLOT_06", "specialist_id": "SPEC_DR_AMNA", "day": "Wednesday", "time": "09:00-12:00", "status": "AVAILABLE", "fee_pkr": 2000},
    {"id": "SLOT_07", "specialist_id": "SPEC_DR_BILAL", "day": "Tuesday", "time": "11:00-14:00", "status": "AVAILABLE", "fee_pkr": 1800},
    {"id": "SLOT_08", "specialist_id": "SPEC_DR_BILAL", "day": "Saturday", "time": "09:00-13:00", "status": "LIMITED", "fee_pkr": 1800},
    {"id": "SLOT_09", "specialist_id": "SPEC_DR_KAMRAN", "day": "Monday", "time": "11:00-13:00", "status": "AVAILABLE", "fee_pkr": 2500},
    {"id": "SLOT_10", "specialist_id": "SPEC_DR_KAMRAN", "day": "Thursday", "time": "10:00-12:00", "status": "LIMITED", "fee_pkr": 2500},
    {"id": "SLOT_11", "specialist_id": "SPEC_DR_HINA", "day": "Tuesday", "time": "09:30-11:30", "status": "AVAILABLE", "fee_pkr": 3200},
    {"id": "SLOT_12", "specialist_id": "SPEC_DR_HINA", "day": "Friday", "time": "10:00-12:00", "status": "LIMITED", "fee_pkr": 3200},
    {"id": "SLOT_13", "specialist_id": "SPEC_DR_ZAFAR", "day": "Wednesday", "time": "11:00-13:30", "status": "LIMITED", "fee_pkr": 3500},
    {"id": "SLOT_14", "specialist_id": "SPEC_DR_ZAFAR", "day": "Friday", "time": "14:00-16:00", "status": "AVAILABLE", "fee_pkr": 3500},
    {"id": "SLOT_15", "specialist_id": "SPEC_DR_NADIA", "day": "Monday", "time": "08:30-12:30", "status": "AVAILABLE", "fee_pkr": 2200},
    {"id": "SLOT_16", "specialist_id": "SPEC_DR_NADIA", "day": "Tuesday", "time": "14:00-17:00", "status": "AVAILABLE", "fee_pkr": 2200},
    {"id": "SLOT_17", "specialist_id": "SPEC_DR_NADIA", "day": "Thursday", "time": "09:00-13:00", "status": "LIMITED", "fee_pkr": 2200},
    {"id": "SLOT_18", "specialist_id": "SPEC_DR_OMAR", "day": "Daily (24/7)", "time": "00:00-23:59", "status": "AVAILABLE", "fee_pkr": 1500},
    {"id": "SLOT_19", "specialist_id": "SPEC_DR_MEHWISH", "day": "Tuesday", "time": "10:00-13:00", "status": "AVAILABLE", "fee_pkr": 2000},
    {"id": "SLOT_20", "specialist_id": "SPEC_DR_SALMAN", "day": "Wednesday", "time": "09:30-12:30", "status": "AVAILABLE", "fee_pkr": 2200},
    {"id": "SLOT_21", "specialist_id": "SPEC_DR_FAISAL", "day": "Thursday", "time": "11:00-14:00", "status": "AVAILABLE", "fee_pkr": 2000},
    {"id": "SLOT_22", "specialist_id": "SPEC_DR_IMRAN", "day": "Monday", "time": "09:00-13:00", "status": "AVAILABLE", "fee_pkr": 1800},
    {"id": "SLOT_23", "specialist_id": "SPEC_DR_IMRAN", "day": "Friday", "time": "09:00-12:00", "status": "AVAILABLE", "fee_pkr": 1800},
    {"id": "SLOT_24", "specialist_id": "SPEC_DR_AYESHA", "day": "Monday", "time": "10:00-13:00", "status": "AVAILABLE", "fee_pkr": 2500},
    {"id": "SLOT_25", "specialist_id": "SPEC_DR_AYESHA", "day": "Thursday", "time": "10:00-13:00", "status": "LIMITED", "fee_pkr": 2500},
    {"id": "SLOT_26", "specialist_id": "SPEC_DR_SAAD", "day": "Tuesday", "time": "09:00-13:00", "status": "AVAILABLE", "fee_pkr": 1600},
    {"id": "SLOT_27", "specialist_id": "SPEC_DR_RABIA", "day": "Wednesday", "time": "14:00-17:00", "status": "AVAILABLE", "fee_pkr": 1500},
]

INSURANCE_PANELS: List[Dict[str, Any]] = [
    {"id": "INS_STATE_LIFE", "name": "State Life Health Insurance", "tier": "Panel-A"},
    {"id": "INS_EFU_HEALTH", "name": "EFU Health Care", "tier": "Panel-A"},
    {"id": "INS_JUBILEE_HEALTH", "name": "Jubilee Life Health Panel", "tier": "Panel-A"},
    {"id": "INS_SEHAT_CARD", "name": "Sehat Sahulat Program Card", "tier": "Public-Panel"},
]

# Cross-department collaborations & support facility referrals
DEPT_SUPPORT_LINKS: List[Tuple[str, str, str]] = [
    ("DEPT_CARDIOLOGY", "REFERS_TO_SUPPORT", "FAC_CENTRAL_LAB"),
    ("DEPT_CARDIOLOGY", "REFERS_TO_SUPPORT", "FAC_PHARMACY_247"),
    ("DEPT_CARDIOLOGY", "COLLABORATES_WITH", "DEPT_RADIOLOGY"),
    ("DEPT_PEDIATRICS", "REFERS_TO_SUPPORT", "FAC_PHARMACY_247"),
    ("DEPT_PEDIATRICS", "REFERS_TO_SUPPORT", "FAC_NICU"),
    ("DEPT_ORTHOPEDICS", "REFERS_TO_SUPPORT", "FAC_REHAB_CENTER"),
    ("DEPT_ORTHOPEDICS", "COLLABORATES_WITH", "DEPT_RADIOLOGY"),
    ("DEPT_NEUROLOGY", "COLLABORATES_WITH", "DEPT_RADIOLOGY"),
    ("DEPT_NEUROLOGY", "REFERS_TO_SUPPORT", "FAC_REHAB_CENTER"),
    ("DEPT_ONCOLOGY", "REFERS_TO_SUPPORT", "FAC_CENTRAL_LAB"),
    ("DEPT_ONCOLOGY", "REFERS_TO_SUPPORT", "FAC_BLOOD_BANK"),
    ("DEPT_ONCOLOGY", "COLLABORATES_WITH", "DEPT_RADIOLOGY"),
    ("DEPT_INTERNAL_MED", "REFERS_TO_SUPPORT", "FAC_CENTRAL_LAB"),
    ("DEPT_INTERNAL_MED", "REFERS_TO_SUPPORT", "FAC_PHARMACY_247"),
    ("DEPT_OBGYN", "REFERS_TO_SUPPORT", "FAC_NICU"),
    ("DEPT_OBGYN", "REFERS_TO_SUPPORT", "FAC_CENTRAL_LAB"),
    ("DEPT_EMERGENCY", "REFERS_TO_SUPPORT", "FAC_ICU"),
    ("DEPT_EMERGENCY", "REFERS_TO_SUPPORT", "FAC_BLOOD_BANK"),
    ("DEPT_EMERGENCY", "REFERS_TO_SUPPORT", "FAC_IMAGING_SUITE"),
    ("DEPT_EMERGENCY", "REFERS_TO_SUPPORT", "FAC_PHARMACY_247"),
]


def fetch_wikidata_labels(qids: List[str], log_lines: List[str]) -> Tuple[Dict[str, Dict[str, str]], bool]:
    """
    Query Wikidata Query Service (https://query.wikidata.org/sparql) for English
    labels and descriptions of the provided QIDs. Gracefully falls back if offline.
    """
    unique_qids = sorted(set(qids))
    values_clause = " ".join(f"wd:{q}" for q in unique_qids)
    sparql = f"""
    SELECT ?item ?itemLabel ?itemDescription WHERE {{
      VALUES ?item {{ {values_clause} }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    """
    if requests is None:
        log_lines.append("[WARN] 'requests' library unavailable; using curated Wikidata QID snapshot.")
        return {}, False

    try:
        log_lines.append(f"[INFO] Sending live SPARQL query for {len(unique_qids)} QIDs to {WIKIDATA_SPARQL_ENDPOINT}...")
        resp = requests.get(
            WIKIDATA_SPARQL_ENDPOINT,
            params={"query": sparql, "format": "json"},
            headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        bindings = payload.get("results", {}).get("bindings", [])
        fetched: Dict[str, Dict[str, str]] = {}
        for row in bindings:
            uri = row.get("item", {}).get("value", "")
            qid = uri.rsplit("/", 1)[-1]
            label = row.get("itemLabel", {}).get("value", "")
            desc = row.get("itemDescription", {}).get("value", "")
            fetched[qid] = {"uri": uri, "label": label, "description": desc}
        log_lines.append(f"[OK] Live Wikidata Query Service returned {len(fetched)} resolved entities.")
        return fetched, True
    except Exception as exc:
        log_lines.append(f"[WARN] Live Wikidata endpoint unreachable ({exc}); falling back to verified Wikidata QID snapshot.")
        return {}, False


def clean_text(text: str) -> str:
    return " ".join(text.strip().split())


def build_dataset() -> Dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    log_lines: List[str] = [
        "=" * 78,
        "KRR-A02: Hospital Service Knowledge Base — Dataset Preparation Log",
        f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Source Endpoint: {WIKIDATA_SPARQL_ENDPOINT}",
        "=" * 78,
    ]

    all_qids = (
        [v["qid"] for v in WIKIDATA_SPECIALTIES.values()]
        + [v["qid"] for v in WIKIDATA_SERVICES.values()]
        + [v["qid"] for v in WIKIDATA_FACILITIES.values()]
    )
    wd_live, is_live = fetch_wikidata_labels(all_qids, log_lines)

    # Save raw Wikidata capture
    raw_path = DATA_DIR / "raw_wikidata_healthcare.json"
    raw_record = {
        "endpoint": WIKIDATA_SPARQL_ENDPOINT,
        "live_fetch_succeeded": is_live,
        "queried_qid_count": len(set(all_qids)),
        "resolved_count": len(wd_live),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "entities": wd_live,
    }
    raw_path.write_text(json.dumps(raw_record, indent=2, ensure_ascii=False), encoding="utf-8")
    log_lines.append(f"[OK] Saved raw Wikidata response to {raw_path.relative_to(PROJECT_ROOT)}")

    entities: List[Dict[str, Any]] = []
    relationships: List[Dict[str, Any]] = []

    # 1. Process Departments
    departments_out: List[Dict[str, Any]] = []
    for dept_id, meta in WIKIDATA_SPECIALTIES.items():
        wd = wd_live.get(meta["qid"], {})
        label = clean_text(meta["fallback_label"])
        wd_label = clean_text(wd.get("label", meta["fallback_label"]))
        desc = clean_text(wd.get("description") or meta["fallback_desc"])
        entry = {
            "id": dept_id,
            "name": label,
            "wikidata_label": wd_label,
            "entity_type": "Department",
            "class_frame": meta["class_frame"],
            "wikidata_qid": meta["qid"],
            "wikidata_uri": f"http://www.wikidata.org/entity/{meta['qid']}",
            "description": desc,
            "location_id": meta["location_id"],
            "block": meta["block"],
            "floor": meta["floor"],
            "room_range": meta["room_range"],
            "open_24_7": meta["open_24_7"],
            "referral_required": meta["referral_required"],
            "accepts_walkin": meta["accepts_walkin"],
            "wheelchair_accessible": meta["wheelchair_accessible"],
            "extension": meta["ext"],
            "age_groups": meta["age_groups"],
        }
        departments_out.append(entry)
        entities.append(
            {
                "entity_id": dept_id,
                "label": label,
                "entity_type": "Department",
                "class_frame": meta["class_frame"],
                "wikidata_qid": meta["qid"],
                "key_attributes": f"{meta['block']}, {meta['floor']}; 24/7={meta['open_24_7']}; referral={meta['referral_required']}; walkin={meta['accepts_walkin']}",
                "description": desc,
            }
        )
        relationships.append({"subject": dept_id, "predicate": "LOCATED_IN", "object": meta["location_id"], "weight": 1.0, "source": "hospital_registry"})
        for ins in INSURANCE_PANELS:
            relationships.append({"subject": dept_id, "predicate": "ACCEPTS_INSURANCE", "object": ins["id"], "weight": 1.0, "source": "hospital_registry"})

    # 2. Process Services
    services_out: List[Dict[str, Any]] = []
    for svc_id, meta in WIKIDATA_SERVICES.items():
        wd = wd_live.get(meta["qid"], {})
        label = clean_text(meta["fallback_label"])
        wd_label = clean_text(wd.get("label", meta["fallback_label"]))
        desc = clean_text(wd.get("description") or meta["fallback_desc"])
        entry = {
            "id": svc_id,
            "name": label,
            "wikidata_label": wd_label,
            "entity_type": "HealthcareService",
            "class_frame": meta["class_frame"],
            "wikidata_qid": meta["qid"],
            "wikidata_uri": f"http://www.wikidata.org/entity/{meta['qid']}",
            "description": desc,
            "department_id": meta["department_id"],
            "facility_id": meta["facility_id"],
            "duration_min": meta["duration_min"],
            "prep_instructions": meta["prep_instructions"],
        }
        services_out.append(entry)
        entities.append(
            {
                "entity_id": svc_id,
                "label": label,
                "entity_type": "HealthcareService",
                "class_frame": meta["class_frame"],
                "wikidata_qid": meta["qid"],
                "key_attributes": f"dept={meta['department_id']}; facility={meta['facility_id']}; duration={meta['duration_min']}m",
                "description": desc,
            }
        )
        relationships.append({"subject": meta["department_id"], "predicate": "OFFERS_SERVICE", "object": svc_id, "weight": 1.0, "source": "wikidata+registry"})
        relationships.append({"subject": svc_id, "predicate": "USES_FACILITY", "object": meta["facility_id"], "weight": 1.0, "source": "hospital_registry"})

    # 3. Process Facilities
    facilities_out: List[Dict[str, Any]] = []
    for fac_id, meta in WIKIDATA_FACILITIES.items():
        wd = wd_live.get(meta["qid"], {})
        label = clean_text(meta["fallback_label"])
        wd_label = clean_text(wd.get("label", meta["fallback_label"]))
        desc = clean_text(wd.get("description") or meta["fallback_desc"])
        entry = {
            "id": fac_id,
            "name": label,
            "wikidata_label": wd_label,
            "entity_type": "HospitalFacility",
            "class_frame": meta["class_frame"],
            "wikidata_qid": meta["qid"],
            "wikidata_uri": f"http://www.wikidata.org/entity/{meta['qid']}",
            "description": desc,
            "location_id": meta["location_id"],
            "room": meta["room"],
            "open_24_7": meta["open_24_7"],
            "wheelchair_accessible": meta["wheelchair_accessible"],
            "visiting_hours": meta["visiting_hours"],
            "max_visitors_per_bed": meta["max_visitors_per_bed"],
        }
        facilities_out.append(entry)
        entities.append(
            {
                "entity_id": fac_id,
                "label": label,
                "entity_type": "HospitalFacility",
                "class_frame": meta["class_frame"],
                "wikidata_qid": meta["qid"],
                "key_attributes": f"room={meta['room']}; 24/7={meta['open_24_7']}; visiting={meta['visiting_hours']}",
                "description": desc,
            }
        )
        relationships.append({"subject": fac_id, "predicate": "LOCATED_IN", "object": meta["location_id"], "weight": 1.0, "source": "hospital_registry"})

    # 4. Process Locations
    for loc in LOCATIONS:
        entities.append(
            {
                "entity_id": loc["id"],
                "label": loc["label"],
                "entity_type": "HospitalLocation",
                "class_frame": "HospitalLocation",
                "wikidata_qid": "Q16917",
                "key_attributes": f"{loc['block']}, {loc['floor']}; wheelchair={loc['wheelchair_accessible']}",
                "description": f"Hospital wayfinding hub at {loc['block']}, {loc['floor']}",
            }
        )
    for src, rel, dst, dist in LOCATION_LINKS:
        relationships.append({"subject": src, "predicate": rel, "object": dst, "weight": dist, "source": "hospital_floorplan"})

    # 5. Process Specialists
    for spec in SPECIALISTS:
        entities.append(
            {
                "entity_id": spec["id"],
                "label": spec["name"],
                "entity_type": "MedicalSpecialist",
                "class_frame": "MedicalSpecialist",
                "wikidata_qid": "Q39631",
                "key_attributes": f"{spec['title']}; dept={spec['department_id']}; room={spec['room']}; langs={'/'.join(spec['languages'])}",
                "description": f"{spec['title']} ({spec['experience_years']} yrs experience)",
            }
        )
        relationships.append({"subject": spec["id"], "predicate": "BELONGS_TO_DEPT", "object": spec["department_id"], "weight": 1.0, "source": "hospital_registry"})
        for svc_id in spec["services"]:
            relationships.append({"subject": svc_id, "predicate": "PERFORMED_BY", "object": spec["id"], "weight": 1.0, "source": "hospital_registry"})

    # 6. Process Appointment Slots
    for slot in APPOINTMENT_SLOTS:
        entities.append(
            {
                "entity_id": slot["id"],
                "label": f"{slot['day']} {slot['time']} ({slot['status']})",
                "entity_type": "AppointmentSlot",
                "class_frame": "AppointmentSlot",
                "wikidata_qid": "",
                "key_attributes": f"specialist={slot['specialist_id']}; status={slot['status']}; fee=PKR {slot['fee_pkr']}",
                "description": f"Appointment window for {slot['specialist_id']} on {slot['day']} ({slot['time']})",
            }
        )
        relationships.append({"subject": slot["specialist_id"], "predicate": "HAS_APPOINTMENT_SLOT", "object": slot["id"], "weight": 1.0, "source": "hospital_schedule"})

    # 7. Process Insurance Panels
    for ins in INSURANCE_PANELS:
        entities.append(
            {
                "entity_id": ins["id"],
                "label": ins["name"],
                "entity_type": "InsurancePanel",
                "class_frame": "InsurancePanel",
                "wikidata_qid": "Q334660",
                "key_attributes": f"tier={ins['tier']}",
                "description": f"Approved hospital panel insurer ({ins['tier']})",
            }
        )

    # 8. Cross-department & support relationships
    for s, p, o in DEPT_SUPPORT_LINKS:
        relationships.append({"subject": s, "predicate": p, "object": o, "weight": 1.0, "source": "hospital_workflow"})

    # Deduplicate relationships
    seen_rel = set()
    clean_rels: List[Dict[str, Any]] = []
    for r in relationships:
        key = (r["subject"], r["predicate"], r["object"])
        if key not in seen_rel:
            seen_rel.add(key)
            clean_rels.append(r)

    prepared = {
        "metadata": {
            "project_code": "KRR-A02",
            "project_title": "Hospital Service Knowledge Base",
            "wikidata_endpoint": WIKIDATA_SPARQL_ENDPOINT,
            "live_wikidata_fetch": is_live,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "counts": {
                "departments": len(departments_out),
                "services": len(services_out),
                "facilities": len(facilities_out),
                "locations": len(LOCATIONS),
                "specialists": len(SPECIALISTS),
                "appointment_slots": len(APPOINTMENT_SLOTS),
                "insurance_panels": len(INSURANCE_PANELS),
                "total_entities": len(entities),
                "total_relationships": len(clean_rels),
            },
        },
        "departments": departments_out,
        "services": services_out,
        "facilities": facilities_out,
        "locations": LOCATIONS,
        "location_links": [
            {"source": s, "relation": r, "target": t, "distance_m": d}
            for s, r, t, d in LOCATION_LINKS
        ],
        "specialists": SPECIALISTS,
        "appointment_slots": APPOINTMENT_SLOTS,
        "insurance_panels": INSURANCE_PANELS,
        "dept_support_links": [
            {"source": s, "relation": r, "target": t} for s, r, t in DEPT_SUPPORT_LINKS
        ],
    }

    # Write unified prepared JSON
    json_path = DATA_DIR / "hospital_kb_prepared.json"
    json_path.write_text(json.dumps(prepared, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write CSV tables (both in data/ and outputs/tables/)
    entity_fields = ["entity_id", "label", "entity_type", "class_frame", "wikidata_qid", "key_attributes", "description"]
    for out_csv in (DATA_DIR / "hospital_entities.csv", TABLES_DIR / "entity_table.csv"):
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=entity_fields)
            writer.writeheader()
            writer.writerows(entities)

    rel_fields = ["subject", "predicate", "object", "weight", "source"]
    for out_csv in (DATA_DIR / "hospital_relationships.csv", TABLES_DIR / "relationship_table.csv"):
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=rel_fields)
            writer.writeheader()
            writer.writerows(clean_rels)

    log_lines.extend(
        [
            "-" * 78,
            f"[SUMMARY] Departments       : {len(departments_out)}",
            f"[SUMMARY] Services          : {len(services_out)}",
            f"[SUMMARY] Facilities        : {len(facilities_out)}",
            f"[SUMMARY] Locations         : {len(LOCATIONS)}",
            f"[SUMMARY] Specialists       : {len(SPECIALISTS)}",
            f"[SUMMARY] Appointment Slots : {len(APPOINTMENT_SLOTS)}",
            f"[SUMMARY] Insurance Panels  : {len(INSURANCE_PANELS)}",
            f"[SUMMARY] Total Entities    : {len(entities)}",
            f"[SUMMARY] Total Relations   : {len(clean_rels)}",
            f"[OK] Wrote {json_path.relative_to(PROJECT_ROOT)}",
            f"[OK] Wrote data/hospital_entities.csv & outputs/tables/entity_table.csv",
            f"[OK] Wrote data/hospital_relationships.csv & outputs/tables/relationship_table.csv",
            "=" * 78,
        ]
    )

    log_path = LOGS_DIR / "dataset_preparation_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))
    return prepared


if __name__ == "__main__":
    build_dataset()
