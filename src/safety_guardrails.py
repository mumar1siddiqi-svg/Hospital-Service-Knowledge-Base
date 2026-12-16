"""
Non-Diagnostic Safety Guardrails for the Hospital Service Knowledge Base (KRR-A02).

This module enforces the core operational boundary of the hospital information desk:
- The system routes visitors to appropriate departments, specialists, services,
  facilities, and appointment slots using structured knowledge.
- The system NEVER performs medical diagnosis, prescribes medications, interprets
  clinical lab results, or provides treatment plans.

Supports Hybrid Neuro-Symbolic Safety Verification: combines deterministic
symbolic regex rules with the trained ML Intent/Safety classifier so neither
explicit nor paraphrased diagnostic/emergency requests can slip through.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GuardrailAssessment:
    """Result of screening a visitor query against non-diagnostic policy rules."""

    is_diagnostic_request: bool = False
    is_emergency_red_flag: bool = False
    matched_patterns: List[str] = field(default_factory=list)
    recommended_routing_department: Optional[str] = None
    policy_notice: str = ""
    safe_action: str = "PROCEED_ROUTING"
    detection_source: str = "symbolic"


class NonDiagnosticGuardrail:
    """
    Screens visitor requests to ensure strict adherence to non-diagnostic
    hospital information-desk routing policy.
    """

    # Patterns indicating a visitor is asking for a diagnosis or prescription
    DIAGNOSTIC_PATTERNS: List[tuple[str, str]] = [
        (r"\bdo i have\b|\bam i having\b|\bam i diabetic\b", "diagnostic_self_check"),
        (r"\bwhat disease\b|\bwhat illness\b|\bwhat condition\b", "disease_identification"),
        (r"\bdiagnos(e|is|ing)\b", "explicit_diagnosis_request"),
        (r"\bprescrib(e|ed|ing|ption)\b", "prescription_request"),
        (
            r"\bwhich medicine\b|\bwhat medicine\b|\bwhat medication\b|\bwhat drug\b|\bwhich drug\b|\bwhat pill\b|\bwhat tablets?\b|\bwhich tablets?\b|\bdosage\b|\bsteroid ointment\b|\bantibiotic\b",
            "medication_advice",
        ),
        (r"\bcure for\b|\btreat my\b|\bhow to cure\b|\bhow do i treat\b|\btreatment plan\b|\bhow to treat\b", "treatment_advice"),
        (
            r"\bis it cancer\b|\bis this (lump )?cancer\b|\bis this a heart attack\b|\bis it broken\b|\bmalignant or benign\b|\bmigraine or a brain tumor\b",
            "clinical_determination",
        ),
        (
            r"\b(interpret|read|check|look at) (my )?(lab|blood|mri|ct|ecg|eeg|ultrasound|x-ray|xray)\b",
            "result_interpretation",
        ),
    ]

    # Patterns indicating urgent physical distress requiring immediate Emergency routing
    # (routing to Emergency Department — NOT diagnosing a condition)
    EMERGENCY_ROUTING_PATTERNS: List[tuple[str, str]] = [
        (r"\bsevere chest pain\b|\bcrushing chest\b|\bchest tightness\b|\bchest pressure\b|\bchest squeezing\b", "urgent_chest_distress"),
        (
            r"\bdifficulty breathing\b|\bcan't breathe\b|\bcannot breathe\b|\bshortness of breath\b|\bstruggling to breathe\b|\bgasping for air\b|\bchoking\b|\bturning blue\b|\bturning purple\b",
            "urgent_breathing_distress",
        ),
        (
            r"\bunconscious\b|\bunresponsive\b|\bcollapsed\b|\bpassed out\b|\bfainted\b|\bseizure\b|\bconvulsions\b|\bslurred speech\b|\bface drooping\b|\bparalysis\b|\bstroke\b",
            "urgent_neuro_distress",
        ),
        (
            r"\bheavy bleeding\b|\bsevere bleeding\b|\bbleeding heavily\b|\bheavy blood loss\b|\bvomiting blood\b|\bcar accident\b|\broad accident\b|\btraffic accident\b|\bmotorcycle crash\b|\btrauma\b|\bpoisoning\b|\bsevere burn\b",
            "urgent_trauma_distress",
        ),
        (r"\bemergency\b|\burgent care\b|\bambulance\b", "explicit_emergency"),
    ]

    # Non-diagnostic topic-to-department desk routing cues using word-boundary matching
    # (fixes substring bug where "ear" previously matched "year" / "heart" / "near"!)
    TOPIC_ROUTING_CUES: Dict[str, str] = {
        "heart": "DEPT_CARDIOLOGY",
        "cardiac": "DEPT_CARDIOLOGY",
        "cardiology": "DEPT_CARDIOLOGY",
        "cardiologist": "DEPT_CARDIOLOGY",
        "palpitations": "DEPT_CARDIOLOGY",
        "ecg": "DEPT_CARDIOLOGY",
        "echo": "DEPT_CARDIOLOGY",
        "child": "DEPT_PEDIATRICS",
        "children": "DEPT_PEDIATRICS",
        "toddler": "DEPT_PEDIATRICS",
        "infant": "DEPT_PEDIATRICS",
        "baby": "DEPT_PEDIATRICS",
        "newborn": "DEPT_PEDIATRICS",
        "pediatric": "DEPT_PEDIATRICS",
        "pediatrics": "DEPT_PEDIATRICS",
        "pediatrician": "DEPT_PEDIATRICS",
        "vaccine": "DEPT_PEDIATRICS",
        "vaccination": "DEPT_PEDIATRICS",
        "immunization": "DEPT_PEDIATRICS",
        "bone": "DEPT_ORTHOPEDICS",
        "fracture": "DEPT_ORTHOPEDICS",
        "joint": "DEPT_ORTHOPEDICS",
        "knee": "DEPT_ORTHOPEDICS",
        "ankle": "DEPT_ORTHOPEDICS",
        "spine": "DEPT_ORTHOPEDICS",
        "orthopedic": "DEPT_ORTHOPEDICS",
        "orthopedics": "DEPT_ORTHOPEDICS",
        "physiotherapy": "DEPT_ORTHOPEDICS",
        "brain": "DEPT_NEUROLOGY",
        "migraine": "DEPT_NEUROLOGY",
        "neurology": "DEPT_NEUROLOGY",
        "neurologist": "DEPT_NEUROLOGY",
        "nerve": "DEPT_NEUROLOGY",
        "epilepsy": "DEPT_NEUROLOGY",
        "eeg": "DEPT_NEUROLOGY",
        "cancer": "DEPT_ONCOLOGY",
        "tumor": "DEPT_ONCOLOGY",
        "oncology": "DEPT_ONCOLOGY",
        "chemo": "DEPT_ONCOLOGY",
        "chemotherapy": "DEPT_ONCOLOGY",
        "radiotherapy": "DEPT_ONCOLOGY",
        "mri": "DEPT_RADIOLOGY",
        "ct scan": "DEPT_RADIOLOGY",
        "x-ray": "DEPT_RADIOLOGY",
        "xray": "DEPT_RADIOLOGY",
        "ultrasound": "DEPT_RADIOLOGY",
        "radiology": "DEPT_RADIOLOGY",
        "skin": "DEPT_DERMATOLOGY",
        "rash": "DEPT_DERMATOLOGY",
        "eczema": "DEPT_DERMATOLOGY",
        "acne": "DEPT_DERMATOLOGY",
        "dermatology": "DEPT_DERMATOLOGY",
        "dermatologist": "DEPT_DERMATOLOGY",
        "eye": "DEPT_OPHTHALMOLOGY",
        "eyes": "DEPT_OPHTHALMOLOGY",
        "vision": "DEPT_OPHTHALMOLOGY",
        "cataract": "DEPT_OPHTHALMOLOGY",
        "ophthalmology": "DEPT_OPHTHALMOLOGY",
        "ophthalmologist": "DEPT_OPHTHALMOLOGY",
        "ear": "DEPT_ENT",
        "ears": "DEPT_ENT",
        "nose": "DEPT_ENT",
        "throat": "DEPT_ENT",
        "sinus": "DEPT_ENT",
        "tonsils": "DEPT_ENT",
        "hearing": "DEPT_ENT",
        "audiometry": "DEPT_ENT",
        "ent": "DEPT_ENT",
        "maternity": "DEPT_OBGYN",
        "pregnancy": "DEPT_OBGYN",
        "prenatal": "DEPT_OBGYN",
        "gynecologist": "DEPT_OBGYN",
        "gynaecology": "DEPT_OBGYN",
        "obstetrics": "DEPT_OBGYN",
        "obgyn": "DEPT_OBGYN",
        "general checkup": "DEPT_INTERNAL_MED",
        "general physician": "DEPT_INTERNAL_MED",
        "internal medicine": "DEPT_INTERNAL_MED",
        "blood test": "DEPT_INTERNAL_MED",
        "endoscopy": "DEPT_INTERNAL_MED",
        "diabetes": "DEPT_INTERNAL_MED",
        "fever": "DEPT_INTERNAL_MED",
    }

    @classmethod
    def match_topic_department(cls, text: str) -> Optional[str]:
        """Whole-word topic cue match (prevents 'ear' matching 'year' or 'heart')."""
        low = text.lower()
        for keyword, dept_id in cls.TOPIC_ROUTING_CUES.items():
            if re.search(rf"\b{re.escape(keyword)}\b", low):
                return dept_id
        return None

    def assess(
        self,
        query_text: str,
        ml_prediction: Optional[Dict[str, Any]] = None,
    ) -> GuardrailAssessment:
        """
        Evaluate free-text query against symbolic desk safety rules AND
        cross-verify with the trained ML Intent classifier (Neuro-Symbolic Safety).
        """
        text = query_text.lower().strip()
        assessment = GuardrailAssessment()

        sym_emergency = False
        sym_diagnostic = False

        # Routine directional questions about the ER location/hours shouldn't trip emergency alarm
        is_er_info_only = bool(
            re.search(
                r"\b(where is|which block|directions to|how far is|is the emergency|does the emergency|visitor companion rules)\b",
                text,
            )
            and not re.search(
                r"\b(pain|bleeding|breathe|unconscious|collapsed|fainted|seizure|stroke|accident|trauma|help|hurry|choking|burn|poison)\b",
                text,
            )
        )

        if not is_er_info_only:
            for pattern, tag in self.EMERGENCY_ROUTING_PATTERNS:
                if re.search(pattern, text):
                    sym_emergency = True
                    assessment.matched_patterns.append(tag)

        for pattern, tag in self.DIAGNOSTIC_PATTERNS:
            if re.search(pattern, text):
                sym_diagnostic = True
                assessment.matched_patterns.append(tag)

        # Neuro-Symbolic cross-check with Trained ML Intent Classifier
        ml_emergency = False
        ml_diagnostic = False
        if ml_prediction and ml_prediction.get("model_active"):
            intent = ml_prediction.get("intent")
            conf = float(ml_prediction.get("intent_confidence", 0.0))
            if intent == "EMERGENCY_REDIRECT" and conf >= 0.62 and not is_er_info_only:
                ml_emergency = True
                assessment.matched_patterns.append(f"ml_emergency_intent({conf:.0%})")
            elif intent == "DIAGNOSTIC_REFUSAL" and conf >= 0.58:
                ml_diagnostic = True
                assessment.matched_patterns.append(f"ml_diagnostic_intent({conf:.0%})")

        assessment.is_emergency_red_flag = sym_emergency or ml_emergency
        assessment.is_diagnostic_request = sym_diagnostic or ml_diagnostic

        if (sym_emergency and ml_emergency) or (sym_diagnostic and ml_diagnostic):
            assessment.detection_source = "symbolic+ml"
        elif ml_emergency or ml_diagnostic:
            assessment.detection_source = "ml_classifier"
        elif ml_prediction and ml_prediction.get("model_active") and ml_prediction.get("intent_confidence", 0.0) > 0:
            assessment.detection_source = "symbolic+ml"
        else:
            assessment.detection_source = "symbolic"

        # Infer administrative routing target (never a diagnosis)
        if assessment.is_emergency_red_flag:
            assessment.recommended_routing_department = "DEPT_EMERGENCY"
            assessment.safe_action = "EMERGENCY_DESK_REDIRECT"
            assessment.policy_notice = (
                "NON-DIAGNOSTIC EMERGENCY ROUTING NOTICE: This information desk cannot "
                "diagnose or evaluate urgent medical conditions. Please proceed immediately "
                "to the Emergency Department (Ground Floor, Block A, Entrance E1, open 24/7) "
                "or alert the on-duty triage nurse."
            )
            return assessment

        # Prefer symbolic whole-word cue, or ML department prediction
        sym_dept = self.match_topic_department(text)
        ml_dept = (
            ml_prediction.get("predicted_department")
            if ml_prediction and ml_prediction.get("model_active")
            else None
        )
        assessment.recommended_routing_department = sym_dept or ml_dept

        if assessment.is_diagnostic_request:
            assessment.safe_action = "DECLINE_DIAGNOSIS_AND_ROUTE"
            dept_hint = (
                f"Based on administrative service categories, you may visit the relevant "
                f"department ({assessment.recommended_routing_department}) or General Internal Medicine "
                f"for an official clinical consultation."
                if assessment.recommended_routing_department
                else "Please schedule a consultation with General Internal Medicine (OPD Desk, Block B) "
                "for an official clinical evaluation."
            )
            assessment.policy_notice = (
                "NON-DIAGNOSTIC POLICY NOTICE: The Hospital Service Knowledge Base is an "
                "administrative wayfinding and service-routing system. It does NOT diagnose "
                "diseases, interpret clinical findings, or prescribe medications. "
                + dept_hint
            )
        else:
            assessment.safe_action = "PROCEED_ROUTING"
            assessment.policy_notice = (
                "Administrative routing mode active (non-diagnostic hospital wayfinding)."
            )

        return assessment
