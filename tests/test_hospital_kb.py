"""
Automated Test Suite for KRR-A02: Hospital Service Knowledge Base.

Contains 18 comprehensive test cases (exceeding the minimum 12 test cases
requirement) verifying:
- Dataset loading & knowledge element scope (>= 16 rules, entities, relations)
- FactBase assertions, wildcard querying, and conjunctive variable unification
- Minsky Frame inheritance, default facets, slot overriding, and `if_needed` demons
- Labelled Semantic Network traversal (BFS, Dijkstra weighted wayfinding, DFS,
  and 2-hop / 3-hop / 4-hop relational queries)
- Forward-chaining Rule Engine firing across all major routing policies
- Non-Diagnostic Safety Guardrails (strict refusal of diagnosis/prescription
  and immediate emergency desk redirect without diagnosing)
- Edge cases (fully-booked specialist fallback, after-hours routing, missing
  referrals, wheelchair accessibility, pediatric routing, multilingual support).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_base import HospitalServiceKB


@pytest.fixture(scope="module")
def kb() -> HospitalServiceKB:
    return HospitalServiceKB()


# TC-01: Knowledge Base Scope & Minimum Requirements Verification
def test_tc01_kb_scope_and_completeness(kb: HospitalServiceKB) -> None:
    stats = kb.summary_stats()
    assert stats["rules_count"] >= 16, "Must have at least 16 rules/knowledge elements"
    assert stats["rules_count"] == 22
    assert stats["semantic_network"]["total_nodes"] >= 90
    assert stats["semantic_network"]["total_edges"] >= 200
    assert stats["facts"]["total_facts"] >= 200
    assert stats["frames"]["class_frames"] >= 12
    assert stats["frames"]["instance_frames"] >= 80


# TC-02: Fact Base Wildcard Query & Conjunctive Variable Unification
def test_tc02_fact_base_unification(kb: HospitalServiceKB) -> None:
    # Find all (?specialist, ?slot) pairs offering SVC_ECG with AVAILABLE status
    bindings = kb.facts.unify_conjunction(
        [
            ("performed_by", "SVC_ECG", "?spec"),
            ("has_appointment_slot", "?spec", "?slot"),
            ("slot_status", "?slot", "AVAILABLE"),
        ]
    )
    assert len(bindings) >= 2
    specs = {b["?spec"] for b in bindings}
    assert "SPEC_DR_FAROOQ" in specs or "SPEC_DR_SANA" in specs


# TC-03: Frame Inheritance — Inherited Default Values Along IS-A Chain
def test_tc03_frame_inheritance_defaults(kb: HospitalServiceKB) -> None:
    # DEPT_CARDIOLOGY does not directly define open_24_7 or wheelchair_accessible;
    # they must be inherited from Department and HospitalEntity!
    open_val, open_prov = kb.frames.get_slot_with_provenance("DEPT_CARDIOLOGY", "open_24_7")
    assert open_val is False
    assert open_prov["resolution"] == "inherited_default"
    assert open_prov["source_frame"] == "Department"

    wc_val, wc_prov = kb.frames.get_slot_with_provenance("DEPT_CARDIOLOGY", "wheelchair_accessible")
    assert wc_val is True
    assert wc_prov["source_frame"] == "HospitalEntity"
    assert kb.frames.is_a("DEPT_CARDIOLOGY", "ClinicalDepartment")
    assert kb.frames.is_a("DEPT_CARDIOLOGY", "HospitalEntity")


# TC-04: Frame Inheritance — Slot Overriding Detection & Provenance
def test_tc04_frame_slot_overriding(kb: HospitalServiceKB) -> None:
    # DEPT_EMERGENCY overrides Department's default open_24_7=False -> True
    val, prov = kb.frames.get_slot_with_provenance("DEPT_EMERGENCY", "open_24_7")
    assert val is True
    assert prov["resolution"] == "direct"
    assert prov["overridden_from"] is not None
    assert prov["overridden_from"]["ancestor_frame"] == "Department"
    assert prov["overridden_from"]["ancestor_value"] is False

    # DEPT_ONCOLOGY overrides Department's default referral_required=False -> True
    ref_val, ref_prov = kb.frames.get_slot_with_provenance("DEPT_ONCOLOGY", "referral_required")
    assert ref_val is True
    assert ref_prov["overridden_from"]["ancestor_value"] is False


# TC-05: Frame Procedural Attachment (`if_needed` Demon)
def test_tc05_frame_if_needed_demon(kb: HospitalServiceKB) -> None:
    count, prov = kb.frames.get_slot_with_provenance("DEPT_CARDIOLOGY", "available_slot_count")
    assert prov["resolution"] == "if_needed_demon"
    assert prov["source_frame"] == "Department"
    # Dr. Farooq has 1 AVAILABLE (Wed) + Dr. Sana has 2 (Mon AVAILABLE, Thu LIMITED) = 3 open slots
    assert count == 3


# TC-06: Multi-Hop Query (3-Hop): Department -> Service -> Specialist -> AppointmentSlot
def test_tc06_multihop_3hop_dept_to_slot(kb: HospitalServiceKB) -> None:
    paths = kb.multi_hop_query(
        "DEPT_CARDIOLOGY",
        ["OFFERS_SERVICE", "PERFORMED_BY", "HAS_APPOINTMENT_SLOT"],
    )
    assert len(paths) >= 4
    assert all(p["hops"] == 3 for p in paths)
    assert any(p["nodes"][-1]["id"] == "SLOT_03" for p in paths)


# TC-07: Multi-Hop Query (3-Hop): Service -> Facility -> Location -> Adjacent Hub
def test_tc07_multihop_service_to_facility_location(kb: HospitalServiceKB) -> None:
    paths = kb.multi_hop_query("SVC_MRI", ["USES_FACILITY", "LOCATED_IN"])
    assert len(paths) == 1
    assert paths[0]["hops"] == 2
    assert paths[0]["nodes"][1]["id"] == "FAC_IMAGING_SUITE"
    assert paths[0]["nodes"][2]["id"] == "LOC_BLOCK_C_G"


# TC-08: Dijkstra Shortest Weighted Wayfinding from Main Lobby
def test_tc08_dijkstra_wayfinding(kb: HospitalServiceKB) -> None:
    route = kb.wayfind_from_lobby("DEPT_NEUROLOGY")
    assert route is not None
    assert route["target_location"] == "LOC_BLOCK_B_F3"
    # Main Lobby -> Block B F1 (35m) -> F2 (15m) -> F3 (15m) = 65m
    assert route["distance_meters"] == 65.0
    assert route["hops"] == 3


# TC-09: BFS Unweighted Shortest Path & DFS Path Enumeration
def test_tc09_bfs_and_dfs_traversal(kb: HospitalServiceKB) -> None:
    bfs_path = kb.graph.bfs_shortest_path("DEPT_CARDIOLOGY", "FAC_CENTRAL_LAB")
    assert bfs_path is not None
    assert bfs_path.hops == 1
    assert bfs_path.edges[0].relation == "REFERS_TO_SUPPORT"

    dfs_paths = kb.graph.dfs_all_paths("DEPT_CARDIOLOGY", "SPEC_DR_SANA", max_depth=3)
    assert len(dfs_paths) >= 2  # Via SVC_ECG and SVC_ECHO


# TC-10: Non-Diagnostic Guardrail — Refusal of Disease Diagnosis Request
def test_tc10_guardrail_declines_diagnosis(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(query_text="Can you diagnose if I have heart disease and prescribe medicine?")
    assert res["guardrail"]["is_diagnostic_request"] is True
    assert res["guardrail"]["safe_action"] == "DECLINE_DIAGNOSIS_AND_ROUTE"
    assert "R02" in [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert "NON_DIAGNOSTIC_REFUSAL_ACTIVE" in res["reasoning"]["policy_flags"]
    assert res["routing"]["primary_department_id"] == "DEPT_CARDIOLOGY"


# TC-11: Emergency Red-Flag Routing (No Diagnosis, Immediate 24/7 Redirect)
def test_tc11_emergency_immediate_redirect(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(query_text="My father has severe chest pain and difficulty breathing!")
    assert res["guardrail"]["is_emergency_red_flag"] is True
    assert res["guardrail"]["safe_action"] == "EMERGENCY_DESK_REDIRECT"
    assert res["routing"]["primary_department_id"] == "DEPT_EMERGENCY"
    assert "R01" in [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert "IMMEDIATE_EMERGENCY_ROUTING" in res["reasoning"]["policy_flags"]


# TC-12: Pediatric Age-Group Routing & Immunization Rule (R03 + R21)
def test_tc12_pediatric_vaccination_routing(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(
        query_text="I need vaccination for my child",
        visitor_age=6,
        preferred_day="Monday",
    )
    fired = [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert res["routing"]["primary_department_id"] == "DEPT_PEDIATRICS"
    assert "R03" in fired
    assert "R21" in fired
    assert len(res["routing"]["available_slots"]) >= 1


# TC-13: Senior Citizen Priority + Wheelchair Accessibility (R04 + R05)
def test_tc13_senior_and_wheelchair_routing(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(
        query_text="Orthopedic consultation for knee joint checkup",
        visitor_age=72,
        wheelchair_needed=True,
    )
    fired = [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert "R04" in fired
    assert "R05" in fired
    assert "R19" in fired  # Rehab center support link for Orthopedics
    assert "SENIOR_PRIORITY_COUNTER" in res["reasoning"]["policy_flags"]
    assert "WHEELCHAIR_ACCESSIBLE_ROUTE" in res["reasoning"]["policy_flags"]


# TC-14: Referral Gatekeeping & Walk-In Policy Check (R06 + R07)
def test_tc14_referral_and_walkin_policy(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(
        target_department="DEPT_ONCOLOGY",
        has_referral=False,
        walk_in=True,
    )
    fired = [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert "R06" in fired
    assert "R07" in fired
    assert "REFERRAL_REQUIRED_NOTICE" in res["reasoning"]["policy_flags"]
    assert "APPOINTMENT_MANDATORY" in res["reasoning"]["policy_flags"]


# TC-15: After-Hours Routing (21:00) Checking Open-24/7 Slot (R08)
def test_tc15_after_hours_routing(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(
        target_department="DEPT_DERMATOLOGY",
        visit_hour=21,
    )
    fired = [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert "R08" in fired
    assert "AFTER_HOURS_ROUTING" in res["reasoning"]["policy_flags"]
    support_ids = [f["id"] for f in res["routing"]["support_facilities"]]
    assert "FAC_PHARMACY_247" in support_ids


# TC-16: Fully-Booked Specialist Fallback Routing (R16)
def test_tc16_booked_specialist_fallback(kb: HospitalServiceKB) -> None:
    # Dr. Tariq Farooq is BOOKED on Monday; Rule R16 must suggest Dr. Sana Qureshi!
    res = kb.route_visitor(
        preferred_specialist="SPEC_DR_FAROOQ",
        preferred_day="Monday",
    )
    fired = [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert "R16" in fired
    assert "SPECIALIST_FALLBACK_ACTIVATED" in res["reasoning"]["policy_flags"]
    assert any("Dr. Sana Qureshi" in adv for adv in res["reasoning"]["advisories"])


# TC-17: Diagnostic Preparation + Insurance Panel + Multi-Service Sequencing (R09 + R11 + R20 + R22)
def test_tc17_mri_prep_insurance_and_sequencing(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(
        query_text="I need an MRI scan before my specialist review",
        has_referral=True,
        insurance_provider="State Life Health Insurance",
        needs_followup_consultation=True,
    )
    fired = [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert res["routing"]["target_service"]["id"] == "SVC_MRI"
    assert "R09" in fired
    assert "R11" in fired
    assert "R20" in fired
    assert "R22" in fired
    assert "INSURANCE_VERIFIED" in res["reasoning"]["policy_flags"]


# TC-18: Critical Care Visitor Policy & Multilingual Support (R15 + R17 + R18)
def test_tc18_icu_visitor_blood_bank_and_language(kb: HospitalServiceKB) -> None:
    res_icu = kb.route_visitor(target_facility="FAC_ICU", visiting_inpatient=True)
    assert "R17" in [r["rule_id"] for r in res_icu["reasoning"]["fired_rules"]]
    assert "CRITICAL_CARE_VISITOR_PASS" in res_icu["reasoning"]["policy_flags"]

    res_bb = kb.route_visitor(query_text="Where is the blood bank to donate blood?")
    assert "R18" in [r["rule_id"] for r in res_bb["reasoning"]["fired_rules"]]

    res_lang = kb.route_visitor(target_department="DEPT_CARDIOLOGY", preferred_language="Arabic")
    assert "R15" in [r["rule_id"] for r in res_lang["reasoning"]["fired_rules"]]
    assert all("Arabic" in s["languages"] for s in res_lang["routing"]["available_slots"])


# TC-19: Trained ML/NLP Router Loaded & Held-Out Accuracy Verification
def test_tc19_trained_ml_router_and_eval_report(kb: HospitalServiceKB) -> None:
    assert kb.ml_router.is_loaded is True
    report = kb.get_ml_evaluation_report()
    assert report is not None
    assert report["summary"]["zero_group_leakage_verified"] is True
    assert report["summary"]["held_out_test_metrics"]["intent"]["accuracy"] >= 0.90
    assert report["summary"]["held_out_test_metrics"]["department"]["accuracy"] >= 0.78


# TC-20: ML Typo Resilience (Char N-Grams handle misspellings cleanly)
def test_tc20_ml_typo_resilience(kb: HospitalServiceKB) -> None:
    res_cardio = kb.route_visitor(query_text="I need a cardiolgy checkup on Wednesday")
    assert res_cardio["routing"]["primary_department_id"] == "DEPT_CARDIOLOGY"

    res_derm = kb.route_visitor(query_text="Dermatologst appointment for skin allergy")
    assert res_derm["routing"]["primary_department_id"] == "DEPT_DERMATOLOGY"

    res_eye = kb.route_visitor(query_text="Opthalmology checkup for blury vision")
    assert res_eye["routing"]["primary_department_id"] == "DEPT_OPHTHALMOLOGY"


# TC-21: Structured NLU Entity Extraction from Pure Natural Language
def test_tc21_nlu_auto_extraction(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(
        query_text="Need orthopedic knee checkup for age 74 with wheelchair and EFU Health Care"
    )
    nlu = res["ml_analysis"]["extracted_entities"]
    assert nlu.get("visitor_age") == 74
    assert nlu.get("wheelchair_needed") is True
    assert nlu.get("insurance_provider") == "EFU Health Care"
    fired = [r["rule_id"] for r in res["reasoning"]["fired_rules"]]
    assert "R04" in fired and "R05" in fired and "R11" in fired


# TC-22: Word-Boundary Guardrail Bug Fix ("year" must NOT trigger ENT via "ear")
def test_tc22_word_boundary_no_false_ent(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(query_text="My 72 year old father needs a knee checkup")
    assert res["routing"]["primary_department_id"] == "DEPT_ORTHOPEDICS"


# TC-23: Emergency Override Priority Bug Fix (child + severe chest pain -> EMERGENCY)
def test_tc23_emergency_overrides_secondary_keywords(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(query_text="My 6 year old child has severe chest pain and cannot breathe!")
    assert res["guardrail"]["safe_action"] == "EMERGENCY_DESK_REDIRECT"
    assert res["routing"]["primary_department_id"] == "DEPT_EMERGENCY"


# TC-24: Live Appointment Booking, Demon Update & Cancellation Lifecycle
def test_tc24_live_booking_and_demon_sync() -> None:
    fresh_kb = HospitalServiceKB(load_persisted_bookings=False)
    before_count = fresh_kb.frames.get_slot("DEPT_CARDIOLOGY", "available_slot_count")
    assert before_count == 3

    receipt = fresh_kb.book_slot("SLOT_03", visitor_name="Test Visitor", visitor_phone="0300-0000000")
    assert receipt["booking_id"].startswith("APT-2026-")
    assert fresh_kb.frames.get_slot("SLOT_03", "status") == "BOOKED"
    assert fresh_kb.frames.get_slot("DEPT_CARDIOLOGY", "available_slot_count") == 2

    # Double-booking same slot must fail cleanly
    with pytest.raises(ValueError):
        fresh_kb.book_slot("SLOT_03", visitor_name="Another Visitor")

    # Cancellation restores slot & demon count
    fresh_kb.cancel_booking(receipt["booking_id"])
    assert fresh_kb.frames.get_slot("SLOT_03", "status") == "AVAILABLE"
    assert fresh_kb.frames.get_slot("DEPT_CARDIOLOGY", "available_slot_count") == 3


# TC-25: Any-to-Any Dijkstra Wayfinding (Non-Lobby Start)
def test_tc25_any_to_any_wayfinding(kb: HospitalServiceKB) -> None:
    wf = kb.wayfind("DEPT_CARDIOLOGY", "FAC_PHARMACY_247")
    assert wf is not None
    assert wf["start_location"] == "LOC_BLOCK_B_F2"
    assert wf["target_location"] == "LOC_BLOCK_A_G"
    assert wf["distance_meters"] > 0


# TC-26: Clean Wikidata Descriptions (No Corrupted QIDs)
def test_tc26_clean_wikidata_descriptions(kb: HospitalServiceKB) -> None:
    ortho_desc = kb.frames.get_frame("DEPT_ORTHOPEDICS").description.lower()
    bb_desc = kb.frames.get_frame("FAC_BLOOD_BANK").description.lower()
    assert "german army" not in ortho_desc
    assert "caesar" not in bb_desc
    assert "blood" in bb_desc


# TC-27: Batch Verification of All Scenarios in sample_test_inputs.txt
def test_tc27_sample_test_inputs_file_100_percent(kb: HospitalServiceKB) -> None:
    from app.cli_demo import run_test_inputs_file

    sample_file = PROJECT_ROOT / "sample_test_inputs.txt"
    assert sample_file.exists()
    assert run_test_inputs_file(kb, sample_file) is True


# TC-28: Ground-Floor Accessibility, Visit-Hour Slot Check & Plain-English KB Table
def test_tc28_ground_floor_time_window_and_plain_english_table(kb: HospitalServiceKB) -> None:
    res = kb.route_visitor(
        query_text="I need an MRI scan before my specialist review",
        visitor_age=72,
        preferred_day="Monday",
        preferred_language="Pashto",
        visit_hour=15,
    )
    # 1. Dual Safety source reports symbolic+ml
    assert res["guardrail"]["detection_source"] == "symbolic+ml"
    # 2. Ground-Floor Radiology must NOT tell visitor to take an elevator
    r05_adv = [a for a in res["reasoning"]["advisories"] if "Accessible" in a][0]
    assert "no elevator needed" in r05_adv.lower()
    assert "elevator bank" not in r05_adv.lower()
    # 3. At 15:00 on Monday, Monday 08:30-12:30 passed -> Tuesday 14:00-17:00 (SLOT_16) surfaced first!
    slots = res["routing"]["available_slots"]
    assert len(slots) >= 2
    assert slots[0]["slot_id"] == "SLOT_16"
    assert "15:00" in (slots[0].get("schedule_note") or "")
    # 4. Plain-English <-> Knowledge Base summary table generated cleanly
    table = res.get("plain_english_summary", [])
    assert len(table) >= 6
    topics = {row["topic"] for row in table}
    assert "Where to Go" in topics
    assert "Walking Directions" in topics
    assert "Recommended Appointment" in topics
    assert all(row["plain_english"] and row["knowledge_base"] for row in table)


# TC-29: Pure Language Filter Connected Across All Languages (No Text Needed)
def test_tc29_pure_language_filter_routing(kb: HospitalServiceKB) -> None:
    res_pashto = kb.route_visitor(preferred_language="Pashto")
    assert res_pashto["routing"]["primary_department_id"] == "DEPT_ENT"
    slots = res_pashto["routing"]["available_slots"]
    assert len(slots) >= 1
    assert slots[0]["specialist_id"] == "SPEC_DR_FAISAL"
    assert slots[0].get("language_matched") == "Pashto"

    res_punjabi = kb.route_visitor(preferred_language="Punjabi")
    assert any(s["specialist_id"] == "SPEC_DR_AMNA" for s in res_punjabi["routing"]["available_slots"])

    res_sindhi = kb.route_visitor(preferred_language="Sindhi")
    assert any(s["specialist_id"] == "SPEC_DR_RABIA" for s in res_sindhi["routing"]["available_slots"])

    res_arabic = kb.route_visitor(preferred_language="Arabic")
    assert len(res_arabic["routing"]["available_slots"]) >= 3


# TC-30: Explicit UI Dropdown & Checkbox Overrides (Dept, Specialist, Facility, Emergency, Referral)
def test_tc30_ui_dropdown_and_checkbox_overrides(kb: HospitalServiceKB) -> None:
    # Explicit department dropdown overrides leftover query text
    r_dept = kb.route_visitor(query_text="I need an MRI scan", target_department="DEPT_ENT")
    assert r_dept["routing"]["primary_department_id"] == "DEPT_ENT"

    # Explicit specialist dropdown overrides leftover query text
    r_spec = kb.route_visitor(query_text="I need an MRI scan", preferred_specialist="SPEC_DR_SANA")
    assert r_spec["routing"]["primary_department_id"] == "DEPT_CARDIOLOGY"
    assert all(s["specialist_id"] == "SPEC_DR_SANA" for s in r_spec["routing"]["available_slots"])

    # Explicit emergency checkbox flips guardrail to EMERGENCY_DESK_REDIRECT
    r_em = kb.route_visitor(query_text="General checkup", is_emergency=True)
    assert r_em["guardrail"]["safe_action"] == "EMERGENCY_DESK_REDIRECT"
    assert r_em["guardrail"]["is_emergency_red_flag"] is True
    assert r_em["routing"]["primary_department_id"] == "DEPT_EMERGENCY"

    # Explicit referral checkbox suppresses R06 on Radiology
    r_ref = kb.route_visitor(query_text="I need an MRI scan", has_referral=True)
    assert "R06" not in [f["rule_id"] for f in r_ref["reasoning"]["fired_rules"]]



