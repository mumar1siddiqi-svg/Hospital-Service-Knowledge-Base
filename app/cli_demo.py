"""
Interactive CLI & Automated Demonstration Runner (KRR-A02).

Provides:
1. `--demo` mode: Runs a full scripted showcase of Facts, Frame Inheritance,
   Slot Overriding, `if_needed` Demons, Multi-Hop Semantic Traversal, Dijkstra
   Wayfinding, Forward-Chaining Rules, and Non-Diagnostic Guardrails, saving
   clean execution logs to `outputs/logs/demo_execution_log.txt` and
   `outputs/logs/multihop_queries_log.txt`.
2. Interactive mode (default): Menu-driven Hospital Information Desk terminal
   ideal for live class demonstration and viva Q&A.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_base import HospitalServiceKB

LOGS_DIR = PROJECT_ROOT / "outputs" / "logs"


def format_routing_response(res: Dict[str, Any]) -> str:
    lines: List[str] = []
    g = res["guardrail"]
    r = res["routing"]
    rs = res["reasoning"]
    ml = res.get("ml_analysis", {})

    lines.append(f"  Query           : {res['query_text'] or '(structured parameters)'}")
    if ml.get("model_active") and res.get("query_text"):
        top_str = ", ".join(
            f"{t['department_name']} ({t['confidence']*100:.0f}%)"
            for t in ml.get("top_departments", [])[:3]
        )
        lines.append(
            f"  ML NLP Router   : Intent={ml.get('intent')} ({ml.get('intent_confidence', 0)*100:.0f}%) | "
            f"Top Depts: {top_str}"
        )
        if ml.get("extracted_entities"):
            lines.append(f"  NLU Extracted   : {ml['extracted_entities']}")
    lines.append(f"  Guardrail State : {g['safe_action']} [source={g.get('detection_source', 'symbolic')}]")
    if g["is_diagnostic_request"] or g["is_emergency_red_flag"]:
        lines.append(f"  Policy Notice   : {g['policy_notice']}")
    lines.append(
        f"  Primary Dept    : {r['primary_department_name']} [{r['primary_department_id']}]"
    )
    if r["target_service"]:
        lines.append(
            f"  Target Service  : {r['target_service']['name']} [{r['target_service']['id']}]"
        )
    if r["department_frame_summary"]:
        fs = r["department_frame_summary"]
        lines.append(
            f"  Location & Desk : {fs['block']}, {fs['floor']} ({fs['room_range']}) | "
            f"24/7={fs['open_24_7']} | Walk-in={fs['accepts_walkin']} | "
            f"Referral={fs['referral_required']} | Open Slots={fs['available_slot_count']}"
        )
    if r["wayfinding"]:
        wf = r["wayfinding"]
        lines.append(
            f"  Wayfinding Route: {wf['route_readable']} "
            f"({wf['distance_meters']}m, ~{wf['estimated_walk_minutes']} min walk)"
        )
    if r["available_slots"]:
        lines.append(f"  Matched Slots   : ({len(r['available_slots'])} available)")
        for sl in r["available_slots"][:4]:
            lines.append(
                f"     - {sl['slot_id']} | {sl['specialist_name']} ({sl['room']}) | "
                f"{sl['day']} {sl['time']} [{sl['status']}] | PKR {sl['fee_pkr']}"
            )
    if r["support_facilities"]:
        supp = ", ".join(f"{f['name']} ({f['room']})" for f in r["support_facilities"])
        lines.append(f"  Support Units   : {supp}")

    fired_str = ", ".join(f"{fr['rule_id']}:{fr['rule_name']}" for fr in rs["fired_rules"])
    lines.append(f"  Fired Rules ({len(rs['fired_rules'])}) : {fired_str}")
    if res.get("plain_english_summary"):
        lines.append("  Plain-English Summary <-> Knowledge Base Proof:")
        for row in res["plain_english_summary"]:
            lines.append(f"     [{row['topic']}] {row['plain_english']}")
            lines.append(f"         -> KB Proof: {row['knowledge_base']}")
    lines.append("  Advisories      :")
    for adv in rs["advisories"]:
        lines.append(f"     * {adv}")
    return "\n".join(lines)


def run_scripted_demo(kb: HospitalServiceKB) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    kb.export_rules_csv()

    demo_lines: List[str] = []
    multihop_lines: List[str] = []

    def emit(text: str, also_multihop: bool = False) -> None:
        demo_lines.append(text)
        if also_multihop:
            multihop_lines.append(text)

    stats = kb.summary_stats()
    emit("=" * 84)
    emit("KRR-A02: HOSPITAL SERVICE KNOWLEDGE BASE — COMPLETE SYSTEM EXECUTION LOG")
    emit("Student: Muhammad Umar Siddiqi (Reg# 15959) | BS Artificial Intelligence (5th Sem)")
    emit("=" * 84)
    emit(
        f"KB Scope Summary: {stats['semantic_network']['total_nodes']} Graph Nodes | "
        f"{stats['semantic_network']['total_edges']} Labelled Edges | "
        f"{stats['facts']['total_facts']} Ground Facts | "
        f"{stats['frames']['class_frames']} Class Frames | "
        f"{stats['frames']['instance_frames']} Instance Frames | "
        f"{stats['rules_count']} Production Rules"
    )
    emit("")

    # Section 1: Frame Inheritance, Overriding & Demons
    emit("-" * 84)
    emit("SECTION 1: FRAME REPRESENTATION, INHERITANCE, OVERRIDING & IF_NEEDED DEMONS")
    emit("-" * 84)
    for fid, slot in [
        ("DEPT_CARDIOLOGY", "open_24_7"),
        ("DEPT_CARDIOLOGY", "wheelchair_accessible"),
        ("DEPT_EMERGENCY", "open_24_7"),
        ("DEPT_ONCOLOGY", "referral_required"),
        ("DEPT_RADIOLOGY", "report_turnaround_hours"),
        ("DEPT_CARDIOLOGY", "available_slot_count"),
    ]:
        val, prov = kb.frames.get_slot_with_provenance(fid, slot)
        ovr = (
            f" [OVERRIDES {prov['overridden_from']['ancestor_frame']}={prov['overridden_from']['ancestor_value']}]"
            if prov["overridden_from"]
            else ""
        )
        emit(
            f"  Frame({fid}).{slot} = {val!r}  "
            f"| resolution={prov['resolution']} | source={prov['source_frame']}{ovr}"
        )
        emit(f"     Inheritance Chain: {' -> '.join(prov['inheritance_chain'])}")
    emit("")

    # Section 2: Fact Base Unification
    emit("-" * 84)
    emit("SECTION 2: RELATIONAL FACT BASE — CONJUNCTIVE VARIABLE UNIFICATION")
    emit("-" * 84)
    emit("  Query: offers_service(?dept, ?svc) ^ performed_by(?svc, ?spec) ^ speaks_language(?spec, 'Arabic')")
    bindings = kb.facts.unify_conjunction(
        [
            ("offers_service", "?dept", "?svc"),
            ("performed_by", "?svc", "?spec"),
            ("speaks_language", "?spec", "Arabic"),
        ]
    )
    for b in bindings:
        emit(
            f"    -> Dept={b['?dept']} | Service={b['?svc']} | Specialist={kb.graph.node_label(b['?spec'])} ({b['?spec']})"
        )
    emit("")

    # Section 3: Multi-Hop Semantic Network Queries
    emit("-" * 84, True)
    emit("SECTION 3: MULTI-HOP SEMANTIC NETWORK TRAVERSAL RESULTS (2-HOP TO 4-HOP)", True)
    emit("-" * 84, True)

    mh_queries = [
        (
            "MH-Q1 (3-Hop): Cardiology -> Offered Services -> Performing Specialists -> Appointment Slots",
            "DEPT_CARDIOLOGY",
            ["OFFERS_SERVICE", "PERFORMED_BY", "HAS_APPOINTMENT_SLOT"],
        ),
        (
            "MH-Q2 (3-Hop): MRI Service -> Imaging Facility -> Floor Location -> Elevator-Linked Upper Wing",
            "SVC_MRI",
            ["USES_FACILITY", "LOCATED_IN", "CONNECTED_BY_ELEVATOR"],
        ),
        (
            "MH-Q3 (3-Hop): Oncology -> Collaborating Dept -> Offered Services -> Facility Used",
            "DEPT_ONCOLOGY",
            ["COLLABORATES_WITH", "OFFERS_SERVICE", "USES_FACILITY"],
        ),
        (
            "MH-Q4 (4-Hop): Pediatrics -> Offered Service -> Performing Specialist -> Dept -> Support Facility",
            "DEPT_PEDIATRICS",
            ["OFFERS_SERVICE", "PERFORMED_BY", "BELONGS_TO_DEPT", "REFERS_TO_SUPPORT"],
        ),
        (
            "MH-Q5 (2-Hop): Orthopedic Surgery -> Support Facilities -> Physical Floor Location",
            "DEPT_ORTHOPEDICS",
            ["REFERS_TO_SUPPORT", "LOCATED_IN"],
        ),
    ]
    for title, start, chain in mh_queries:
        emit(f"\n  {title}", True)
        emit(f"  Start Node: {start} | Relation Pattern: {' -> '.join(chain)}", True)
        paths = kb.multi_hop_query(start, chain)
        emit(f"  Matched Paths: {len(paths)}", True)
        for idx, p in enumerate(paths[:6], 1):
            emit(f"    [{idx}] ({p['hops']} hops) {p['readable']}", True)
        if len(paths) > 6:
            emit(f"    ... ({len(paths) - 6} additional paths omitted for brevity)", True)

    emit("\n  Dijkstra Weighted Wayfinding from Main Information Desk (LOC_MAIN_LOBBY):", True)
    for target in ["DEPT_EMERGENCY", "DEPT_CARDIOLOGY", "DEPT_NEUROLOGY", "DEPT_OBGYN", "FAC_REHAB_CENTER"]:
        wf = kb.wayfind_from_lobby(target)
        if wf:
            emit(
                f"    -> To {wf['target_label']:38s}: {wf['distance_meters']:5.1f}m "
                f"(~{wf['estimated_walk_minutes']} min) | {wf['route_readable']}",
                True,
            )
    emit("")

    # Section 4: End-to-End Hospital Information Desk Scenarios (Forward Chaining + Guardrails)
    emit("-" * 84)
    emit("SECTION 4: END-TO-END INFORMATION DESK ROUTING & RULE ENGINE SCENARIOS")
    emit("-" * 84)

    scenarios = [
        (
            "SCENARIO 1: Non-Diagnostic Guardrail Enforcement (Diagnosis Request Refused Safely)",
            dict(query_text="Can you diagnose if I have heart disease and prescribe medication?"),
        ),
        (
            "SCENARIO 2: Emergency Red-Flag Immediate Desk Redirect (No Diagnosis)",
            dict(query_text="Urgent help! Visitor has severe chest pain and difficulty breathing!"),
        ),
        (
            "SCENARIO 3: Senior Citizen (Age 72) + Wheelchair Accessibility + Orthopedics",
            dict(
                query_text="Need knee joint orthopedic checkup",
                visitor_age=72,
                wheelchair_needed=True,
                insurance_provider="State Life Health Insurance",
            ),
        ),
        (
            "SCENARIO 4: Fully-Booked Specialist Fallback (Dr. Farooq Monday -> Dr. Sana)",
            dict(
                preferred_specialist="SPEC_DR_FAROOQ",
                preferred_day="Monday",
                preferred_language="Arabic",
            ),
        ),
        (
            "SCENARIO 5: Diagnostic MRI + Referral Gate + Preparation + Visit Sequencing",
            dict(
                query_text="I need an MRI scan before my specialist review",
                has_referral=False,
                walk_in=True,
                needs_followup_consultation=True,
            ),
        ),
        (
            "SCENARIO 6: Pediatric Child Vaccination (Age 5) on Monday",
            dict(
                query_text="Child vaccination appointment",
                visitor_age=5,
                preferred_day="Monday",
            ),
        ),
        (
            "SCENARIO 7: After-Hours Visit (21:00) & Critical Care ICU Visitor Pass",
            dict(
                target_facility="FAC_ICU",
                visiting_inpatient=True,
                visit_hour=21,
            ),
        ),
    ]
    for title, kwargs in scenarios:
        emit(f"\n>>> {title}")
        res = kb.route_visitor(**kwargs)
        emit(format_routing_response(res))

    emit("\n" + "=" * 84)
    emit("END OF AUTOMATED DEMONSTRATION LOG")
    emit("=" * 84)

    demo_text = "\n".join(demo_lines) + "\n"
    mh_text = "\n".join(multihop_lines) + "\n"
    (LOGS_DIR / "demo_execution_log.txt").write_text(demo_text, encoding="utf-8")
    (LOGS_DIR / "multihop_queries_log.txt").write_text(mh_text, encoding="utf-8")
    print(demo_text)


def run_interactive_cli(kb: HospitalServiceKB) -> None:
    print("=" * 76)
    print("  KRR-A02: HOSPITAL SERVICE KNOWLEDGE BASE — INTERACTIVE INFORMATION DESK")
    print("  (Non-Diagnostic Administrative Routing, Frames, Graph & Rules Engine)")
    print("=" * 76)

    while True:
        print("\nChoose an action:")
        print("  [1] Route a Visitor (Free-text + Age / Accessibility / Day / Insurance)")
        print("  [2] Inspect a Frame & Inheritance Trace (e.g., DEPT_ONCOLOGY, DEPT_EMERGENCY)")
        print("  [3] Run Multi-Hop Semantic Network Query")
        print("  [4] Shortest Walking Route from Main Lobby (Dijkstra Wayfinding)")
        print("  [5] View Knowledge Base Summary & All 22 Rules")
        print("  [6] Run Full Scripted Demo & Save Logs")
        print("  [0] Exit")

        choice = input("\nSelect option [0-6]: ").strip()
        if choice == "0":
            print("Thank you for using Hospital Service Knowledge Base (KRR-A02).")
            break
        elif choice == "1":
            q = input("Visitor question/request: ").strip()
            age_s = input("Visitor age (Enter to skip): ").strip()
            age = int(age_s) if age_s.isdigit() else None
            wc = input("Wheelchair accessible route needed? (y/N): ").strip().lower() == "y"
            ref = input("Does visitor have a referral slip? (y/N): ").strip().lower() == "y"
            walkin = input("Requesting walk-in visit? (y/N): ").strip().lower() == "y"
            day = input("Preferred day (e.g. Monday, or Enter to skip): ").strip() or None
            lang = input("Preferred language (e.g. Arabic/Urdu, or Enter for English): ").strip() or None
            ins = input("Insurance provider (Enter to skip): ").strip() or None
            res = kb.route_visitor(
                query_text=q,
                visitor_age=age,
                wheelchair_needed=wc,
                has_referral=ref,
                walk_in=walkin,
                preferred_day=day,
                preferred_language=lang,
                insurance_provider=ins,
            )
            print("\n--- ROUTING DECISION & REASONING TRACE ---")
            print(format_routing_response(res))
        elif choice == "2":
            fid = input("Enter Frame ID (e.g., DEPT_EMERGENCY, DEPT_CARDIOLOGY, SVC_MRI): ").strip()
            if not kb.frames.has_frame(fid):
                print(f"Frame '{fid}' not found. Sample IDs: DEPT_CARDIOLOGY, DEPT_ONCOLOGY, DEPT_EMERGENCY, SVC_MRI, FAC_ICU")
                continue
            mat = kb.frames.materialize_frame(fid)
            print(f"\nFrame: {mat['name']} ({mat['frame_id']}) | Type: {mat['frame_type']} | Wikidata: {mat['wikidata_qid']}")
            print(f"Ancestors: {' -> '.join(mat['ancestors'])}")
            for sname, sval in mat["slots"].items():
                p = mat["provenance"][sname]
                ovr = f" [OVERRIDES {p['overridden_from']}]" if p["overridden_from"] else ""
                print(f"  - {sname:26s} = {sval!r}  ({p['resolution']} from {p['source_frame']}){ovr}")
        elif choice == "3":
            start = input("Start entity ID (default DEPT_CARDIOLOGY): ").strip() or "DEPT_CARDIOLOGY"
            chain_s = input("Comma-separated relations (default OFFERS_SERVICE,PERFORMED_BY,HAS_APPOINTMENT_SLOT): ").strip()
            chain = [c.strip() for c in chain_s.split(",") if c.strip()] if chain_s else [
                "OFFERS_SERVICE",
                "PERFORMED_BY",
                "HAS_APPOINTMENT_SLOT",
            ]
            paths = kb.multi_hop_query(start, chain)
            print(f"\nFound {len(paths)} path(s):")
            for i, p in enumerate(paths[:15], 1):
                print(f"  [{i}] {p['readable']}")
        elif choice == "4":
            target = input("Target Department/Facility ID (e.g., DEPT_NEUROLOGY, FAC_REHAB_CENTER): ").strip()
            wf = kb.wayfind_from_lobby(target)
            if wf:
                print(f"\nRoute to {wf['target_label']}: {wf['distance_meters']}m (~{wf['estimated_walk_minutes']} min)")
                print(f"  {wf['route_readable']}")
            else:
                print("Target not found or no path available.")
        elif choice == "5":
            print("\nKB Summary:", kb.summary_stats())
            print("\nRule Catalog (22 Non-Diagnostic Rules):")
            for r in kb.rules.export_catalog():
                print(f"  [{r['rule_id']}] (P={r['priority']:3d}, {r['category']}) {r['name']}")
        elif choice == "6":
            run_scripted_demo(kb)
        else:
            print("Invalid selection. Enter 0–6.")


def run_test_inputs_file(kb: HospitalServiceKB, file_path: Path) -> bool:
    """Parse and run every test case in sample_test_inputs.txt and print a full scorecard."""
    if not file_path.exists():
        print(f"[ERROR] Test inputs file not found: {file_path}")
        return False

    passed = 0
    total = 0
    print("=" * 92)
    print(f"KRR-A02 BATCH MODEL & KRR VERIFICATION — {file_path.name}")
    print("=" * 92)

    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            continue
        category = parts[0]
        query_text = parts[1]
        exp_action = None
        exp_dept = None
        for extra in parts[2:]:
            if extra.startswith("expected_action="):
                exp_action = extra.split("=", 1)[1].strip()
            elif extra.startswith("expected_dept="):
                exp_dept = extra.split("=", 1)[1].strip()

        total += 1
        res = kb.route_visitor(query_text=query_text)
        act_action = res["guardrail"]["safe_action"]
        act_dept = res["routing"]["primary_department_id"]
        ml_conf = res["ml_analysis"].get("department_confidence", 0.0) * 100.0
        rules_cnt = len(res["reasoning"]["fired_rules"])

        ok_action = (exp_action is None) or (act_action == exp_action)
        ok_dept = (exp_dept is None) or (exp_dept == "ANY") or (act_dept == exp_dept)
        ok = ok_action and ok_dept
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {category:24s} | Action={act_action:27s} | "
            f"Dept={str(act_dept):18s} | ML={ml_conf:4.0f}% | Rules={rules_cnt}"
        )
        if not ok:
            print(f"       Query   : {query_text}")
            print(f"       Expected: action={exp_action}, dept={exp_dept}")

    pct = (100.0 * passed / total) if total else 0.0
    print("=" * 92)
    print(f"RESULT: {passed}/{total} PASSED ({pct:.1f}%)")
    print("=" * 92)
    return passed == total


def main() -> None:
    parser = argparse.ArgumentParser(description="KRR-A02 Hospital Service Knowledge Base CLI")
    parser.add_argument("--demo", action="store_true", help="Run scripted demonstration and save logs")
    parser.add_argument(
        "--test-inputs",
        type=str,
        default=None,
        help="Run batch verification on a sample inputs .txt file (e.g., sample_test_inputs.txt)",
    )
    args = parser.parse_args()

    kb = HospitalServiceKB()
    if args.test_inputs:
        ok = run_test_inputs_file(kb, Path(args.test_inputs))
        sys.exit(0 if ok else 1)
    elif args.demo:
        run_scripted_demo(kb)
    else:
        run_interactive_cli(kb)


if __name__ == "__main__":
    main()
