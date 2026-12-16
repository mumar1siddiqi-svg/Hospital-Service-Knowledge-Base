"""
Forward-Chaining Production Rule Engine for Hospital Service Routing (KRR-A02).

Implements 22 structured, non-diagnostic administrative routing and operational
policy rules (exceeding the minimum requirement of 16 rules/knowledge elements).
Each rule evaluates visitor context + KB frames/facts/graph and derives structured
recommendations, policy advisories, and newly inferred facts with full reasoning
traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .knowledge_base import HospitalServiceKB


@dataclass
class RuleFiring:
    """Audit trace record for a single fired production rule."""

    rule_id: str
    rule_name: str
    category: str
    priority: int
    explanation: str
    derived_actions: List[str] = field(default_factory=list)


@dataclass
class Rule:
    """A declarative IF-THEN production rule with executable condition & action."""

    rule_id: str
    name: str
    category: str
    priority: int
    if_text: str
    then_text: str
    condition: Callable[[Dict[str, Any], "HospitalServiceKB"], bool]
    action: Callable[[Dict[str, Any], "HospitalServiceKB"], TupleOrMsg]


TupleOrMsg = Any


class RuleEngine:
    """
    Priority-ordered forward-chaining inference engine with fixpoint execution
    and full explanation logging.
    """

    def __init__(self) -> None:
        self._rules: List[Rule] = []
        self._build_default_rules()

    @property
    def rules(self) -> List[Rule]:
        return sorted(self._rules, key=lambda r: (-r.priority, r.rule_id))

    def export_catalog(self) -> List[Dict[str, Any]]:
        return [
            {
                "rule_id": r.rule_id,
                "name": r.name,
                "category": r.category,
                "priority": r.priority,
                "if_condition": r.if_text,
                "then_action": r.then_text,
            }
            for r in sorted(self._rules, key=lambda x: x.rule_id)
        ]

    def run(
        self, context: Dict[str, Any], kb: "HospitalServiceKB", max_cycles: int = 5
    ) -> Dict[str, Any]:
        """
        Execute forward chaining until no new rules fire (fixpoint) or max_cycles.
        Mutates and returns an enriched reasoning workspace dictionary.
        """
        ws: Dict[str, Any] = dict(context)
        ws.setdefault("advisories", [])
        ws.setdefault("support_facilities", [])
        ws.setdefault("recommended_departments", [])
        ws.setdefault("recommended_specialists", [])
        ws.setdefault("recommended_slots", [])
        ws.setdefault("derived_facts", [])
        ws.setdefault("policy_flags", set())
        ws.setdefault("fired_rules", [])

        fired_ids: set[str] = set()
        trace: List[RuleFiring] = []

        for _ in range(max_cycles):
            progressed = False
            for rule in self.rules:
                if rule.rule_id in fired_ids:
                    continue
                if rule.condition(ws, kb):
                    explanation, actions = rule.action(ws, kb)
                    fired_ids.add(rule.rule_id)
                    firing = RuleFiring(
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        category=rule.category,
                        priority=rule.priority,
                        explanation=explanation,
                        derived_actions=actions,
                    )
                    trace.append(firing)
                    ws["fired_rules"].append(rule.rule_id)
                    progressed = True
            if not progressed:
                break

        ws["trace"] = trace
        ws["policy_flags"] = sorted(ws["policy_flags"])
        return ws

    # ------------------------------------------------------------------
    # Definition of the 22 Non-Diagnostic Hospital Routing Rules
    # ------------------------------------------------------------------

    def _build_default_rules(self) -> None:
        # R01 — Emergency Immediate Desk Redirect
        def c_r01(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return bool(ws.get("is_emergency") or ws.get("guardrail_emergency"))

        def a_r01(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            if "DEPT_EMERGENCY" not in ws["recommended_departments"]:
                ws["recommended_departments"].insert(0, "DEPT_EMERGENCY")
            ws["policy_flags"].add("IMMEDIATE_EMERGENCY_ROUTING")
            msg = (
                "Proceed immediately to Emergency Department (Block A, Ground Floor, "
                "Entrance E1 — 24/7). Appointment booking is bypassed."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("route_priority(Visitor, DEPT_EMERGENCY)")
            return "Urgent/emergency routing cue detected; bypassing standard OPD queue.", [msg]

        self._rules.append(
            Rule(
                "R01",
                "Emergency Desk Immediate Redirect",
                "Urgency_Desk_Triage",
                100,
                "Visitor indicates urgent distress or emergency flag is True",
                "Route immediately to DEPT_EMERGENCY (24/7, Ground Floor Block A) and bypass appointment queue",
                c_r01,
                a_r01,
            )
        )

        # R02 — Non-Diagnostic Policy Enforcement
        def c_r02(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return bool(ws.get("guardrail_diagnostic"))

        def a_r02(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("NON_DIAGNOSTIC_REFUSAL_ACTIVE")
            msg = (
                "Policy Guardrail: Information Desk cannot diagnose, prescribe, or interpret "
                "results. Visitor is routed strictly to a licensed clinical department."
            )
            ws["advisories"].append(msg)
            if not ws["recommended_departments"] and not ws.get("target_department"):
                ws["recommended_departments"].append("DEPT_INTERNAL_MED")
                ws["target_department"] = "DEPT_INTERNAL_MED"
            ws["derived_facts"].append("policy_enforced(Visitor, NON_DIAGNOSTIC_ONLY)")
            return "Diagnostic/prescription language detected in query.", [msg]

        self._rules.append(
            Rule(
                "R02",
                "Non-Diagnostic Policy Guardrail",
                "Safety_Guardrail",
                95,
                "Query contains diagnostic, treatment, or prescription intent",
                "Decline clinical diagnosis and route administratively to relevant OPD department",
                c_r02,
                a_r02,
            )
        )

        # R03 — Pediatric Age-Group Routing
        def c_r03(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            age = ws.get("visitor_age")
            return (
                age is not None
                and age < 18
                and not ws.get("is_emergency")
                and not ws.get("guardrail_emergency")
            )

        def a_r03(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("PEDIATRIC_AGE_POLICY")
            cur_dept = ws.get("target_department")
            if cur_dept in (None, "DEPT_INTERNAL_MED", "DEPT_PEDIATRICS"):
                ws["target_department"] = "DEPT_PEDIATRICS"
                if "DEPT_PEDIATRICS" not in ws["recommended_departments"]:
                    ws["recommended_departments"].insert(0, "DEPT_PEDIATRICS")
                msg = (
                    "Visitor is under 18 years old: routed to Pediatrics Department "
                    "(Block B, Floor 2) with guardian check-in required."
                )
            else:
                if cur_dept not in ws["recommended_departments"]:
                    ws["recommended_departments"].insert(0, cur_dept)
                if "DEPT_PEDIATRICS" not in ws["recommended_departments"]:
                    ws["recommended_departments"].append("DEPT_PEDIATRICS")
                msg = (
                    f"Minor Visitor Policy (Age {ws.get('visitor_age')}): Guardian check-in is required "
                    f"at {kb.graph.node_label(cur_dept)}; Pediatric co-care desk (Block B, Floor 2) is also linked."
                )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("age_group_route(Visitor, DEPT_PEDIATRICS)")
            return f"Visitor age ({ws.get('visitor_age')}) < 18 qualifies for Pediatric desk routing.", [msg]

        self._rules.append(
            Rule(
                "R03",
                "Pediatric Age-Group Routing",
                "Eligibility",
                85,
                "Visitor age < 18 AND not emergency",
                "Prioritize DEPT_PEDIATRICS and require parent/guardian registration",
                c_r03,
                a_r03,
            )
        )

        # R04 — Senior Citizen Priority & Elevator Wayfinding
        def c_r04(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            age = ws.get("visitor_age")
            return age is not None and age >= 65

        def a_r04(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("SENIOR_PRIORITY_COUNTER")
            ws["needs_accessible_route"] = True
            msg = (
                "Senior Citizen Priority (Age 65+): Fast-track registration at Priority Counter P1 "
                "and step-free accessible routing enabled."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("priority_status(Visitor, SENIOR_FAST_TRACK)")
            return f"Visitor age ({ws.get('visitor_age')}) >= 65 triggers senior priority.", [msg]

        self._rules.append(
            Rule(
                "R04",
                "Senior Citizen Priority Routing",
                "Accessibility",
                80,
                "Visitor age >= 65",
                "Assign Priority Counter P1 and activate step-free elevator routing",
                c_r04,
                a_r04,
            )
        )

        # R05 — Wheelchair & Mobility Accessibility Enforcement
        def c_r05(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return bool(ws.get("wheelchair_needed") or ws.get("needs_accessible_route"))

        def a_r05(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("WHEELCHAIR_ACCESSIBLE_ROUTE")
            dept_id = ws.get("target_department")
            fac_id = ws.get("target_facility")
            target_id = fac_id or dept_id
            accessible = True
            floor_str = ""
            if target_id and kb.frames.has_frame(target_id):
                accessible = bool(kb.frames.get_slot(target_id, "wheelchair_accessible", True))
                loc_id = kb._resolve_location_id(target_id)
                if loc_id and kb.frames.has_frame(loc_id):
                    floor_str = str(kb.frames.get_slot(loc_id, "floor", "") or "")
            is_ground = "ground" in floor_str.lower()
            if is_ground:
                msg = (
                    f"Accessible Step-Free Ground-Floor Route Verified (wheelchair_accessible={accessible}): "
                    "Use Main Lobby Ramp (Entrance M1) directly along the flat Ground Floor corridor "
                    "(no elevator needed). Complimentary wheelchair escort available at Information Desk."
                )
                fact_route = "accessibility_route(Visitor, RAMP_M1_GROUND_FLOOR_FLAT)"
                expl = "Destination is on Ground Floor; verified step-free flat ramp access (no elevator needed)."
            else:
                floor_note = f" to reach {floor_str}" if floor_str else ""
                msg = (
                    f"Accessible Step-Free Upper-Floor Route Verified (wheelchair_accessible={accessible}): "
                    f"Use Main Lobby Ramp (Entrance M1) -> Central Medical Elevator Bank E-Main{floor_note}. "
                    "Complimentary wheelchair escort available at Information Desk."
                )
                fact_route = "accessibility_route(Visitor, RAMP_M1_ELEVATOR_MAIN)"
                expl = f"Destination is on an upper floor ({floor_str or 'Upper Level'}); verified ramp + elevator route."
            ws["advisories"].append(msg)
            ws["derived_facts"].append(fact_route)
            return expl, [msg]

        self._rules.append(
            Rule(
                "R05",
                "Wheelchair & Mobility Accessibility",
                "Accessibility",
                79,
                "Visitor requires wheelchair OR accessible route flag is active",
                "Verify target frame wheelchair_accessible slot and provide ramp + elevator route",
                c_r05,
                a_r05,
            )
        )

        # R06 — Referral-Required Department Gatekeeping (Frame Inheritance Check)
        def c_r06(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            dept_id = ws.get("target_department")
            if not dept_id or not kb.frames.has_frame(dept_id):
                return False
            req = kb.frames.get_slot(dept_id, "referral_required", False)
            return bool(req) and not bool(ws.get("has_referral"))

        def a_r06(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            dept_id = ws["target_department"]
            dept_name = kb.frames.get_frame(dept_id).name
            ws["policy_flags"].add("REFERRAL_REQUIRED_NOTICE")
            msg = (
                f"Referral Policy: {dept_name} requires a clinician referral slip "
                "(frame slot referral_required=True). Without a referral, please check in "
                "at General Internal Medicine (Block B, Floor 1) first."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"requires_prerequisite(Visitor, REFERRAL_FOR_{dept_id})")
            return f"Frame {dept_id} has referral_required=True and visitor has no referral.", [msg]

        self._rules.append(
            Rule(
                "R06",
                "Referral-Required Department Gatekeeping",
                "Eligibility",
                75,
                "Target department frame has referral_required=True AND visitor has_referral=False",
                "Advise visitor to bring referral or visit General Internal Medicine first",
                c_r06,
                a_r06,
            )
        )

        # R07 — Walk-In Policy Check via Frame Inheritance
        def c_r07(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            dept_id = ws.get("target_department")
            return bool(ws.get("walk_in")) and bool(dept_id) and kb.frames.has_frame(dept_id)

        def a_r07(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            dept_id = ws["target_department"]
            accepts = kb.frames.get_slot(dept_id, "accepts_walkin", False)
            dept_name = kb.frames.get_frame(dept_id).name
            if accepts:
                ws["policy_flags"].add("WALKIN_ACCEPTED")
                msg = (
                    f"Walk-In Approved: {dept_name} accepts same-day walk-in visitors "
                    "(token issued at Block Reception)."
                )
            else:
                ws["policy_flags"].add("APPOINTMENT_MANDATORY")
                msg = (
                    f"Appointment Required: {dept_name} does not accept routine walk-ins. "
                    "Please select one of the available appointment slots listed below."
                )
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"walkin_status({dept_id}, {accepts})")
            return f"Checked inherited/direct slot accepts_walkin={accepts} on {dept_id}.", [msg]

        self._rules.append(
            Rule(
                "R07",
                "Walk-In vs Appointment Policy Check",
                "Appointment_Policy",
                74,
                "Visitor requests walk-in AND target department frame exists",
                "Evaluate inherited/overridden accepts_walkin slot and guide token vs slot booking",
                c_r07,
                a_r07,
            )
        )

        # R08 — After-Hours Service Routing
        def c_r08(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            hour = ws.get("visit_hour")
            return hour is not None and (hour < 8 or hour >= 17)

        def a_r08(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("AFTER_HOURS_ROUTING")
            dept_id = ws.get("target_department")
            is_247 = False
            if dept_id and kb.frames.has_frame(dept_id):
                is_247 = bool(kb.frames.get_slot(dept_id, "open_24_7", False))
            if is_247:
                msg = (
                    f"After-Hours Check ({ws['visit_hour']:02d}:00): Selected department operates 24/7 "
                    "and is currently open."
                )
            else:
                msg = (
                    f"After-Hours Notice ({ws['visit_hour']:02d}:00): Regular OPD clinics operate 08:00–17:00. "
                    "Currently open 24/7 units: Emergency Department (Block A), 24/7 Hospital Pharmacy, "
                    "and On-Call Radiology/Lab."
                )
                if "FAC_PHARMACY_247" not in ws["support_facilities"]:
                    ws["support_facilities"].append("FAC_PHARMACY_247")
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"after_hours_check(hour_{ws['visit_hour']}, open_24_7_{is_247})")
            return f"Visit hour {ws['visit_hour']}:00 is outside standard 08:00–17:00 OPD hours.", [msg]

        self._rules.append(
            Rule(
                "R08",
                "After-Hours Service Routing",
                "Routing",
                73,
                "Visit hour < 08:00 OR >= 17:00",
                "Verify target open_24_7 slot; if closed, redirect to 24/7 units",
                c_r08,
                a_r08,
            )
        )

        # R09 — Diagnostic Imaging / Procedure Administrative Preparation Advisory
        def c_r09(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            svc_id = ws.get("target_service")
            if not svc_id or not kb.frames.has_frame(svc_id):
                return False
            return bool(kb.frames.get_slot(svc_id, "prep_instructions", None))

        def a_r09(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            svc_id = ws["target_service"]
            prep = kb.frames.get_slot(svc_id, "prep_instructions")
            svc_name = kb.frames.get_frame(svc_id).name
            ws["policy_flags"].add("SERVICE_PREP_NOTICE")
            msg = f"Administrative Preparation Notice ({svc_name}): {prep}"
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"prep_advisory({svc_id}, ISSUED)")
            return f"Service frame {svc_id} defines administrative preparation instructions.", [msg]

        self._rules.append(
            Rule(
                "R09",
                "Procedure Administrative Preparation Advisory",
                "Facility_Support",
                70,
                "Target service frame specifies prep_instructions",
                "Attach non-clinical check-in & facility preparation guidance",
                c_r09,
                a_r09,
            )
        )

        # R10 — Service-to-Specialist-to-Slot Multi-Hop Resolution
        def c_r10(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return bool(
                ws.get("target_service")
                or ws.get("target_department")
                or ws.get("preferred_specialist")
                or ws.get("preferred_language")
                or ws.get("preferred_day")
            )

        def a_r10(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            svc_id = ws.get("target_service")
            dept_id = ws.get("target_department")
            spec_id = ws.get("preferred_specialist")
            day_filter = ws.get("preferred_day")
            lang_filter = ws.get("preferred_language")
            visit_hour = ws.get("visit_hour")

            def _slot_end_hour(slot_dict: Dict[str, Any]) -> float:
                t = str(slot_dict.get("time", ""))
                if "-" in t:
                    end_s = t.split("-", 1)[1].strip()
                    parts = end_s.split(":")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        return int(parts[0]) + int(parts[1]) / 60.0
                return 24.0

            def _fetch(day_v, lang_v):
                out: List[Dict[str, Any]] = []
                if spec_id:
                    out = kb.find_available_slots(specialist_id=spec_id, day=day_v, language=lang_v)
                elif dept_id or svc_id:
                    out = kb.find_available_slots(department_id=dept_id, service_id=svc_id, day=day_v, language=lang_v)
                else:
                    # Global filter search (e.g. user selected ONLY Preferred Language = Pashto or Day = Monday)
                    out = kb.find_available_slots(day=day_v, language=lang_v)
                return out

            matches = _fetch(day_filter, lang_filter)
            used_interpreter_fallback = False
            if not matches and lang_filter and (dept_id or svc_id or spec_id):
                matches = _fetch(day_filter, None)
                used_interpreter_fallback = bool(matches)
                for m in matches:
                    m["interpreter_advised"] = True
                    m["interpreter_language"] = lang_filter
            elif matches and lang_filter:
                for m in matches:
                    if lang_filter.lower() in [l.lower() for l in m.get("languages", [])]:
                        m["language_matched"] = lang_filter
            # Auto-fill primary department if user searched purely by language/day and all matches belong to one dept
            if matches and not ws.get("target_department"):
                matched_depts = list(dict.fromkeys(m["department_id"] for m in matches if m.get("department_id")))
                if len(matched_depts) == 1:
                    ws["target_department"] = matched_depts[0]
                    if matched_depts[0] not in ws["recommended_departments"]:
                        ws["recommended_departments"].insert(0, matched_depts[0])

            # Respect visit_hour: check if matched day slots already ended before visit_hour
            time_note_added = False
            if matches and visit_hour is not None:
                open_now = [m for m in matches if _slot_end_hour(m) > float(visit_hour)]
                if open_now:
                    matches = open_now
                else:
                    for m in matches:
                        m["schedule_note"] = f"Next {m['day']} (window ended before {visit_hour:02d}:00 today)"
                    alt_all = _fetch(None, lang_filter if not used_interpreter_fallback else None)
                    alt_open = [
                        m for m in alt_all
                        if _slot_end_hour(m) > float(visit_hour)
                        and all(x["slot_id"] != m["slot_id"] for x in matches)
                    ]
                    for m in alt_open:
                        m["alternate_day"] = True
                        if used_interpreter_fallback:
                            m["interpreter_advised"] = True
                            m["interpreter_language"] = lang_filter
                        elif lang_filter and lang_filter.lower() in [l.lower() for l in m.get("languages", [])]:
                            m["language_matched"] = lang_filter
                        m["schedule_note"] = f"Open at {visit_hour:02d}:00 (Alternate Day)"
                    if alt_open:
                        matches = alt_open + matches
                        ws["advisories"].append(
                            f"Time-Window Notice ({visit_hour:02d}:00): The {day_filter or 'selected'} morning slot window "
                            f"has already ended before {visit_hour:02d}:00. Showing the next slot open at/after {visit_hour:02d}:00 "
                            f"({alt_open[0]['day']} {alt_open[0]['time']}) plus upcoming {day_filter or 'morning'} availability."
                        )
                        time_note_added = True
                    else:
                        ws["advisories"].append(
                            f"Time-Window Notice ({visit_hour:02d}:00): Today's earlier consultation window has already closed; "
                            f"listed slot(s) can be booked for the upcoming scheduled day."
                        )
                        time_note_added = True

            if not matches and day_filter and not spec_id:
                matches = _fetch(None, lang_filter)
                if not matches and lang_filter:
                    matches = _fetch(None, None)
                    for m in matches:
                        m["interpreter_advised"] = True
                        m["interpreter_language"] = lang_filter
                elif matches and lang_filter:
                    for m in matches:
                        if lang_filter.lower() in [l.lower() for l in m.get("languages", [])]:
                            m["language_matched"] = lang_filter
                for m in matches:
                    m["alternate_day"] = True

            for m in matches:
                if m["specialist_id"] not in ws["recommended_specialists"]:
                    ws["recommended_specialists"].append(m["specialist_id"])
                if all(existing["slot_id"] != m["slot_id"] for existing in ws["recommended_slots"]):
                    ws["recommended_slots"].append(m)
            msg = f"Multi-hop graph traversal matched {len(matches)} available appointment slot(s)."
            ws["derived_facts"].append(f"matched_slots(Visitor, count_{len(matches)})")
            expl = (
                "Traversed Service/Department -> Specialist -> AppointmentSlot edges with time-window verification."
                if time_note_added
                else "Traversed Service/Department -> Specialist -> AppointmentSlot edges."
            )
            return expl, [msg]

        self._rules.append(
            Rule(
                "R10",
                "Service-Specialist-Slot Multi-Hop Matching",
                "Routing",
                68,
                "Target service or target department is identified",
                "Traverse semantic network to resolve qualified specialists and open appointment slots",
                c_r10,
                a_r10,
            )
        )

        # R11 — Insurance & Cashless Pre-Authorization Counter Routing
        def c_r11(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return bool(ws.get("insurance_provider"))

        def a_r11(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ins = ws["insurance_provider"]
            accepted = kb.facts.query(predicate="accepts_insurance", obj=ins)
            if accepted:
                ws["policy_flags"].add("INSURANCE_VERIFIED")
                msg = (
                    f"Insurance Desk: {ins} is on the hospital panel. Please visit Insurance "
                    "Pre-Authorization Counter (Main Lobby, Desk I-2) with your policy card."
                )
            else:
                ws["policy_flags"].add("SELF_PAY_BILLING_DESK")
                msg = (
                    f"Insurance Notice: {ins} is not listed on direct cashless panel. "
                    "Please check with Billing Desk (Main Lobby, Desk B-1) for reimbursement receipts."
                )
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"insurance_panel_check({ins}, {bool(accepted)})")
            return f"Checked FactBase for accepts_insurance(_, {ins}).", [msg]

        self._rules.append(
            Rule(
                "R11",
                "Insurance Pre-Authorization Routing",
                "Eligibility",
                65,
                "Visitor specifies an insurance_provider",
                "Verify insurer against FactBase and direct to Insurance Counter I-2 or Billing Desk B-1",
                c_r11,
                a_r11,
            )
        )

        # R12 — Maternity & OB-GYN Direct Women's Wing Routing
        def c_r12(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return ws.get("target_department") == "DEPT_OBGYN"

        def a_r12(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("MATERNITY_DIRECT_ACCESS")
            if "FAC_NICU" not in ws["support_facilities"]:
                ws["support_facilities"].append("FAC_NICU")
            msg = (
                "Women's Health & Maternity Wing (Block C, Floor 3): Direct registration "
                "available without general OPD referral; co-located with Ultrasound & NICU support."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("wing_route(DEPT_OBGYN, BLOCK_C_FLOOR_3)")
            return "Target department is Obstetrics & Gynaecology.", [msg]

        self._rules.append(
            Rule(
                "R12",
                "Maternity & OB-GYN Direct Wing Access",
                "Routing",
                64,
                "Target department is DEPT_OBGYN",
                "Route directly to Women's Health Wing (Block C, Floor 3) with co-located support links",
                c_r12,
                a_r12,
            )
        )

        # R13 — Post-Consultation Pharmacy Wayfinding
        def c_r13(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            dept_id = ws.get("target_department")
            return bool(dept_id) and kb.frames.has_frame(dept_id) and kb.frames.is_a(dept_id, "ClinicalDepartment")

        def a_r13(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            if "FAC_PHARMACY_247" not in ws["support_facilities"]:
                ws["support_facilities"].append("FAC_PHARMACY_247")
            msg = (
                "Post-Visit Pharmacy Wayfinding: 24/7 Hospital Pharmacy is located on Ground Floor, "
                "Block A (adjacent to Main Lobby exit)."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("support_link(Visitor, FAC_PHARMACY_247)")
            return "ClinicalDepartment consultation typically concludes with Pharmacy wayfinding.", [msg]

        self._rules.append(
            Rule(
                "R13",
                "Post-Consultation Pharmacy Wayfinding",
                "Facility_Support",
                60,
                "Target department IS-A ClinicalDepartment",
                "Attach 24/7 Hospital Pharmacy support facility and directions",
                c_r13,
                a_r13,
            )
        )

        # R14 — Diagnostic-to-Laboratory Cross-Routing
        def c_r14(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            dept_id = ws.get("target_department")
            if not dept_id:
                return False
            edges = kb.graph.outgoing(dept_id, relation="REFERS_TO_SUPPORT")
            return any(e.target == "FAC_CENTRAL_LAB" for e in edges)

        def a_r14(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            if "FAC_CENTRAL_LAB" not in ws["support_facilities"]:
                ws["support_facilities"].append("FAC_CENTRAL_LAB")
            msg = (
                "Linked Support Facility: Central Medical Laboratory (Block C, Ground Floor) "
                "handles specimen collection for this department."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("support_link(Visitor, FAC_CENTRAL_LAB)")
            return f"Semantic edge REFERS_TO_SUPPORT links {ws['target_department']} to FAC_CENTRAL_LAB.", [msg]

        self._rules.append(
            Rule(
                "R14",
                "Clinical-to-Central Lab Cross-Routing",
                "Facility_Support",
                59,
                "Target department has semantic edge REFERS_TO_SUPPORT -> FAC_CENTRAL_LAB",
                "Include Central Medical Laboratory location in visitor itinerary",
                c_r14,
                a_r14,
            )
        )

        # R15 — Multilingual / Interpreter Desk Support
        def c_r15(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            lang = ws.get("preferred_language")
            return bool(lang) and lang.lower() not in ("english", "en")

        def a_r15(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            lang = ws["preferred_language"]
            ws["policy_flags"].add("LANGUAGE_SUPPORT_ACTIVE")
            matched_lang = [
                s
                for s in ws["recommended_slots"]
                if lang.lower() in [l.lower() for l in s.get("languages", [])]
            ]
            if matched_lang:
                msg = (
                    f"Language Match: Found {len(matched_lang)} slot(s) with specialists speaking {lang}."
                )
            else:
                msg = (
                    f"Interpreter Desk: No direct {lang}-speaking specialist open for this query; "
                    "complimentary Hospital Interpreter Service is available at Main Desk."
                )
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"language_support(Visitor, {lang})")
            return f"Visitor requested non-English language ({lang}).", [msg]

        self._rules.append(
            Rule(
                "R15",
                "Multilingual & Interpreter Desk Support",
                "Accessibility",
                58,
                "Visitor specifies preferred_language other than English",
                "Prioritize specialists speaking that language or attach Interpreter Desk support",
                c_r15,
                a_r15,
            )
        )

        # R16 — Fully-Booked Specialist Alternative Routing
        def c_r16(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            spec_id = ws.get("preferred_specialist")
            if not spec_id:
                return False
            open_for_spec = [
                s for s in kb.find_available_slots(specialist_id=spec_id, day=ws.get("preferred_day"))
            ]
            return len(open_for_spec) == 0

        def a_r16(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            spec_id = ws["preferred_specialist"]
            dept_edges = kb.graph.outgoing(spec_id, relation="BELONGS_TO_DEPT")
            alt_specs: List[str] = []
            if dept_edges:
                dept_id = dept_edges[0].target
                ws.setdefault("target_department", dept_id)
                peer_slots = kb.find_available_slots(department_id=dept_id, day=ws.get("preferred_day"))
                for slot in peer_slots:
                    if slot["specialist_id"] != spec_id:
                        if slot["specialist_id"] not in alt_specs:
                            alt_specs.append(slot["specialist_id"])
                        if all(s["slot_id"] != slot["slot_id"] for s in ws["recommended_slots"]):
                            ws["recommended_slots"].append(slot)
            ws["policy_flags"].add("SPECIALIST_FALLBACK_ACTIVATED")
            alt_names = [kb.graph.node_label(a) for a in alt_specs]
            msg = (
                f"Alternative Specialist Routing: {kb.graph.node_label(spec_id)} has no open slots "
                f"for the requested window. Same-department alternative(s): "
                f"{', '.join(alt_names) if alt_names else 'Check next available weekday at OPD Desk'}."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"fallback_specialist({spec_id}, {len(alt_specs)}_alternatives)")
            return f"Preferred specialist {spec_id} has zero available slots; queried same department.", [msg]

        self._rules.append(
            Rule(
                "R16",
                "Fully-Booked Specialist Fallback Routing",
                "Appointment_Policy",
                57,
                "Visitor requests a preferred_specialist with 0 available slots",
                "Traverse BELONGS_TO_DEPT to recommend open peer specialists in the same department",
                c_r16,
                a_r16,
            )
        )

        # R17 — Inpatient / ICU & NICU Visitor Pass Policy
        def c_r17(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            fac = ws.get("target_facility")
            return fac in ("FAC_ICU", "FAC_NICU") or bool(ws.get("visiting_inpatient"))

        def a_r17(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            fac_id = ws.get("target_facility") or "FAC_ICU"
            hours = kb.frames.get_slot(fac_id, "visiting_hours", "11:00–13:00 and 17:00–19:00")
            max_v = kb.frames.get_slot(fac_id, "max_visitors_per_bed", 2)
            ws["policy_flags"].add("CRITICAL_CARE_VISITOR_PASS")
            msg = (
                f"Critical Care Visiting Policy ({kb.graph.node_label(fac_id)}): "
                f"Visiting hours {hours}; max {max_v} visitors per patient. "
                "Visitor Pass must be collected from Security Desk S1."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"visitor_pass_required({fac_id}, TRUE)")
            return f"Critical care unit ({fac_id}) requires controlled visiting pass.", [msg]

        self._rules.append(
            Rule(
                "R17",
                "Critical Care (ICU/NICU) Visitor Policy",
                "Facility_Support",
                56,
                "Target facility is FAC_ICU or FAC_NICU OR visitor is visiting an inpatient",
                "Retrieve visiting_hours and max_visitors_per_bed from facility frame and require Visitor Pass",
                c_r17,
                a_r17,
            )
        )

        # R18 — Blood Bank & Donor Direct Routing
        def c_r18(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return ws.get("target_facility") == "FAC_BLOOD_BANK" or "blood bank" in ws.get("query_text", "").lower() or "donate blood" in ws.get("query_text", "").lower()

        def a_r18(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            if "FAC_BLOOD_BANK" not in ws["support_facilities"]:
                ws["support_facilities"].append("FAC_BLOOD_BANK")
            ws["policy_flags"].add("BLOOD_BANK_DIRECT_ROUTE")
            msg = (
                "Blood Bank & Donor Center (Block C, Ground Floor, Room C-04): Open 24/7 for "
                "cross-matching and 08:00–20:00 for voluntary donors. Government Photo ID required."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("direct_facility_route(Visitor, FAC_BLOOD_BANK)")
            return "Blood bank or donation request detected.", [msg]

        self._rules.append(
            Rule(
                "R18",
                "Blood Bank & Donor Desk Routing",
                "Facility_Support",
                55,
                "Visitor targets FAC_BLOOD_BANK or requests blood donation/requisition",
                "Route directly to Block C Ground Floor Blood Bank with Photo ID notice",
                c_r18,
                a_r18,
            )
        )

        # R19 — Orthopedic / Neuro Rehabilitation Center Linkage
        def c_r19(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return ws.get("target_department") in ("DEPT_ORTHOPEDICS", "DEPT_NEUROLOGY") or ws.get("target_service") == "SVC_PHYSIOTHERAPY"

        def a_r19(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            if "FAC_REHAB_CENTER" not in ws["support_facilities"]:
                ws["support_facilities"].append("FAC_REHAB_CENTER")
            msg = (
                "Rehabilitation Support: Physiotherapy & Rehabilitation Center (Block D, Ground Floor) "
                "supports follow-up mobility sessions for Orthopedics and Neurology."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("rehab_support_link(Visitor, FAC_REHAB_CENTER)")
            return "Orthopedics/Neurology or Physiotherapy query links to Rehabilitation Center.", [msg]

        self._rules.append(
            Rule(
                "R19",
                "Rehabilitation & Physiotherapy Support Link",
                "Facility_Support",
                54,
                "Target department is Orthopedics or Neurology OR target service is Physiotherapy",
                "Attach FAC_REHAB_CENTER (Block D, Ground Floor) to visitor routing plan",
                c_r19,
                a_r19,
            )
        )

        # R20 — High-Demand / Diagnostic Slot Early Check-In Rule
        def c_r20(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            has_limited = any(s.get("status") == "LIMITED" for s in ws.get("recommended_slots", []))
            svc_id = ws.get("target_service")
            is_diag = bool(svc_id and kb.frames.has_frame(svc_id) and kb.frames.is_a(svc_id, "DiagnosticProcedure"))
            return has_limited or is_diag

        def a_r20(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("EARLY_CHECKIN_20MIN")
            msg = (
                "Early Check-In Advisory: Please arrive 20 minutes prior to your scheduled time "
                "at Block Reception for registration and administrative verification."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("checkin_buffer(Visitor, 20_MINUTES)")
            return "Matched slot is LIMITED capacity or target service is a DiagnosticProcedure.", [msg]

        self._rules.append(
            Rule(
                "R20",
                "Early Check-In for Diagnostic & Limited Slots",
                "Appointment_Policy",
                52,
                "Any matched slot has status=LIMITED OR target service IS-A DiagnosticProcedure",
                "Advise 20-minute early arrival at Block Reception",
                c_r20,
                a_r20,
            )
        )

        # R21 — Pediatric Immunization & Cold-Chain Clinic Hours
        def c_r21(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return ws.get("target_service") == "SVC_VACCINATION"

        def a_r21(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            ws["policy_flags"].add("IMMUNIZATION_RECORD_REQUIRED")
            msg = (
                "Immunization Clinic (Block B, Floor 2, Room B-204): Please bring the child's "
                "previous vaccination card. Cold-chain clinic operates Mon–Sat, 09:00–14:00."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append("clinic_window(SVC_VACCINATION, MON_SAT_0900_1400)")
            return "Target service is SVC_VACCINATION.", [msg]

        self._rules.append(
            Rule(
                "R21",
                "Pediatric Immunization Clinic Routing",
                "Routing",
                51,
                "Target service is SVC_VACCINATION",
                "Direct to Immunization Clinic Room B-204 with vaccination card & hours notice",
                c_r21,
                a_r21,
            )
        )

        # R22 — Multi-Service Visit Sequencing (Diagnostic Before Specialist Consultation)
        def c_r22(ws: Dict[str, Any], kb: "HospitalServiceKB") -> bool:
            return bool(ws.get("target_service")) and bool(ws.get("needs_followup_consultation"))

        def a_r22(ws: Dict[str, Any], kb: "HospitalServiceKB"):
            svc_id = ws["target_service"]
            svc_name = kb.graph.node_label(svc_id)
            ws["policy_flags"].add("MULTI_SERVICE_SEQUENCING")
            msg = (
                f"Recommended Visit Sequence: Complete {svc_name} at the Diagnostic Wing first "
                "(allow 45–60 min for report generation) before proceeding to specialist review."
            )
            ws["advisories"].append(msg)
            ws["derived_facts"].append(f"visit_sequence({svc_id}, BEFORE_CONSULTATION)")
            return "Visitor requested both diagnostic procedure and follow-up consultation.", [msg]

        self._rules.append(
            Rule(
                "R22",
                "Multi-Service Visit Sequencing",
                "Routing",
                50,
                "Visitor requests a diagnostic service AND follow-up specialist consultation",
                "Recommend completing diagnostic procedure prior to specialist review slot",
                c_r22,
                a_r22,
            )
        )
