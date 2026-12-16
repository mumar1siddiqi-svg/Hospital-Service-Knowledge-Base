"""
Unified Hospital Service Knowledge Base (KRR-A02) — Neuro-Symbolic Edition.

Integrates FIVE complementary AI & Knowledge Representation paradigms:
1. Relational Fact Base (`FactBase`) — atomic ground assertions & Prolog-style unification
2. Minsky Frame System (`FrameSystem`) — class/instance hierarchy, defaults,
   procedural `if_needed` demons, and slot inheritance with overriding
3. Labelled Semantic Network (`SemanticNetwork`) — directed weighted knowledge
   graph supporting BFS, Dijkstra any-to-any wayfinding, DFS, and multi-hop traversal
4. Forward-Chaining Rule Engine (`RuleEngine`) + Non-Diagnostic Guardrails —
   22 explicit administrative routing & policy rules with full reasoning traces
5. Trained Multi-Task NLP/ML Router (`HospitalMLRouter`) — Word+Char TF-IDF
   calibrated ensemble predicting Intent/Safety, Department, Service, and
   extracting structured visitor context from natural free-text queries.

Also includes a Live Appointment Booking & Slot State Engine synchronized across
Frames, FactBase, and Semantic Network with persistent storage (`data/bookings.json`).
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .facts import FactBase
from .frames import Frame, FrameSystem
from .ml_router import HospitalMLRouter
from .rule_engine import RuleEngine
from .safety_guardrails import NonDiagnosticGuardrail
from .semantic_network import EntityNode, SemanticNetwork, TraversalPath

PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "hospital_kb_prepared.json"
if getattr(sys, "frozen", False):
    _WRITABLE_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "KRR_A02_Hospital_KB"
    DEFAULT_BOOKINGS_PATH = _WRITABLE_DIR / "bookings.json"
else:
    DEFAULT_BOOKINGS_PATH = PROJECT_ROOT / "data" / "bookings.json"
DEFAULT_EVAL_REPORT_PATH = PROJECT_ROOT / "models" / "model_evaluation_report.json"


class HospitalServiceKB:
    """Central Neuro-Symbolic KRR + ML engine for non-diagnostic hospital visitor routing."""

    def __init__(
        self,
        dataset_path: Optional[Path] = None,
        bookings_path: Optional[Path] = None,
        load_persisted_bookings: bool = False,
    ) -> None:
        self.dataset_path = Path(dataset_path) if dataset_path else DEFAULT_DATA_PATH
        self.bookings_path = Path(bookings_path) if bookings_path else DEFAULT_BOOKINGS_PATH
        self.load_persisted_bookings = load_persisted_bookings

        self.facts = FactBase()
        self.frames = FrameSystem()
        self.graph = SemanticNetwork()
        self.rules = RuleEngine()
        self.guardrail = NonDiagnosticGuardrail()
        self.ml_router = HospitalMLRouter()
        self.raw_data: Dict[str, Any] = {}
        self._bookings: Dict[str, Dict[str, Any]] = {}
        self._original_slot_status: Dict[str, str] = {}

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Prepared dataset not found at {self.dataset_path}. "
                "Run `python data/prepare_dataset.py` first."
            )
        self._load_and_build()
        if self.load_persisted_bookings:
            self._load_bookings_from_disk()

    # ------------------------------------------------------------------
    # Construction: Class Hierarchy, Instances, Facts & Semantic Graph
    # ------------------------------------------------------------------

    def _load_and_build(self) -> None:
        self.raw_data = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        self._build_class_hierarchy()
        self._populate_entities_and_relations()

    def _demon_open_slot_count(self, fs: FrameSystem, frame: Frame, slot_name: str) -> int:
        """if_needed procedural attachment: computes open appointment slots dynamically."""
        if fs.is_a(frame.frame_id, "MedicalSpecialist"):
            slots = self.find_available_slots(specialist_id=frame.frame_id)
            return len(slots)
        if fs.is_a(frame.frame_id, "Department"):
            slots = self.find_available_slots(department_id=frame.frame_id)
            return len(slots)
        return 0

    def _build_class_hierarchy(self) -> None:
        """Define upper ontology CLASS frames with defaults, facets & demons."""
        root = Frame("HospitalEntity", "Hospital Entity", "CLASS", [], description="Root concept of all hospital knowledge base entities", wikidata_qid="Q16917")
        root.set_slot("organization", default="City Teaching & General Hospital", value_type="str")
        root.set_slot("wheelchair_accessible", default=True, value_type="bool")
        root.set_slot("non_diagnostic_desk_only", default=True, value_type="bool", override_allowed=False)
        self.frames.add_frame(root)

        dept = Frame("Department", "Hospital Department", "CLASS", ["HospitalEntity"], description="Administrative or clinical department in the hospital", wikidata_qid="Q930752")
        dept.set_slot("open_24_7", default=False, value_type="bool")
        dept.set_slot("referral_required", default=False, value_type="bool")
        dept.set_slot("accepts_walkin", default=True, value_type="bool")
        dept.set_slot("standard_opd_hours", default="Mon–Sat 08:00–17:00", value_type="str")
        dept.set_slot("available_slot_count", if_needed=self._demon_open_slot_count, value_type="int", description="Computed dynamically via if_needed demon")
        self.frames.add_frame(dept)

        clin_dept = Frame("ClinicalDepartment", "Clinical Department", "CLASS", ["Department"], description="Patient-facing clinical medical specialty department")
        clin_dept.set_slot("requires_patient_registration", default=True, value_type="bool")
        clin_dept.set_slot("pharmacy_support", default="FAC_PHARMACY_247", value_type="str")
        self.frames.add_frame(clin_dept)

        diag_dept = Frame("DiagnosticDepartment", "Diagnostic Department", "CLASS", ["Department"], description="Medical imaging and laboratory diagnostic department")
        diag_dept.set_slot("referral_required", default=True, value_type="bool")
        diag_dept.set_slot("accepts_walkin", default=False, value_type="bool")
        diag_dept.set_slot("report_turnaround_hours", default=4, value_type="int")
        self.frames.add_frame(diag_dept)

        svc = Frame("HealthcareService", "Healthcare Service", "CLASS", ["HospitalEntity"], description="Structured service or procedure offered by a department")
        svc.set_slot("booking_advance_minutes", default=15, value_type="int")
        svc.set_slot("duration_min", default=30, value_type="int")
        self.frames.add_frame(svc)

        diag_proc = Frame("DiagnosticProcedure", "Diagnostic Procedure", "CLASS", ["HealthcareService"], description="Imaging, electrophysiological, or laboratory test")
        diag_proc.set_slot("booking_advance_minutes", default=20, value_type="int")
        diag_proc.set_slot("requisition_required", default=True, value_type="bool")
        self.frames.add_frame(diag_proc)

        ther_svc = Frame("TherapeuticService", "Therapeutic & Preventive Service", "CLASS", ["HealthcareService"], description="Rehabilitation, vaccination, or scheduled therapy")
        ther_svc.set_slot("requisition_required", default=False, value_type="bool")
        self.frames.add_frame(ther_svc)

        cons_svc = Frame("ConsultationService", "Outpatient Consultation Service", "CLASS", ["HealthcareService"], description="Scheduled specialist evaluation or clinic checkup")
        cons_svc.set_slot("requisition_required", default=False, value_type="bool")
        self.frames.add_frame(cons_svc)

        fac = Frame("HospitalFacility", "Hospital Facility", "CLASS", ["HospitalEntity"], description="Physical care unit or hospital support facility")
        fac.set_slot("open_24_7", default=False, value_type="bool")
        fac.set_slot("visiting_hours", default="Mon–Sat 08:00–17:00", value_type="str")
        fac.set_slot("max_visitors_per_bed", default=2, value_type="int")
        self.frames.add_frame(fac)

        crit_fac = Frame("CriticalCareUnit", "Critical Care Unit", "CLASS", ["HospitalFacility"], description="24/7 acute, intensive, or surgical care unit")
        crit_fac.set_slot("open_24_7", default=True, value_type="bool")
        crit_fac.set_slot("visitor_pass_required", default=True, value_type="bool")
        self.frames.add_frame(crit_fac)

        img_fac = Frame("ImagingAndLabFacility", "Imaging & Lab Facility", "CLASS", ["HospitalFacility"], description="Diagnostic imaging or clinical pathology facility")
        img_fac.set_slot("open_24_7", default=True, value_type="bool")
        self.frames.add_frame(img_fac)

        supp_fac = Frame("SupportFacility", "Support Facility", "CLASS", ["HospitalFacility"], description="Pharmacy, OPD wing, blood bank, or rehabilitation unit")
        self.frames.add_frame(supp_fac)

        spec_cls = Frame("MedicalSpecialist", "Medical Specialist", "CLASS", ["HospitalEntity"], description="Licensed hospital specialist clinician", wikidata_qid="Q39631")
        spec_cls.set_slot("accepting_new_patients", default=True, value_type="bool")
        spec_cls.set_slot("available_slot_count", if_needed=self._demon_open_slot_count, value_type="int")
        self.frames.add_frame(spec_cls)

        slot_cls = Frame("AppointmentSlot", "Appointment Slot", "CLASS", ["HospitalEntity"], description="Scheduled consultation time window")
        slot_cls.set_slot("status", default="AVAILABLE", domain=["AVAILABLE", "LIMITED", "BOOKED"])
        slot_cls.set_slot("currency", default="PKR", value_type="str")
        self.frames.add_frame(slot_cls)

        loc_cls = Frame("HospitalLocation", "Hospital Location", "CLASS", ["HospitalEntity"], description="Navigable hospital block and floor zone")
        self.frames.add_frame(loc_cls)

        ins_cls = Frame("InsurancePanel", "Insurance Panel", "CLASS", ["HospitalEntity"], description="Approved health insurance panel provider", wikidata_qid="Q334660")
        self.frames.add_frame(ins_cls)

        for fr in self.frames.all_frames("CLASS"):
            self.graph.add_node(
                EntityNode(
                    node_id=fr.frame_id,
                    label=fr.name,
                    entity_type="ConceptClass",
                    wikidata_qid=fr.wikidata_qid,
                    attributes={"frame_type": "CLASS"},
                )
            )
            for parent_id in fr.parents:
                self.graph.add_edge(fr.frame_id, "IS_A", parent_id, weight=1.0)
                self.facts.assert_fact("is_a", fr.frame_id, parent_id, source="ontology")

    def _populate_entities_and_relations(self) -> None:
        # 1. Locations
        for loc in self.raw_data["locations"]:
            fr = Frame(loc["id"], loc["label"], "INSTANCE", ["HospitalLocation"], description=f"{loc['block']}, {loc['floor']}", wikidata_qid="Q16917")
            fr.set_slot("block", value=loc["block"])
            fr.set_slot("floor", value=loc["floor"])
            fr.set_slot("wheelchair_accessible", value=loc["wheelchair_accessible"])
            self.frames.add_frame(fr)
            self.graph.add_node(EntityNode(loc["id"], loc["label"], "HospitalLocation", attributes=loc, wikidata_qid="Q16917"))
            self.graph.add_edge(loc["id"], "INSTANCE_OF", "HospitalLocation")
            self.facts.assert_fact("instance_of", loc["id"], "HospitalLocation")

        for link in self.raw_data["location_links"]:
            self.graph.add_edge(link["source"], link["relation"], link["target"], weight=float(link["distance_m"]), metadata={"distance_m": link["distance_m"]})
            self.facts.assert_fact(link["relation"].lower(), link["source"], link["target"], source="hospital_floorplan")

        # 2. Insurance Panels
        for ins in self.raw_data["insurance_panels"]:
            fr = Frame(ins["id"], ins["name"], "INSTANCE", ["InsurancePanel"], wikidata_qid="Q334660")
            fr.set_slot("tier", value=ins["tier"])
            self.frames.add_frame(fr)
            self.graph.add_node(EntityNode(ins["id"], ins["name"], "InsurancePanel", attributes=ins, wikidata_qid="Q334660"))
            self.graph.add_edge(ins["id"], "INSTANCE_OF", "InsurancePanel")
            self.facts.assert_fact("instance_of", ins["id"], "InsurancePanel")

        # 3. Departments
        for d in self.raw_data["departments"]:
            fr = Frame(d["id"], d["name"], "INSTANCE", [d["class_frame"]], description=d["description"], wikidata_qid=d["wikidata_qid"])
            fr.set_slot("block", value=d["block"])
            fr.set_slot("floor", value=d["floor"])
            fr.set_slot("room_range", value=d["room_range"])
            fr.set_slot("extension", value=d["extension"])
            fr.set_slot("age_groups", value=d["age_groups"], cardinality="multiple")
            if d["open_24_7"]:
                fr.set_slot("open_24_7", value=True)
            if d["referral_required"] and d["class_frame"] == "ClinicalDepartment":
                fr.set_slot("referral_required", value=True)
            if not d["accepts_walkin"] and d["class_frame"] == "ClinicalDepartment":
                fr.set_slot("accepts_walkin", value=False)
            self.frames.add_frame(fr)

            self.graph.add_node(EntityNode(d["id"], d["name"], "Department", attributes=d, wikidata_qid=d["wikidata_qid"]))
            self.graph.add_edge(d["id"], "INSTANCE_OF", d["class_frame"])
            self.graph.add_edge(d["id"], "LOCATED_IN", d["location_id"], weight=5.0)

            self.facts.assert_fact("instance_of", d["id"], d["class_frame"], source="wikidata")
            self.facts.assert_fact("located_in", d["id"], d["location_id"])
            self.facts.assert_fact("wikidata_qid", d["id"], d["wikidata_qid"], source="wikidata")
            for ag in d["age_groups"]:
                self.facts.assert_fact("serves_age_group", d["id"], ag)
            for ins in self.raw_data["insurance_panels"]:
                self.facts.assert_fact("accepts_insurance", d["id"], ins["name"])
                self.facts.assert_fact("accepts_insurance", d["id"], ins["id"])

        # 4. Facilities
        for fac in self.raw_data["facilities"]:
            fr = Frame(fac["id"], fac["name"], "INSTANCE", [fac["class_frame"]], description=fac["description"], wikidata_qid=fac["wikidata_qid"])
            fr.set_slot("room", value=fac["room"])
            fr.set_slot("visiting_hours", value=fac["visiting_hours"])
            fr.set_slot("max_visitors_per_bed", value=fac["max_visitors_per_bed"])
            if fac["open_24_7"] and fac["class_frame"] == "SupportFacility":
                fr.set_slot("open_24_7", value=True)
            self.frames.add_frame(fr)

            self.graph.add_node(EntityNode(fac["id"], fac["name"], "HospitalFacility", attributes=fac, wikidata_qid=fac["wikidata_qid"]))
            self.graph.add_edge(fac["id"], "INSTANCE_OF", fac["class_frame"])
            self.graph.add_edge(fac["id"], "LOCATED_IN", fac["location_id"], weight=5.0)
            self.facts.assert_fact("instance_of", fac["id"], fac["class_frame"], source="wikidata")
            self.facts.assert_fact("located_in", fac["id"], fac["location_id"])

        # 5. Services
        for svc in self.raw_data["services"]:
            fr = Frame(svc["id"], svc["name"], "INSTANCE", [svc["class_frame"]], description=svc["description"], wikidata_qid=svc["wikidata_qid"])
            fr.set_slot("duration_min", value=svc["duration_min"])
            fr.set_slot("prep_instructions", value=svc["prep_instructions"])
            fr.set_slot("department_id", value=svc["department_id"])
            fr.set_slot("facility_id", value=svc["facility_id"])
            self.frames.add_frame(fr)

            self.graph.add_node(EntityNode(svc["id"], svc["name"], "HealthcareService", attributes=svc, wikidata_qid=svc["wikidata_qid"]))
            self.graph.add_edge(svc["id"], "INSTANCE_OF", svc["class_frame"])
            self.graph.add_edge(svc["department_id"], "OFFERS_SERVICE", svc["id"], weight=1.0)
            self.graph.add_edge(svc["id"], "USES_FACILITY", svc["facility_id"], weight=1.0)

            self.facts.assert_fact("instance_of", svc["id"], svc["class_frame"], source="wikidata")
            self.facts.assert_fact("offers_service", svc["department_id"], svc["id"], source="wikidata+registry")
            self.facts.assert_fact("uses_facility", svc["id"], svc["facility_id"])

        # 6. Specialists
        for spec in self.raw_data["specialists"]:
            fr = Frame(spec["id"], spec["name"], "INSTANCE", ["MedicalSpecialist"], description=spec["title"], wikidata_qid="Q39631")
            fr.set_slot("title", value=spec["title"])
            fr.set_slot("room", value=spec["room"])
            fr.set_slot("languages", value=spec["languages"], cardinality="multiple")
            fr.set_slot("experience_years", value=spec["experience_years"])
            fr.set_slot("department_id", value=spec["department_id"])
            self.frames.add_frame(fr)

            self.graph.add_node(EntityNode(spec["id"], spec["name"], "MedicalSpecialist", attributes=spec, wikidata_qid="Q39631"))
            self.graph.add_edge(spec["id"], "INSTANCE_OF", "MedicalSpecialist")
            self.graph.add_edge(spec["id"], "BELONGS_TO_DEPT", spec["department_id"], weight=1.0)
            self.facts.assert_fact("instance_of", spec["id"], "MedicalSpecialist")
            self.facts.assert_fact("belongs_to_dept", spec["id"], spec["department_id"])
            for lang in spec["languages"]:
                self.facts.assert_fact("speaks_language", spec["id"], lang)
            for svc_id in spec["services"]:
                self.graph.add_edge(svc_id, "PERFORMED_BY", spec["id"], weight=1.0)
                self.facts.assert_fact("performed_by", svc_id, spec["id"])

        # 7. Appointment Slots
        for sl in self.raw_data["appointment_slots"]:
            self._original_slot_status[sl["id"]] = sl["status"]
            label = f"{sl['day']} {sl['time']} ({sl['status']})"
            fr = Frame(sl["id"], label, "INSTANCE", ["AppointmentSlot"], description=f"Slot for {sl['specialist_id']}")
            fr.set_slot("specialist_id", value=sl["specialist_id"])
            fr.set_slot("day", value=sl["day"])
            fr.set_slot("time", value=sl["time"])
            fr.set_slot("status", value=sl["status"], domain=["AVAILABLE", "LIMITED", "BOOKED"])
            fr.set_slot("fee_pkr", value=sl["fee_pkr"])
            self.frames.add_frame(fr)

            self.graph.add_node(EntityNode(sl["id"], label, "AppointmentSlot", attributes=dict(sl)))
            self.graph.add_edge(sl["id"], "INSTANCE_OF", "AppointmentSlot")
            self.graph.add_edge(sl["specialist_id"], "HAS_APPOINTMENT_SLOT", sl["id"], weight=1.0)
            self.facts.assert_fact("has_appointment_slot", sl["specialist_id"], sl["id"], source="hospital_schedule")
            self.facts.assert_fact("slot_status", sl["id"], sl["status"], source="hospital_schedule")
            self.facts.assert_fact("slot_day", sl["id"], sl["day"], source="hospital_schedule")

        # 8. Cross-department & support links
        for link in self.raw_data["dept_support_links"]:
            self.graph.add_edge(link["source"], link["relation"], link["target"], weight=1.0)
            self.facts.assert_fact(link["relation"].lower(), link["source"], link["target"], source="hospital_workflow")

    # ------------------------------------------------------------------
    # Live Appointment Booking Engine (Synchronized across KRR layers)
    # ------------------------------------------------------------------

    def _set_slot_status(self, slot_id: str, new_status: str) -> None:
        fr = self.frames.get_frame(slot_id)
        if not fr:
            raise KeyError(f"Unknown slot: {slot_id}")
        fr.set_slot("status", value=new_status, domain=["AVAILABLE", "LIMITED", "BOOKED"])
        day = self.frames.get_slot(slot_id, "day")
        time_str = self.frames.get_slot(slot_id, "time")
        fr.name = f"{day} {time_str} ({new_status})"

        node = self.graph.get_node(slot_id)
        if node:
            node.label = fr.name
            node.attributes["status"] = new_status

        self.facts.retract_matching(predicate="slot_status", subject=slot_id)
        self.facts.assert_fact("slot_status", slot_id, new_status, source="live_booking_engine")

    def _save_bookings_to_disk(self) -> None:
        if not self.load_persisted_bookings:
            return
        payload = {"bookings": list(self._bookings.values())}
        try:
            self.bookings_path.parent.mkdir(parents=True, exist_ok=True)
            self.bookings_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            import tempfile
            fallback = Path(tempfile.gettempdir()) / "KRR_A02_Hospital_KB" / "bookings.json"
            try:
                fallback.parent.mkdir(parents=True, exist_ok=True)
                fallback.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                self.bookings_path = fallback
            except OSError:
                pass

    def _load_bookings_from_disk(self) -> None:
        try:
            if not self.bookings_path.exists():
                return
            data = json.loads(self.bookings_path.read_text(encoding="utf-8"))
            for b in data.get("bookings", []):
                slot_id = b.get("slot_id")
                bid = b.get("booking_id")
                if slot_id and bid and self.frames.has_frame(slot_id):
                    self._bookings[bid] = b
                    self._set_slot_status(slot_id, "BOOKED")
                    self.facts.assert_fact("booked_slot", slot_id, bid, source="live_booking_engine")
        except Exception:
            pass

    def book_slot(
        self,
        slot_id: str,
        visitor_name: str,
        visitor_phone: str = "",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Book an available/limited appointment slot and update Frames, FactBase & Graph live."""
        if not self.frames.has_frame(slot_id):
            raise ValueError(f"Appointment slot '{slot_id}' does not exist.")
        visitor_name = visitor_name.strip()
        if not visitor_name:
            raise ValueError("Visitor name is required to book an appointment slot.")

        cur_status = self.frames.get_slot(slot_id, "status")
        if cur_status == "BOOKED":
            raise ValueError(f"Slot '{slot_id}' is already BOOKED.")

        spec_id = self.frames.get_slot(slot_id, "specialist_id")
        dept_id = self.frames.get_slot(spec_id, "department_id") if spec_id else None
        day = self.frames.get_slot(slot_id, "day")
        time_str = self.frames.get_slot(slot_id, "time")
        fee = self.frames.get_slot(slot_id, "fee_pkr")
        room = self.frames.get_slot(spec_id, "room") if spec_id else ""

        booking_num = len(self._bookings) + 1
        while f"APT-2026-{booking_num:04d}" in self._bookings:
            booking_num += 1
        booking_id = f"APT-2026-{booking_num:04d}"

        self._set_slot_status(slot_id, "BOOKED")
        self.facts.assert_fact("booked_slot", slot_id, booking_id, source="live_booking_engine")

        wf = self.wayfind_from_lobby(dept_id) if dept_id else None
        record = {
            "booking_id": booking_id,
            "slot_id": slot_id,
            "previous_status": cur_status,
            "visitor_name": visitor_name,
            "visitor_phone": visitor_phone.strip(),
            "notes": notes.strip(),
            "specialist_id": spec_id,
            "specialist_name": self.graph.node_label(spec_id) if spec_id else "",
            "department_id": dept_id,
            "department_name": self.graph.node_label(dept_id) if dept_id else "",
            "room": room,
            "day": day,
            "time": time_str,
            "fee_pkr": fee,
            "booked_at_utc": datetime.now(timezone.utc).isoformat(),
            "wayfinding_route": wf["route_readable"] if wf else None,
            "distance_meters": wf["distance_meters"] if wf else None,
        }
        self._bookings[booking_id] = record
        self._save_bookings_to_disk()
        return record

    def cancel_booking(self, booking_id: str) -> Dict[str, Any]:
        """Cancel a live booking and restore the slot's prior status across all KRR layers."""
        if booking_id not in self._bookings:
            raise ValueError(f"Booking '{booking_id}' not found.")
        record = self._bookings.pop(booking_id)
        slot_id = record["slot_id"]
        restore_status = record.get("previous_status") or self._original_slot_status.get(slot_id, "AVAILABLE")
        self._set_slot_status(slot_id, restore_status)
        self.facts.retract_matching(predicate="booked_slot", subject=slot_id, obj=booking_id)
        self._save_bookings_to_disk()
        return {"cancelled_booking_id": booking_id, "slot_id": slot_id, "restored_status": restore_status}

    def list_bookings(self) -> List[Dict[str, Any]]:
        return list(self._bookings.values())

    # ------------------------------------------------------------------
    # Query Answering, Multi-Hop Traversal & Desk Routing API
    # ------------------------------------------------------------------

    def find_available_slots(
        self,
        department_id: Optional[str] = None,
        service_id: Optional[str] = None,
        specialist_id: Optional[str] = None,
        day: Optional[str] = None,
        language: Optional[str] = None,
        include_booked: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Multi-hop slot lookup combining Semantic Network traversal and Frame slots:
          Department/Service -> Specialist -> AppointmentSlot
        """
        candidate_specialists: List[str] = []
        if specialist_id:
            candidate_specialists = [specialist_id]
        elif service_id:
            paths = self.graph.multi_hop_traverse(service_id, ["PERFORMED_BY"])
            candidate_specialists = [p.nodes[-1] for p in paths]
            if not candidate_specialists:
                dept_id = self.frames.get_slot(service_id, "department_id")
                if dept_id:
                    rev_paths = self.graph.multi_hop_traverse(dept_id, ["INV_BELONGS_TO_DEPT"])
                    candidate_specialists = [p.nodes[-1] for p in rev_paths]
        elif department_id:
            rev_paths = self.graph.multi_hop_traverse(department_id, ["INV_BELONGS_TO_DEPT"])
            candidate_specialists = [p.nodes[-1] for p in rev_paths]
        else:
            candidate_specialists = [n.node_id for n in self.graph.all_nodes("MedicalSpecialist")]

        results: List[Dict[str, Any]] = []
        for sp_id in candidate_specialists:
            sp_frame = self.frames.get_frame(sp_id)
            if not sp_frame:
                continue
            sp_langs = self.frames.get_slot(sp_id, "languages", [])
            if language and language.lower() not in [l.lower() for l in sp_langs]:
                continue
            sp_dept = self.frames.get_slot(sp_id, "department_id")
            slot_edges = self.graph.outgoing(sp_id, relation="HAS_APPOINTMENT_SLOT")
            for edge in slot_edges:
                sl_id = edge.target
                status = self.frames.get_slot(sl_id, "status")
                if not include_booked and status == "BOOKED":
                    continue
                sl_day = self.frames.get_slot(sl_id, "day")
                if day and day.lower() not in sl_day.lower() and "daily" not in sl_day.lower():
                    continue
                results.append(
                    {
                        "slot_id": sl_id,
                        "specialist_id": sp_id,
                        "specialist_name": sp_frame.name,
                        "specialist_title": self.frames.get_slot(sp_id, "title"),
                        "department_id": sp_dept,
                        "department_name": self.graph.node_label(sp_dept) if sp_dept else "",
                        "room": self.frames.get_slot(sp_id, "room"),
                        "day": sl_day,
                        "time": self.frames.get_slot(sl_id, "time"),
                        "status": status,
                        "fee_pkr": self.frames.get_slot(sl_id, "fee_pkr"),
                        "languages": sp_langs,
                    }
                )
        return results

    def _resolve_location_id(self, entity_id: str) -> Optional[str]:
        node = self.graph.get_node(entity_id)
        if not node:
            return None
        if node.entity_type == "HospitalLocation":
            return entity_id
        loc_edges = self.graph.outgoing(entity_id, relation="LOCATED_IN")
        if loc_edges:
            return loc_edges[0].target
        # If it's a Service or Specialist, resolve via Facility or Department
        if node.entity_type == "HealthcareService":
            fac_id = self.frames.get_slot(entity_id, "facility_id")
            if fac_id:
                return self._resolve_location_id(fac_id)
        if node.entity_type == "MedicalSpecialist":
            dept_id = self.frames.get_slot(entity_id, "department_id")
            if dept_id:
                return self._resolve_location_id(dept_id)
        return None

    def wayfind(self, start_entity_id: str, target_entity_id: str) -> Optional[Dict[str, Any]]:
        """Compute shortest weighted walking path between ANY two hospital entities via Dijkstra."""
        start_loc = self._resolve_location_id(start_entity_id)
        target_loc = self._resolve_location_id(target_entity_id)
        if not start_loc or not target_loc:
            return None

        path = self.graph.shortest_weighted_path(
            start_loc,
            target_loc,
            allowed_relations={"ADJACENT_TO", "CONNECTED_BY_ELEVATOR"},
            undirected=True,
        )
        if not path:
            return None
        return {
            "start_entity": start_entity_id,
            "start_label": self.graph.node_label(start_entity_id),
            "start_location": start_loc,
            "target_entity": target_entity_id,
            "target_label": self.graph.node_label(target_entity_id),
            "target_location": target_loc,
            "distance_meters": round(path.total_weight, 1),
            "estimated_walk_minutes": max(1, round(path.total_weight / 55.0)) if path.total_weight > 0 else 0,
            "hops": path.hops,
            "route_readable": path.format_readable(self.graph),
            "path": path.to_dict(self.graph),
        }

    def wayfind_from_lobby(self, target_entity_id: str) -> Optional[Dict[str, Any]]:
        """Compute shortest weighted walking path from LOC_MAIN_LOBBY via Dijkstra."""
        return self.wayfind("LOC_MAIN_LOBBY", target_entity_id)

    def multi_hop_query(
        self, start_id: str, relation_chain: List[str]
    ) -> List[Dict[str, Any]]:
        """Execute a multi-hop relational traversal and return readable dicts."""
        paths = self.graph.multi_hop_traverse(start_id, relation_chain)
        return [p.to_dict(self.graph) for p in paths]

    def resolve_query_target(self, query_text: str) -> Dict[str, Optional[str]]:
        """Word-boundary structured resolver for explicit services, facilities, and departments."""
        q = query_text.lower()
        target_service = None
        target_department = None
        target_facility = None

        service_patterns = [
            (r"\bmri\b|\bmagnetic resonance\b", "SVC_MRI"),
            (r"\bct scan\b|\bcomputed tomography\b", "SVC_CT_SCAN"),
            (r"\bultrasound\b|\bsonography\b|\bultrasonography\b", "SVC_ULTRASOUND"),
            (r"\bx-?ray\b|\bradiography\b", "SVC_XRAY"),
            (r"\becg\b|\belectrocardiogra", "SVC_ECG"),
            (r"\becho(cardiogra|gram)?\b", "SVC_ECHO"),
            (r"\beeg\b|\belectroencephalogra", "SVC_EEG"),
            (r"\bvaccin\w*\b|\bimmuniz\w*\b", "SVC_VACCINATION"),
            (r"\bphysio(therapy)?\b|\bphysical therapy\b|\brehab(ilitation)?\b", "SVC_PHYSIOTHERAPY"),
            (r"\bchemo(therapy)?\b|\binfusion\b", "SVC_CHEMOTHERAPY"),
            (r"\bradiotherapy\b|\bradiation therapy\b", "SVC_RADIOTHERAPY"),
            (r"\bblood test\b|\bblood work\b|\bblood panel\b|\bcbc\b", "SVC_BLOOD_TEST"),
            (r"\bendoscopy\b|\bcolonoscopy\b", "SVC_ENDOSCOPY"),
            (r"\beye exam\w*\b|\bvision test\w*\b|\beye checkup\b|\bvision check\b", "SVC_EYE_EXAM"),
            (r"\bhearing test\b|\bhearing eval\w*\b|\baudiometry\b", "SVC_AUDIOMETRY"),
            (r"\bprenatal\b|\bantenatal\b|\bpostnatal\b", "SVC_PRENATAL_CHECK"),
        ]
        for pat, sid in service_patterns:
            if re.search(pat, q):
                target_service = sid
                target_department = self.frames.get_slot(sid, "department_id")
                break

        facility_patterns = [
            (r"\bnicu\b|\bneonatal intensive\b", "FAC_NICU"),
            (r"\bicu\b|\bintensive care\b", "FAC_ICU"),
            (r"\bpharmacy\b|\bchemist\b", "FAC_PHARMACY_247"),
            (r"\bblood bank\b|\bdonate blood\b|\bblood donor\b", "FAC_BLOOD_BANK"),
            (r"\boperating theater\b|\boperation theatre\b", "FAC_OPERATING_THEATER"),
            (r"\bcentral lab\b|\blaboratory\b|\bpathology lab\b", "FAC_CENTRAL_LAB"),
            (r"\bimaging suite\b", "FAC_IMAGING_SUITE"),
            (r"\brehab(ilitation)? center\b", "FAC_REHAB_CENTER"),
        ]
        for pat, fid in facility_patterns:
            if re.search(pat, q):
                target_facility = fid
                break

        if not target_department:
            target_department = self.guardrail.match_topic_department(q)

        return {
            "target_service": target_service,
            "target_department": target_department,
            "target_facility": target_facility,
        }

    def _build_plain_english_summary(
        self,
        context: Dict[str, Any],
        assessment: Any,
        ml_pred: Dict[str, Any],
        final_dept: Optional[str],
        resolved_service: Optional[str],
        resolved_facility: Optional[str],
        wayfinding: Optional[Dict[str, Any]],
        dept_frame_info: Optional[Dict[str, Any]],
        result: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        """
        Generate a crystal-clear side-by-side table pairing natural English sentences
        (what the visitor should actually do) with the exact Knowledge Base proof
        (Frames, Facts, Semantic Graph, ML Router, and Fired Rules).
        """
        rows: List[Dict[str, str]] = []
        fired_map = {rf.rule_id: rf for rf in result["trace"]}
        src_lbl = assessment.detection_source

        # 1. Safety & Intent Check
        intent_name = ml_pred.get("intent", "ROUTINE_ROUTING")
        intent_pct = f"{round(float(ml_pred.get('intent_confidence', 0.0)) * 100)}%"
        if assessment.is_emergency_red_flag:
            rows.append(
                {
                    "topic": "Emergency Safety Alert",
                    "plain_english": (
                        "This sounds like an urgent medical emergency. Please skip all regular counters "
                        "and go immediately to the 24/7 Emergency Department at Block A, Ground Floor "
                        "(Entrance E1), or alert the nearest triage nurse right away."
                    ),
                    "knowledge_base": (
                        f"Guardrail: EMERGENCY_DESK_REDIRECT ({src_lbl}) | "
                        f"Rule R01 (Priority 100) | ML Intent: {intent_name} ({intent_pct})"
                    ),
                }
            )
        elif assessment.is_diagnostic_request:
            dept_lbl = self.graph.node_label(final_dept) if final_dept else "General Internal Medicine"
            rows.append(
                {
                    "topic": "Non-Diagnostic Policy",
                    "plain_english": (
                        f"This information desk cannot diagnose diseases, interpret medical reports, or "
                        f"prescribe medicines. Instead, we have safely directed you to the {dept_lbl} "
                        f"department so a licensed doctor can examine you properly."
                    ),
                    "knowledge_base": (
                        f"Guardrail: DECLINE_DIAGNOSIS_AND_ROUTE ({src_lbl}) | "
                        f"Rule R02 (Priority 95) | Root Frame Slot: non_diagnostic_desk_only=True | "
                        f"ML Intent: {intent_name} ({intent_pct})"
                    ),
                }
            )
        else:
            rows.append(
                {
                    "topic": "Safety Check",
                    "plain_english": (
                        "Your request is a standard hospital information inquiry. Our system is guiding you "
                        "administratively to the right department, directions, and appointment slots."
                    ),
                    "knowledge_base": (
                        f"Guardrail: PROCEED_ROUTING ({src_lbl}) | "
                        f"ML Intent: {intent_name} ({intent_pct})"
                    ),
                }
            )

        # 2. Where to Go (Department / Service / Facility)
        if final_dept and dept_frame_info:
            dname = dept_frame_info["name"]
            slots_d = dept_frame_info["slots"]
            qid = dept_frame_info.get("wikidata_qid") or "N/A"
            svc_part = (
                f" for your {self.graph.node_label(resolved_service)}"
                if resolved_service
                else ""
            )
            hours_part = "It operates 24/7." if slots_d.get("open_24_7") else "Standard OPD hours are Mon–Sat, 08:00–17:00."
            ml_d_pct = f"{round(float(ml_pred.get('department_confidence', 0.0)) * 100)}%"
            kb_bits = [f"Frame {final_dept} (Wikidata {qid})"]
            if resolved_service:
                kb_bits.append(f"Frame {resolved_service}")
            if ml_pred.get("model_active") and ml_pred.get("predicted_department"):
                kb_bits.append(f"ML Router ({self.graph.node_label(ml_pred['predicted_department'])} {ml_d_pct})")
            rows.append(
                {
                    "topic": "Where to Go",
                    "plain_english": (
                        f"Please go to the {dname} Department{svc_part}, located in {slots_d.get('block')}, "
                        f"{slots_d.get('floor')} (Rooms {slots_d.get('room_range')}). {hours_part}"
                    ),
                    "knowledge_base": " + ".join(kb_bits),
                }
            )
        elif resolved_facility and self.frames.has_frame(resolved_facility):
            fmat = self.frames.materialize_frame(resolved_facility)
            rows.append(
                {
                    "topic": "Destination Facility",
                    "plain_english": (
                        f"Please proceed to {fmat['name']} at {fmat['slots'].get('room')}. "
                        f"Visiting / operating hours: {fmat['slots'].get('visiting_hours')}."
                    ),
                    "knowledge_base": f"Frame {resolved_facility} (Wikidata {fmat.get('wikidata_qid') or 'N/A'})",
                }
            )

        # 3. Walking Directions (Dijkstra)
        if wayfinding:
            hops = wayfinding["hops"]
            hop_word = "hop" if hops == 1 else "hops"
            dist = wayfinding["distance_meters"]
            mins = wayfinding["estimated_walk_minutes"]
            uses_elev = any("ELEVATOR" in e.get("relation", "") for e in wayfinding["path"]["edges"])
            elev_txt = "using the main elevator bank" if uses_elev else "along the flat Ground Floor corridor (no stairs or elevator needed)"
            rows.append(
                {
                    "topic": "Walking Directions",
                    "plain_english": (
                        f"Starting from {wayfinding['start_label']}, walk {dist} meters (about {mins} "
                        f"{'minute' if mins == 1 else 'minutes'}) {elev_txt} to reach {wayfinding['target_label']}."
                    ),
                    "knowledge_base": (
                        f"Semantic Network (Dijkstra Shortest Path, {hops} {hop_word}, {dist}m) | "
                        f"{wayfinding['start_location']} -> {wayfinding['target_location']}"
                    ),
                }
            )

        # 4. Senior / Pediatric / Wheelchair Accessibility
        acc_sentences: List[str] = []
        acc_kb: List[str] = []
        if "R03" in fired_map:
            age = context.get("visitor_age")
            acc_sentences.append(
                f"Because the visitor is {age} years old (under 18), parent/guardian check-in is required."
            )
            acc_kb.append("Rule R03 (Pediatric Policy)")
        if "R04" in fired_map:
            age = context.get("visitor_age")
            acc_sentences.append(
                f"Because the visitor is {age} years old (65+), Senior Citizen Fast-Track registration is enabled at Priority Counter P1."
            )
            acc_kb.append("Rule R04 (Senior Priority)")
        if "R05" in fired_map:
            is_flat = any("RAMP_M1_GROUND_FLOOR_FLAT" in df for df in result["derived_facts"])
            if is_flat:
                acc_sentences.append(
                    "Step-free wheelchair access is verified via the Main Lobby Ramp (Entrance M1) directly along the Ground Floor (no elevator needed), with a free wheelchair escort available."
                )
            else:
                acc_sentences.append(
                    "Step-free wheelchair access is verified via Main Lobby Ramp (Entrance M1) and Central Medical Elevator Bank E-Main, with a free wheelchair escort available."
                )
            acc_kb.append("Rule R05 + Inherited Frame Slot wheelchair_accessible=True (from HospitalEntity)")
        if acc_sentences:
            rows.append(
                {
                    "topic": "Priority & Accessibility",
                    "plain_english": " ".join(acc_sentences),
                    "knowledge_base": " -> ".join(acc_kb),
                }
            )

        # 5. Referral, Walk-In & After-Hours Policy
        pol_sentences: List[str] = []
        pol_kb: List[str] = []
        if "R06" in fired_map and final_dept:
            pol_sentences.append(
                f"{self.graph.node_label(final_dept)} requires a doctor's referral slip. If you do not have one yet, please check in at General Internal Medicine (Block B, Floor 1) first."
            )
            _, ref_prov = self.frames.get_slot_with_provenance(final_dept, "referral_required")
            pol_kb.append(f"Rule R06 + Frame {final_dept}.referral_required=True ({ref_prov['resolution']} from {ref_prov['source_frame']})")
        if "R07" in fired_map and final_dept:
            accepts_w = bool(self.frames.get_slot(final_dept, "accepts_walkin", False))
            if accepts_w:
                pol_sentences.append(f"{self.graph.node_label(final_dept)} accepts same-day walk-in visitors (collect a token at Block Reception).")
            else:
                pol_sentences.append(f"{self.graph.node_label(final_dept)} does not accept routine walk-ins — please book an appointment slot below.")
            pol_kb.append(f"Rule R07 + Frame slot accepts_walkin={accepts_w}")
        if "R08" in fired_map:
            hr = context.get("visit_hour")
            pol_sentences.append(
                f"Since your visit time ({hr:02d}:00) is outside standard 08:00–17:00 OPD hours, only 24/7 units (Emergency, 24/7 Pharmacy, On-Call Radiology/Lab) operate at that hour."
            )
            pol_kb.append(f"Rule R08 (After-Hours Check) + Frame slot open_24_7")
        if pol_sentences:
            rows.append(
                {
                    "topic": "Referral & Desk Rules",
                    "plain_english": " ".join(pol_sentences),
                    "knowledge_base": " | ".join(pol_kb),
                }
            )

        # 6. Matched Appointment Slots & Live Demon
        slots_list = result.get("recommended_slots", [])
        if slots_list and not assessment.is_emergency_red_flag:
            top = slots_list[0]
            visit_hr = context.get("visit_hour")
            time_prefix = ""
            if top.get("schedule_note"):
                time_prefix = f"Note ({top['schedule_note']}): "
            elif visit_hr is not None and top.get("alternate_day"):
                time_prefix = f"At {visit_hr:02d}:00, your requested day's earlier slot has passed — "
            demon_cnt = dept_frame_info["slots"].get("available_slot_count") if dept_frame_info else len(slots_list)
            rows.append(
                {
                    "topic": "Recommended Appointment",
                    "plain_english": (
                        f"{time_prefix}Best matching slot is with {top['specialist_name']} in Room {top['room']} "
                        f"on {top['day']} ({top['time']}, {top['status']}, Fee: PKR {top['fee_pkr']}). "
                        f"You can click 'Book Slot' below to reserve it live right now."
                    ),
                    "knowledge_base": (
                        f"Multi-Hop Graph (Service/Dept -> PERFORMED_BY -> HAS_APPOINTMENT_SLOT) + Rule R10 | "
                        f"Live if_needed Demon: available_slot_count={demon_cnt}"
                    ),
                }
            )
        elif "R16" in fired_map:
            rows.append(
                {
                    "topic": "Booked Doctor Fallback",
                    "plain_english": (
                        f"Your requested doctor has no open slots on that day, so we automatically checked peer "
                        f"specialists in the same department and suggested the best available colleague below."
                    ),
                    "knowledge_base": "Rule R16 (Specialist Fallback) + Graph Edge BELONGS_TO_DEPT",
                }
            )

        # 7. Language Support
        if "R15" in fired_map:
            lang = context.get("preferred_language")
            direct_lang = any(
                lang and lang.lower() in [l.lower() for l in s.get("languages", [])]
                for s in slots_list
            )
            if direct_lang:
                eng = f"Good news: we matched you with a specialist who speaks {lang} directly."
            else:
                eng = (
                    f"No specialist in this clinic directly speaks {lang}, so we kept the open slot available "
                    f"and assigned our free Hospital Interpreter Service at the Main Desk to assist you."
                )
            rows.append(
                {
                    "topic": "Language Support",
                    "plain_english": eng,
                    "knowledge_base": f"Rule R15 + FactBase predicate speaks_language(?specialist, '{lang}')",
                }
            )

        # 8. Insurance Check
        if "R11" in fired_map:
            ins = context.get("insurance_provider")
            verified = "INSURANCE_VERIFIED" in result["policy_flags"]
            rows.append(
                {
                    "topic": "Insurance & Billing",
                    "plain_english": (
                        f"{ins} is approved on our cashless hospital panel — please show your policy card at Insurance Counter I-2 in the Main Lobby."
                        if verified
                        else f"{ins} is not on our direct cashless panel — please collect reimbursement receipts from Billing Desk B-1 in the Main Lobby."
                    ),
                    "knowledge_base": f"Rule R11 + FactBase query accepts_insurance(_, '{ins}') -> {verified}",
                }
            )

        # 9. Preparation, Early Check-In & Sequencing
        prep_sentences: List[str] = []
        prep_kb: List[str] = []
        if "R09" in fired_map and resolved_service:
            prep_txt = self.frames.get_slot(resolved_service, "prep_instructions", "")
            prep_sentences.append(f"Preparation for {self.graph.node_label(resolved_service)}: {prep_txt}")
            prep_kb.append(f"Rule R09 + Frame {resolved_service}.prep_instructions")
        if "R20" in fired_map:
            prep_sentences.append("Please arrive 20 minutes early at Block Reception for registration.")
            prep_kb.append("Rule R20 (DiagnosticProcedure / LIMITED slot)")
        if "R22" in fired_map and resolved_service:
            prep_sentences.append(
                f"Complete your {self.graph.node_label(resolved_service)} first (allow 45–60 minutes for report generation) before seeing your specialist."
            )
            prep_kb.append("Rule R22 (Multi-Service Sequencing)")
        if "R21" in fired_map:
            prep_sentences.append("Bring the child's previous vaccination card (Immunization Clinic Room B-204, Mon–Sat 09:00–14:00).")
            prep_kb.append("Rule R21 (Pediatric Immunization)")
        if prep_sentences:
            rows.append(
                {
                    "topic": "Preparation & Timing",
                    "plain_english": " ".join(prep_sentences),
                    "knowledge_base": " | ".join(prep_kb),
                }
            )

        # 10. Special Facility / Support Units (ICU, Blood Bank, Pharmacy, Rehab, Lab)
        fac_sentences: List[str] = []
        fac_kb: List[str] = []
        if "R17" in fired_map:
            fac_id = resolved_facility or "FAC_ICU"
            hrs = self.frames.get_slot(fac_id, "visiting_hours", "11:00–13:00 and 17:00–19:00")
            max_v = self.frames.get_slot(fac_id, "max_visitors_per_bed", 2)
            fac_sentences.append(
                f"For {self.graph.node_label(fac_id)}, visiting hours are {hrs} (max {max_v} visitors per patient). Please collect a Visitor Pass from Security Desk S1."
            )
            fac_kb.append(f"Rule R17 + Frame {fac_id} (CriticalCareUnit)")
        if "R18" in fired_map:
            fac_sentences.append(
                "The Blood Bank & Donor Center is in Block C, Ground Floor (Room C-04) — open 24/7 for cross-matching and 08:00–20:00 for donors (bring Photo ID)."
            )
            fac_kb.append("Rule R18 + Frame FAC_BLOOD_BANK")
        if result["support_facilities"] and not fac_sentences:
            supp_names = ", ".join(
                f"{self.graph.node_label(f)} ({self.frames.get_slot(f, 'room')})"
                for f in result["support_facilities"]
            )
            fac_sentences.append(f"Helpful nearby support units linked to your visit: {supp_names}.")
            supp_rules = [r for r in ("R12", "R13", "R14", "R19") if r in fired_map]
            fac_kb.append(
                f"Graph Edge REFERS_TO_SUPPORT + Rules {', '.join(supp_rules) if supp_rules else 'Support Links'}"
            )
        if fac_sentences:
            rows.append(
                {
                    "topic": "Support & Facility Guide",
                    "plain_english": " ".join(fac_sentences),
                    "knowledge_base": " | ".join(fac_kb),
                }
            )

        return rows

    def route_visitor(
        self,
        query_text: str = "",
        target_department: Optional[str] = None,
        target_service: Optional[str] = None,
        target_facility: Optional[str] = None,
        preferred_specialist: Optional[str] = None,
        visitor_age: Optional[int] = None,
        wheelchair_needed: bool = False,
        has_referral: Optional[bool] = None,
        walk_in: bool = False,
        visit_hour: Optional[int] = None,
        preferred_day: Optional[str] = None,
        preferred_language: Optional[str] = None,
        insurance_provider: Optional[str] = None,
        visiting_inpatient: bool = False,
        needs_followup_consultation: bool = False,
        is_emergency: bool = False,
        start_location: str = "LOC_MAIN_LOBBY",
    ) -> Dict[str, Any]:
        """
        End-to-end Neuro-Symbolic Hospital Information Desk routing pipeline:
        1. Trained ML/NLP multi-task prediction + NLU entity extraction
        2. Neuro-Symbolic non-diagnostic safety guardrail verification
        3. Hybrid entity resolution (explicit params > symbolic > ML)
        4. Forward-chaining Rule Engine execution (22 rules)
        5. Dijkstra wayfinding from start_location (default Main Lobby)
        6. Structured explanation, ML confidence & provenance report.
        """
        # 1. Trained ML/NLP inference & structured NLU extraction
        ml_pred = self.ml_router.predict(query_text) if query_text else self.ml_router.predict("")
        nlu = ml_pred.get("extracted_entities", {})

        # Fill unspecified context parameters from NLU extraction
        eff_age = visitor_age if visitor_age is not None else nlu.get("visitor_age")
        eff_day = preferred_day or nlu.get("preferred_day")
        eff_lang = preferred_language or nlu.get("preferred_language")
        eff_hour = visit_hour if visit_hour is not None else nlu.get("visit_hour")
        eff_ins = insurance_provider or nlu.get("insurance_provider")
        eff_spec = preferred_specialist or nlu.get("preferred_specialist")
        eff_wc = bool(wheelchair_needed or nlu.get("wheelchair_needed", False))
        eff_walkin = bool(walk_in or nlu.get("walk_in", False))
        eff_ref = bool(has_referral) if has_referral is not None else bool(nlu.get("has_referral", False))
        eff_inpatient = bool(visiting_inpatient or nlu.get("visiting_inpatient", False))
        eff_followup = bool(needs_followup_consultation or nlu.get("needs_followup_consultation", False))

        # 2. Neuro-Symbolic Safety Guardrail
        assessment = self.guardrail.assess(query_text, ml_prediction=ml_pred)
        if is_emergency and not assessment.is_emergency_red_flag:
            assessment.is_emergency_red_flag = True
            assessment.safe_action = "EMERGENCY_DESK_REDIRECT"
            assessment.recommended_routing_department = "DEPT_EMERGENCY"
            assessment.matched_patterns.append("explicit_emergency_flag")
            assessment.policy_notice = (
                "NON-DIAGNOSTIC EMERGENCY ROUTING NOTICE: Urgent emergency flag is active. "
                "Please proceed immediately to the Emergency Department (Ground Floor, Block A, "
                "Entrance E1, open 24/7) or alert the on-duty triage nurse."
            )
        inferred = self.resolve_query_target(query_text) if query_text else {}

        # 3. Hybrid Target Resolution (explicit dropdown overrides > emergency > symbolic > ML)
        resolved_facility = target_facility or inferred.get("target_facility") or nlu.get("target_facility")
        resolved_service = target_service or inferred.get("target_service") or ml_pred.get("predicted_service")

        if is_emergency or assessment.is_emergency_red_flag:
            resolved_dept = "DEPT_EMERGENCY"
            resolved_service = target_service  # don't distract emergency with routine service
        else:
            sym_service_dept = (
                self.frames.get_slot(inferred["target_service"], "department_id")
                if inferred.get("target_service") and self.frames.has_frame(inferred["target_service"])
                else None
            )
            explicit_service_dept = (
                self.frames.get_slot(target_service, "department_id")
                if target_service and self.frames.has_frame(target_service)
                else None
            )
            explicit_spec_dept = (
                self.frames.get_slot(preferred_specialist, "department_id")
                if preferred_specialist and self.frames.has_frame(preferred_specialist)
                else None
            )
            spec_dept = (
                self.frames.get_slot(eff_spec, "department_id")
                if eff_spec and self.frames.has_frame(eff_spec)
                else None
            )
            # Neuro-Symbolic Consistency Filter: reject ML predicting DEPT_PEDIATRICS for adults (age >= 18)
            ml_dept = ml_pred.get("predicted_department")
            ml_dept_conf = float(ml_pred.get("department_confidence", 0.0))
            if ml_dept == "DEPT_PEDIATRICS" and eff_age is not None and eff_age >= 18:
                ml_dept = None
                ml_dept_conf = 0.0
                for cand in ml_pred.get("top_departments", []):
                    if cand["department_id"] != "DEPT_PEDIATRICS" and cand["confidence"] >= 0.15:
                        ml_dept = cand["department_id"]
                        ml_dept_conf = float(cand["confidence"])
                        break

            # Explicit UI dropdown overrides (target_department / preferred_specialist / target_facility) always win!
            if target_department:
                resolved_dept = target_department
                if resolved_service and not target_service:
                    svc_d = self.frames.get_slot(resolved_service, "department_id") if self.frames.has_frame(resolved_service) else None
                    if svc_d != resolved_dept:
                        resolved_service = None
            elif explicit_service_dept:
                resolved_dept = explicit_service_dept
            elif explicit_spec_dept:
                resolved_dept = explicit_spec_dept
                if resolved_service and not target_service:
                    svc_d = self.frames.get_slot(resolved_service, "department_id") if self.frames.has_frame(resolved_service) else None
                    if svc_d != resolved_dept:
                        resolved_service = None
            elif target_facility and not query_text.strip():
                resolved_dept = None
                resolved_service = None
            elif sym_service_dept:
                resolved_dept = sym_service_dept
            elif spec_dept:
                resolved_dept = spec_dept
            elif inferred.get("target_department") and ml_dept_conf < 0.65:
                resolved_dept = inferred.get("target_department")
            elif ml_dept and ml_dept_conf >= 0.42 and not (resolved_facility and not query_text.strip()):
                resolved_dept = ml_dept
            else:
                resolved_dept = (
                    inferred.get("target_department")
                    or ml_dept
                    or assessment.recommended_routing_department
                )

            # Align ML-predicted service with resolved_dept if they disagree
            if resolved_service and not target_service and not inferred.get("target_service"):
                svc_dept = self.frames.get_slot(resolved_service, "department_id") if self.frames.has_frame(resolved_service) else None
                if resolved_dept and svc_dept and svc_dept != resolved_dept:
                    resolved_service = None

            # Pure facility queries (e.g., "Where is the blood bank?" or "Visiting ICU")
            if resolved_facility in ("FAC_BLOOD_BANK", "FAC_ICU", "FAC_NICU", "FAC_PHARMACY_247") and not target_department and not inferred.get("target_department") and not inferred.get("target_service") and not spec_dept:
                if ml_dept_conf < 0.55:
                    resolved_dept = None

        context = {
            "query_text": query_text,
            "target_department": resolved_dept,
            "target_service": resolved_service,
            "target_facility": resolved_facility,
            "preferred_specialist": eff_spec,
            "visitor_age": eff_age,
            "wheelchair_needed": eff_wc,
            "has_referral": eff_ref,
            "walk_in": eff_walkin,
            "visit_hour": eff_hour,
            "preferred_day": eff_day,
            "preferred_language": eff_lang,
            "insurance_provider": eff_ins,
            "visiting_inpatient": eff_inpatient,
            "needs_followup_consultation": eff_followup,
            "is_emergency": is_emergency,
            "guardrail_diagnostic": assessment.is_diagnostic_request,
            "guardrail_emergency": assessment.is_emergency_red_flag,
        }

        result = self.rules.run(context, self)

        final_dept = (
            result["recommended_departments"][0]
            if result["recommended_departments"]
            else result.get("target_department")
        )
        if final_dept and final_dept not in result["recommended_departments"]:
            result["recommended_departments"].insert(0, final_dept)

        wayfinding_target = resolved_facility or final_dept
        wayfinding = self.wayfind(start_location, wayfinding_target) if wayfinding_target else None

        dept_frame_info = (
            self.frames.materialize_frame(final_dept)
            if final_dept and self.frames.has_frame(final_dept)
            else None
        )

        # Enrich ML top_departments with human-readable labels
        enriched_top_depts = [
            {
                "department_id": item["department_id"],
                "department_name": self.graph.node_label(item["department_id"]),
                "confidence": item["confidence"],
            }
            for item in ml_pred.get("top_departments", [])
        ]

        plain_english_summary = self._build_plain_english_summary(
            context=context,
            assessment=assessment,
            ml_pred=ml_pred,
            final_dept=final_dept,
            resolved_service=resolved_service,
            resolved_facility=resolved_facility,
            wayfinding=wayfinding,
            dept_frame_info=dept_frame_info,
            result=result,
        )

        return {
            "query_text": query_text,
            "plain_english_summary": plain_english_summary,
            "ml_analysis": {
                "model_active": ml_pred.get("model_active", False),
                "intent": ml_pred.get("intent"),
                "intent_confidence": ml_pred.get("intent_confidence", 0.0),
                "intent_probabilities": ml_pred.get("intent_probabilities", {}),
                "predicted_department": ml_pred.get("predicted_department"),
                "predicted_department_name": (
                    self.graph.node_label(ml_pred["predicted_department"])
                    if ml_pred.get("predicted_department")
                    else None
                ),
                "department_confidence": ml_pred.get("department_confidence", 0.0),
                "top_departments": enriched_top_depts,
                "predicted_service": ml_pred.get("predicted_service"),
                "predicted_service_name": (
                    self.graph.node_label(ml_pred["predicted_service"])
                    if ml_pred.get("predicted_service")
                    else None
                ),
                "service_confidence": ml_pred.get("service_confidence", 0.0),
                "extracted_entities": nlu,
            },
            "guardrail": {
                "safe_action": assessment.safe_action,
                "is_diagnostic_request": assessment.is_diagnostic_request,
                "is_emergency_red_flag": assessment.is_emergency_red_flag,
                "detection_source": assessment.detection_source,
                "matched_patterns": assessment.matched_patterns,
                "policy_notice": assessment.policy_notice,
            },
            "routing": {
                "primary_department_id": final_dept,
                "primary_department_name": self.graph.node_label(final_dept) if final_dept else None,
                "recommended_departments": [
                    {"id": d, "name": self.graph.node_label(d)} for d in result["recommended_departments"]
                ],
                "target_service": {
                    "id": resolved_service,
                    "name": self.graph.node_label(resolved_service),
                }
                if resolved_service
                else None,
                "target_facility": {
                    "id": resolved_facility,
                    "name": self.graph.node_label(resolved_facility),
                }
                if resolved_facility
                else None,
                "support_facilities": [
                    {
                        "id": f,
                        "name": self.graph.node_label(f),
                        "room": self.frames.get_slot(f, "room"),
                    }
                    for f in result["support_facilities"]
                ],
                "wayfinding": wayfinding,
                "available_slots": result["recommended_slots"],
                "department_frame_summary": {
                    "block": dept_frame_info["slots"].get("block"),
                    "floor": dept_frame_info["slots"].get("floor"),
                    "room_range": dept_frame_info["slots"].get("room_range"),
                    "open_24_7": dept_frame_info["slots"].get("open_24_7"),
                    "referral_required": dept_frame_info["slots"].get("referral_required"),
                    "accepts_walkin": dept_frame_info["slots"].get("accepts_walkin"),
                    "wheelchair_accessible": dept_frame_info["slots"].get("wheelchair_accessible"),
                    "available_slot_count": dept_frame_info["slots"].get("available_slot_count"),
                }
                if dept_frame_info
                else None,
            },
            "reasoning": {
                "fired_rules": [
                    {
                        "rule_id": rf.rule_id,
                        "rule_name": rf.rule_name,
                        "category": rf.category,
                        "priority": rf.priority,
                        "explanation": rf.explanation,
                    }
                    for rf in result["trace"]
                ],
                "policy_flags": result["policy_flags"],
                "derived_facts": result["derived_facts"],
                "advisories": result["advisories"],
            },
        }

    # ------------------------------------------------------------------
    # Graph Visualization, Fact Search & ML Report Helpers
    # ------------------------------------------------------------------

    def get_graph_visualization_data(
        self, focus_node: str = "DEPT_CARDIOLOGY", hops: int = 2
    ) -> Dict[str, Any]:
        """Return k-hop neighborhood nodes & edges for interactive SVG graph rendering."""
        if not self.graph.get_node(focus_node):
            focus_node = "DEPT_CARDIOLOGY"
        node_ids, edges = self.graph.get_k_hop_neighborhood(focus_node, k=max(1, min(hops, 3)))
        # Exclude ConceptClass clutter when neighborhood gets huge
        nodes_out = []
        kept_ids = set()
        for nid in sorted(node_ids):
            n = self.graph.get_node(nid)
            if not n:
                continue
            if n.entity_type == "ConceptClass" and nid != focus_node and len(node_ids) > 22:
                continue
            kept_ids.add(nid)
            nodes_out.append(
                {
                    "id": n.node_id,
                    "label": n.label,
                    "type": n.entity_type,
                    "is_focus": n.node_id == focus_node,
                }
            )
        edges_out = [
            {
                "source": e.source,
                "target": e.target,
                "relation": e.relation,
                "weight": e.weight,
            }
            for e in edges
            if e.source in kept_ids and e.target in kept_ids
        ]
        return {"focus_node": focus_node, "hops": hops, "nodes": nodes_out, "edges": edges_out}

    def get_floorplan_data(self) -> Dict[str, Any]:
        """Return hospital floorplan locations and physical links for interactive map rendering."""
        return {
            "locations": self.raw_data.get("locations", []),
            "links": self.raw_data.get("location_links", []),
            "departments": [
                {
                    "id": d["id"],
                    "name": d["name"],
                    "location_id": d["location_id"],
                    "block": d["block"],
                    "floor": d["floor"],
                    "room_range": d["room_range"],
                }
                for d in self.raw_data.get("departments", [])
            ],
            "facilities": [
                {
                    "id": f["id"],
                    "name": f["name"],
                    "location_id": f["location_id"],
                    "room": f["room"],
                }
                for f in self.raw_data.get("facilities", [])
            ],
        }

    def get_ml_evaluation_report(self) -> Optional[Dict[str, Any]]:
        if not DEFAULT_EVAL_REPORT_PATH.exists():
            return None
        try:
            return json.loads(DEFAULT_EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None

    def export_rules_csv(self, output_path: Optional[Path] = None) -> Path:
        out = output_path or (PROJECT_ROOT / "outputs" / "tables" / "rules_catalog.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        catalog = self.rules.export_catalog()
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["rule_id", "name", "category", "priority", "if_condition", "then_action"],
            )
            writer.writeheader()
            writer.writerows(catalog)
        return out

    def summary_stats(self) -> Dict[str, Any]:
        return {
            "facts": self.facts.stats(),
            "frames": self.frames.stats(),
            "semantic_network": self.graph.stats(),
            "rules_count": len(self.rules.rules),
            "ml_model_loaded": self.ml_router.is_loaded,
            "ml_summary": self.ml_router.metadata,
            "active_bookings": len(self._bookings),
        }
