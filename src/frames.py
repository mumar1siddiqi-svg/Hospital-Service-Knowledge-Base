"""
Frame-Based Knowledge Representation & Inheritance System (KRR-A02).

Implements Marvin Minsky's Frame paradigm for hospital entities:
- Class frames and Instance frames
- Named slots with facets: value, default, value_type, domain, cardinality,
  if_needed (procedural attachment / demon), if_added (validation demon)
- Single & multiple inheritance (IS-A / INSTANCE-OF) with slot overriding
  and full provenance explanation traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


DemonFn = Callable[["FrameSystem", "Frame", str], Any]


@dataclass
class Slot:
    """A structured attribute inside a Frame, enriched with KRR facets."""

    name: str
    value: Any = None
    default: Any = None
    value_type: Optional[str] = None
    domain: Optional[List[Any]] = None
    cardinality: str = "single"  # "single" or "multiple"
    override_allowed: bool = True
    if_needed: Optional[DemonFn] = None
    if_added: Optional[Callable[[Any], bool]] = None
    description: str = ""

    def has_direct_value(self) -> bool:
        return self.value is not None

    def has_default(self) -> bool:
        return self.default is not None


@dataclass
class Frame:
    """Represents a conceptual class or concrete hospital entity instance."""

    frame_id: str
    name: str
    frame_type: str = "INSTANCE"  # "CLASS" or "INSTANCE"
    parents: List[str] = field(default_factory=list)
    slots: Dict[str, Slot] = field(default_factory=dict)
    description: str = ""
    wikidata_qid: Optional[str] = None

    def set_slot(
        self,
        slot_name: str,
        value: Any = None,
        default: Any = None,
        value_type: Optional[str] = None,
        domain: Optional[List[Any]] = None,
        cardinality: str = "single",
        override_allowed: bool = True,
        if_needed: Optional[DemonFn] = None,
        if_added: Optional[Callable[[Any], bool]] = None,
        description: str = "",
    ) -> None:
        if if_added is not None and value is not None:
            if not if_added(value):
                raise ValueError(
                    f"if_added demon rejected value {value!r} for {self.frame_id}.{slot_name}"
                )
        if domain is not None and value is not None:
            vals = value if isinstance(value, list) else [value]
            for v in vals:
                if v not in domain:
                    raise ValueError(
                        f"Value {v!r} outside allowed domain {domain} for {self.frame_id}.{slot_name}"
                    )
        self.slots[slot_name] = Slot(
            name=slot_name,
            value=value,
            default=default,
            value_type=value_type,
            domain=domain,
            cardinality=cardinality,
            override_allowed=override_allowed,
            if_needed=if_needed,
            if_added=if_added,
            description=description,
        )


class FrameSystem:
    """
    Manages the hierarchy of hospital frames, supporting inheritance,
    slot overriding, default facets, procedural demons, and explanation traces.
    """

    def __init__(self) -> None:
        self._frames: Dict[str, Frame] = {}

    def add_frame(self, frame: Frame) -> Frame:
        self._frames[frame.frame_id] = frame
        return frame

    def get_frame(self, frame_id: str) -> Optional[Frame]:
        return self._frames.get(frame_id)

    def has_frame(self, frame_id: str) -> bool:
        return frame_id in self._frames

    def all_frames(self, frame_type: Optional[str] = None) -> List[Frame]:
        if frame_type is None:
            return list(self._frames.values())
        return [f for f in self._frames.values() if f.frame_type == frame_type]

    def get_ancestors(self, frame_id: str) -> List[str]:
        """
        Return ordered ancestor frame IDs using breadth-first/left-to-right
        precedence while avoiding cycles (supports multiple inheritance).
        """
        if frame_id not in self._frames:
            return []
        visited: List[str] = []
        queue: List[str] = list(self._frames[frame_id].parents)
        seen = {frame_id}
        while queue:
            curr = queue.pop(0)
            if curr in seen or curr not in self._frames:
                continue
            seen.add(curr)
            visited.append(curr)
            queue.extend(self._frames[curr].parents)
        return visited

    def is_a(self, frame_id: str, ancestor_id: str) -> bool:
        """True if frame_id equals ancestor_id or inherits from ancestor_id."""
        if frame_id == ancestor_id:
            return True
        return ancestor_id in self.get_ancestors(frame_id)

    def instances_of(self, class_id: str) -> List[Frame]:
        """Return all INSTANCE frames that inherit from class_id."""
        return [
            f
            for f in self._frames.values()
            if f.frame_type == "INSTANCE" and self.is_a(f.frame_id, class_id)
        ]

    def subclasses_of(self, class_id: str) -> List[Frame]:
        """Return all CLASS frames that inherit from class_id (excluding itself)."""
        return [
            f
            for f in self._frames.values()
            if f.frame_type == "CLASS"
            and f.frame_id != class_id
            and self.is_a(f.frame_id, class_id)
        ]

    def get_slot_with_provenance(
        self, frame_id: str, slot_name: str
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Resolve a slot value following KRR frame lookup precedence:
          1. Direct value on the frame itself
          2. Direct value on the nearest ancestor (inherited value)
          3. Procedural attachment (`if_needed` demon) on the frame or nearest ancestor
          4. Default facet on the frame itself
          5. Default facet on the nearest ancestor (inherited default)

        Also tracks whether an ancestor value/default was overridden!
        """
        if frame_id not in self._frames:
            raise KeyError(f"Unknown frame: {frame_id}")

        chain = [frame_id] + self.get_ancestors(frame_id)
        resolved_value: Any = None
        source_frame: Optional[str] = None
        resolution_kind: str = "not_found"

        # 1 & 2: Search direct values along the precedence chain
        for fid in chain:
            slot = self._frames[fid].slots.get(slot_name)
            if slot is not None and slot.has_direct_value():
                resolved_value = slot.value
                source_frame = fid
                resolution_kind = "direct" if fid == frame_id else "inherited_value"
                break

        # 3: Search if_needed procedural demons
        if resolution_kind == "not_found":
            for fid in chain:
                slot = self._frames[fid].slots.get(slot_name)
                if slot is not None and slot.if_needed is not None:
                    resolved_value = slot.if_needed(self, self._frames[frame_id], slot_name)
                    source_frame = fid
                    resolution_kind = "if_needed_demon"
                    break

        # 4 & 5: Search default facets along the precedence chain
        if resolution_kind == "not_found":
            for fid in chain:
                slot = self._frames[fid].slots.get(slot_name)
                if slot is not None and slot.has_default():
                    resolved_value = slot.default
                    source_frame = fid
                    resolution_kind = (
                        "local_default" if fid == frame_id else "inherited_default"
                    )
                    break

        # Detect if this slot overrides an ancestor's value or default
        overridden_from: Optional[Dict[str, Any]] = None
        if source_frame == frame_id and resolution_kind in ("direct", "local_default"):
            for anc_id in chain[1:]:
                anc_slot = self._frames[anc_id].slots.get(slot_name)
                if anc_slot is not None:
                    anc_val = (
                        anc_slot.value
                        if anc_slot.has_direct_value()
                        else anc_slot.default
                    )
                    if anc_val is not None and anc_val != resolved_value:
                        overridden_from = {
                            "ancestor_frame": anc_id,
                            "ancestor_value": anc_val,
                        }
                        break

        provenance = {
            "frame_id": frame_id,
            "slot": slot_name,
            "value": resolved_value,
            "resolution": resolution_kind,
            "source_frame": source_frame,
            "inheritance_chain": chain,
            "overridden_from": overridden_from,
        }
        return resolved_value, provenance

    def get_slot(self, frame_id: str, slot_name: str, fallback: Any = None) -> Any:
        val, prov = self.get_slot_with_provenance(frame_id, slot_name)
        return fallback if prov["resolution"] == "not_found" else val

    def materialize_frame(self, frame_id: str) -> Dict[str, Any]:
        """Return all direct + inherited slots of a frame with provenance."""
        chain = [frame_id] + self.get_ancestors(frame_id)
        all_slot_names: List[str] = []
        for fid in chain:
            for sname in self._frames[fid].slots:
                if sname not in all_slot_names:
                    all_slot_names.append(sname)

        resolved: Dict[str, Any] = {}
        provenance_map: Dict[str, Any] = {}
        for sname in all_slot_names:
            val, prov = self.get_slot_with_provenance(frame_id, sname)
            resolved[sname] = val
            provenance_map[sname] = {
                "resolution": prov["resolution"],
                "source_frame": prov["source_frame"],
                "overridden_from": prov["overridden_from"],
            }

        frame = self._frames[frame_id]
        return {
            "frame_id": frame.frame_id,
            "name": frame.name,
            "frame_type": frame.frame_type,
            "parents": list(frame.parents),
            "ancestors": self.get_ancestors(frame_id),
            "wikidata_qid": frame.wikidata_qid,
            "description": frame.description,
            "slots": resolved,
            "provenance": provenance_map,
        }

    def stats(self) -> Dict[str, int]:
        classes = sum(1 for f in self._frames.values() if f.frame_type == "CLASS")
        instances = sum(1 for f in self._frames.values() if f.frame_type == "INSTANCE")
        total_slots = sum(len(f.slots) for f in self._frames.values())
        return {
            "total_frames": len(self._frames),
            "class_frames": classes,
            "instance_frames": instances,
            "explicit_slot_definitions": total_slots,
        }
