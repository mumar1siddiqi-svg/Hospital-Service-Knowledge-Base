"""
Relational Fact Base for the Hospital Service Knowledge Base (KRR-A02).

Represents ground relational assertions (facts) of the form:
    predicate(subject, object)
with provenance metadata (asserted vs. derived), wildcard querying, and
conjunctive variable unification (Prolog-style pattern matching).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class Fact:
    """An atomic ground relational fact: predicate(subject, obj)."""

    predicate: str
    subject: str
    obj: Any
    source: str = "hospital_registry"
    derived: bool = False
    rule_id: Optional[str] = None

    def as_triple(self) -> Tuple[str, str, Any]:
        return (self.subject, self.predicate, self.obj)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.obj,
            "source": self.source,
            "derived": self.derived,
            "rule_id": self.rule_id,
        }

    def __str__(self) -> str:
        tag = f" [inferred:{self.rule_id}]" if self.derived and self.rule_id else ""
        return f"{self.predicate}({self.subject}, {self.obj}){tag}"


class FactBase:
    """
    Stores and queries ground relational facts with indexing and
    conjunctive variable-binding unification.
    """

    def __init__(self) -> None:
        self._facts: List[Fact] = []
        self._seen: set[Tuple[str, str, Any]] = set()

    def assert_fact(
        self,
        predicate: str,
        subject: str,
        obj: Any,
        source: str = "hospital_registry",
        derived: bool = False,
        rule_id: Optional[str] = None,
    ) -> bool:
        """
        Insert a fact if not already present. Returns True if newly added.
        """
        key = (predicate, subject, obj)
        if key in self._seen:
            return False
        self._seen.add(key)
        self._facts.append(
            Fact(
                predicate=predicate,
                subject=subject,
                obj=obj,
                source=source,
                derived=derived,
                rule_id=rule_id,
            )
        )
        return True

    def retract_matching(
        self,
        predicate: Optional[str] = None,
        subject: Optional[str] = None,
        obj: Optional[Any] = None,
    ) -> int:
        """Remove facts matching the given (predicate, subject, obj) pattern."""
        original = len(self._facts)
        kept: List[Fact] = []
        for f in self._facts:
            match = (
                (predicate is None or f.predicate == predicate)
                and (subject is None or f.subject == subject)
                and (obj is None or f.obj == obj)
            )
            if not match:
                kept.append(f)
        self._facts = kept
        self._seen = {(f.predicate, f.subject, f.obj) for f in self._facts}
        return original - len(self._facts)

    def retract_derived(self) -> int:
        """Remove all rule-derived facts while keeping base asserted facts."""
        original = len(self._facts)
        self._facts = [f for f in self._facts if not f.derived]
        self._seen = {(f.predicate, f.subject, f.obj) for f in self._facts}
        return original - len(self._facts)

    def exists(self, predicate: str, subject: str, obj: Any) -> bool:
        return (predicate, subject, obj) in self._seen

    def query(
        self,
        predicate: Optional[str] = None,
        subject: Optional[str] = None,
        obj: Optional[Any] = None,
        include_derived: bool = True,
    ) -> List[Fact]:
        """Exact or wildcard lookup across all facts."""
        results: List[Fact] = []
        for fact in self._facts:
            if not include_derived and fact.derived:
                continue
            if predicate is not None and fact.predicate != predicate:
                continue
            if subject is not None and fact.subject != subject:
                continue
            if obj is not None and fact.obj != obj:
                continue
            results.append(fact)
        return results

    @staticmethod
    def _is_var(token: Any) -> bool:
        return isinstance(token, str) and token.startswith("?")

    def unify_conjunction(
        self,
        patterns: List[Tuple[str, Any, Any]],
        initial_bindings: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluate a conjunction of relational patterns:
            [(predicate, subject_or_var, object_or_var), ...]
        where strings prefixed with '?' act as logic variables.
        Returns all satisfying variable substitutions.
        """
        bindings_list: List[Dict[str, Any]] = [dict(initial_bindings or {})]

        for pred, subj_pat, obj_pat in patterns:
            next_bindings: List[Dict[str, Any]] = []
            for env in bindings_list:
                s_val = env.get(subj_pat, subj_pat) if self._is_var(subj_pat) else subj_pat
                o_val = env.get(obj_pat, obj_pat) if self._is_var(obj_pat) else obj_pat

                matched_facts = self.query(
                    predicate=pred,
                    subject=None if self._is_var(s_val) else s_val,
                    obj=None if self._is_var(o_val) else o_val,
                )
                for f in matched_facts:
                    new_env = dict(env)
                    consistent = True
                    if self._is_var(subj_pat):
                        if subj_pat in new_env and new_env[subj_pat] != f.subject:
                            consistent = False
                        else:
                            new_env[subj_pat] = f.subject
                    if consistent and self._is_var(obj_pat):
                        if obj_pat in new_env and new_env[obj_pat] != f.obj:
                            consistent = False
                        else:
                            new_env[obj_pat] = f.obj
                    if consistent:
                        next_bindings.append(new_env)
            bindings_list = next_bindings
            if not bindings_list:
                break

        return bindings_list

    @property
    def all_facts(self) -> List[Fact]:
        return list(self._facts)

    def stats(self) -> Dict[str, Any]:
        pred_counts: Dict[str, int] = {}
        derived_count = 0
        for f in self._facts:
            pred_counts[f.predicate] = pred_counts.get(f.predicate, 0) + 1
            if f.derived:
                derived_count += 1
        return {
            "total_facts": len(self._facts),
            "asserted_facts": len(self._facts) - derived_count,
            "derived_facts": derived_count,
            "predicates": pred_counts,
        }

    def __len__(self) -> int:
        return len(self._facts)
