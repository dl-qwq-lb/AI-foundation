# src/engine/inference_engine.py

from typing import List, Dict, Any
from .matchers import match_conditions


class InferenceEngine:

    def __init__(self, rules: List):
        self.rules = rules

    def conflict_resolve(self, matched_rules: List):
        def key(r):
            return (-getattr(r, "priority", 0), -len(getattr(r, "conditions", [])), getattr(r, "id", ""))
        sorted_rules = sorted(matched_rules, key=key)
        return sorted_rules[0]

    def forward_chain(self, fact_set):
        trace: List[Dict[str, Any]] = []
        step_idx = 0
        new_fact_added = True

        while new_fact_added:
            new_fact_added = False
            matched = []

            for rule in self.rules:
                if rule.conclusion in fact_set:
                    continue
                if match_conditions(rule, fact_set):
                    matched.append(rule)
            if not matched:
                break
            selected_rule = self.conflict_resolve(matched)
            before_snapshot = fact_set.snapshot()
            matched_conditions = [c for c in selected_rule.conditions if c in fact_set]

            # 把结论加入事实库，来源为规则 id
            fact_set.add(selected_rule.conclusion, source=selected_rule.id)
            after_snapshot = fact_set.snapshot()
            step_idx += 1
            trace.append({
                "step": step_idx,
                "rule": selected_rule.id,
                "priority": getattr(selected_rule, "priority", 0),
                "conditions": list(selected_rule.conditions),
                "matched_conditions": matched_conditions,
                "conclusion": selected_rule.conclusion,
                "before_facts": before_snapshot,
                "after_facts": after_snapshot
            })

            new_fact_added = True

        return trace, fact_set
