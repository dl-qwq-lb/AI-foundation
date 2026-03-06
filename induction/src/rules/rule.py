from dataclasses import dataclass
from typing import List


@dataclass
class Rule:
    id: str
    conditions: List[str]
    conclusion: str
    priority: int = 0

    def matches(self, fact_set) -> bool:

        for cond in self.conditions:
            if not fact_set.contains(cond):
                return False
        return True
