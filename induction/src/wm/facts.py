# src/wm/facts.py

from typing import Iterable, Dict, Optional


class FactSet:
    """
    增强的工作记忆（事实库），支持事实来源（provenance）。
    facts: set of fact strings
    sources: dict mapping fact -> source (e.g. "user" or "r11")
    """

    def __init__(self, initial_facts: Optional[Iterable[str]] = None, source: str = "user"):
        self.facts = set()
        self.sources: Dict[str, str] = {}
        if initial_facts:
            self.add_many(initial_facts, source=source)

    def add(self, fact: str, source: str = "derived"):
        """
        添加单个事实，并记录来源（source可为 rule id 或 "user"）。
        如果事实已存在，则不覆盖已有来源（保留首次来源）。
        """
        if fact not in self.facts:
            self.facts.add(fact)
            # 记录来源
            self.sources[fact] = source

    def add_many(self, facts: Iterable[str], source: str = "user"):
        for f in facts:
            self.add(f, source=source)

    def contains(self, fact: str) -> bool:
        return fact in self.facts

    def __contains__(self, item):
        return self.contains(item)

    def get_source(self, fact: str) -> Optional[str]:
        """
        返回事实的来源（rule id 或 'user'），若不存在则返回 None
        """
        return self.sources.get(fact)

    def to_list(self):
        """返回事实列表（不保证顺序）"""
        return list(self.facts)

    def snapshot(self):
        """
        返回当前事实库的浅拷贝（facts 列表和 sources 映射），方便在 trace 中记录快照
        """
        return {
            "facts": list(self.facts),
            "sources": dict(self.sources)
        }
