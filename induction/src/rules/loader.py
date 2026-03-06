import json
from .rule import Rule


def load_rules(path: str):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rules = []
    for item in raw:
        rule = Rule(
            id=item["id"],
            conditions=item["if"],
            conclusion=item["then"],
            priority=item.get("priority", 0)
        )
        rules.append(rule)

    return rules
