from __future__ import annotations

from typing import Any

from locality.rel_hm.candidate import ArticleCandidates, CustomerCandidates
from locality.rel_hm.dsl import RuleValidationError, validate_rule
from locality.rel_hm.index import RelHMIndex
from locality.rel_hm.operators import OperatorRegistry, default_registry


class RuleExecutor:
    def __init__(self, index: RelHMIndex, registry: OperatorRegistry | None = None) -> None:
        self.index = index
        self.registry = registry or default_registry()

    def execute(self, rule: dict[str, Any], customer_id: Any, seed_time: Any) -> ArticleCandidates:
        validate_rule(rule, self.index, self.registry)
        if rule.get("status") == "unsupported":
            raise RuleValidationError(f"Rule '{rule.get('name')}' is marked unsupported")
        state: dict[str, Any] = {
            "seed_customer": CustomerCandidates([customer_id]),
            "seed_time": seed_time,
        }
        for step in rule["steps"]:
            spec = self.registry.get(step["op"])
            state[step["output"]] = spec.fn(self.index, state, step.get("params", {}))
        result = state[rule["return"]]
        if not isinstance(result, ArticleCandidates):
            raise RuleValidationError(f"Return variable '{rule['return']}' is not article candidates")
        return result

