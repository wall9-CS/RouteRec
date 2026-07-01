"""Rel-HM locality DSL engine.

The engine validates YAML/JSON rules made of registered primitive operators,
executes them against time-aware H&M indexes, and reports leakage-safe locality
metrics. Example rules live under ``rules/rel_hm/examples``.
"""

from locality.rel_hm.candidate import ArticleCandidates, CustomerCandidates
from locality.rel_hm.dsl import RuleValidationError, load_rule, validate_rule
from locality.rel_hm.evaluator import LocalityEvaluator, ValidationCase
from locality.rel_hm.executor import RuleExecutor
from locality.rel_hm.index import RelHMIndex
from locality.rel_hm.operators import OperatorRegistry, default_registry

__all__ = [
    "ArticleCandidates",
    "CustomerCandidates",
    "LocalityEvaluator",
    "OperatorRegistry",
    "RelHMIndex",
    "RuleExecutor",
    "RuleValidationError",
    "ValidationCase",
    "default_registry",
    "load_rule",
    "validate_rule",
]

