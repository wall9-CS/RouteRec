from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from locality.rel_hm.index import RelHMIndex
from locality.rel_hm.operators import OperatorRegistry, default_registry


class RuleValidationError(ValueError):
    pass


TOP_LEVEL_KEYS = {"version", "name", "description", "status", "steps", "return"}
STEP_KEYS = {"op", "output", "params"}


def load_rule(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError as exc:
        raise RuleValidationError("YAML rule loading requires PyYAML; use JSON or install pyyaml") from exc
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise RuleValidationError("Rule file must contain an object")
    return data


def _require_var(value: Any, variables: set[str], label: str) -> None:
    if isinstance(value, str):
        if value not in variables:
            raise RuleValidationError(f"Unknown variable '{value}' for {label}")
    elif isinstance(value, list):
        for name in value:
            if not isinstance(name, str) or name not in variables:
                raise RuleValidationError(f"Unknown variable '{name}' for {label}")


def _feature_list(params: dict[str, Any], key: str) -> list[str]:
    value = params.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise RuleValidationError(f"'{key}' must be a non-empty list of feature names")
    return value


def validate_rule(
    rule: dict[str, Any],
    index: RelHMIndex,
    registry: OperatorRegistry | None = None,
) -> dict[str, Any]:
    registry = registry or default_registry()
    unknown = set(rule) - TOP_LEVEL_KEYS
    if unknown:
        raise RuleValidationError(f"Unsupported top-level fields: {sorted(unknown)}")
    if rule.get("version") != 1:
        raise RuleValidationError("Only rule version 1 is supported")
    if rule.get("status") == "unsupported":
        return rule
    if not isinstance(rule.get("steps"), list):
        raise RuleValidationError("'steps' must be a list")

    variables = {"seed_customer", "seed_time"}
    for i, step in enumerate(rule["steps"]):
        if not isinstance(step, dict):
            raise RuleValidationError(f"Step {i} must be an object")
        unknown_step = set(step) - STEP_KEYS
        if unknown_step:
            raise RuleValidationError(f"Step {i} has unsupported fields: {sorted(unknown_step)}")
        op_name = step.get("op")
        if op_name not in registry:
            raise RuleValidationError(f"Unknown operator '{op_name}' in step {i}")
        output = step.get("output")
        if not isinstance(output, str) or not output:
            raise RuleValidationError(f"Step {i} must define a non-empty output variable")
        params = step.get("params", {})
        if not isinstance(params, dict):
            raise RuleValidationError(f"Step {i} params must be an object")
        spec = registry.get(op_name)
        for param_name in spec.input_params:
            if param_name not in params:
                if op_name == "filter_articles" and param_name == "exclude":
                    continue
                raise RuleValidationError(f"Step {i} operator '{op_name}' is missing '{param_name}'")
            _require_var(params[param_name], variables, f"step {i} param '{param_name}'")
        for param_name in spec.article_feature_params:
            for feature in _feature_list(params, param_name):
                if feature not in index.article_features:
                    raise RuleValidationError(f"Unknown article feature '{feature}' in step {i}")
        for param_name in spec.customer_feature_params:
            for feature in _feature_list(params, param_name):
                if feature not in index.customer_features:
                    raise RuleValidationError(f"Unknown customer feature '{feature}' in step {i}")
        variables.add(output)

    return_var = rule.get("return")
    if not isinstance(return_var, str) or return_var not in variables:
        raise RuleValidationError(f"Invalid return variable '{return_var}'")
    return rule

