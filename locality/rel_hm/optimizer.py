from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from locality.rel_hm.dsl import RuleValidationError, load_rule, validate_rule
from locality.rel_hm.evaluator import LocalityEvaluator, ValidationCase
from locality.rel_hm.index import RelHMIndex


def greedy_evaluate(
    index: RelHMIndex,
    rule_paths: list[str | Path],
    cases: list[ValidationCase],
    min_gain: float = 0.0,
    budget: int | None = None,
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    evaluator = LocalityEvaluator(index)
    accepted: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    handle = Path(output_path).open("w", encoding="utf-8") if output_path else None
    try:
        for iteration, path in enumerate(rule_paths, start=1):
            path = Path(path)
            try:
                rule = load_rule(path)
                if rule.get("status") == "unsupported":
                    record = _record(iteration, path, "unsupported", 0.0, 0.0, 0.0, "rule marked unsupported")
                else:
                    validate_rule(rule, index)
                    gain = evaluator.marginal_gain(accepted, rule, cases, budget)
                    status = "accepted" if gain["gain"] > min_gain else "rejected"
                    if status == "accepted":
                        accepted.append(rule)
                    record = _record(
                        iteration,
                        path,
                        status,
                        gain["base_locality"],
                        gain["new_locality"],
                        gain["gain"],
                        f"gain {'exceeds' if status == 'accepted' else 'does not exceed'} threshold {min_gain}",
                    )
            except RuleValidationError as exc:
                record = _record(iteration, path, "invalid", 0.0, 0.0, 0.0, str(exc))
            logs.append(record)
            if handle:
                handle.write(json.dumps(record) + "\n")
        return logs
    finally:
        if handle:
            handle.close()


def _record(iteration: int, path: Path, status: str, base: float, new: float, gain: float, reason: str) -> dict[str, Any]:
    return {
        "iteration": iteration,
        "candidate_rule": str(path),
        "status": status,
        "base_locality": base,
        "new_locality": new,
        "gain": gain,
        "reason": reason,
    }

