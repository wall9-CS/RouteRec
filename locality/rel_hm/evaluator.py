from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

from locality.rel_hm.candidate import ArticleCandidates
from locality.rel_hm.executor import RuleExecutor
from locality.rel_hm.index import RelHMIndex


@dataclass(frozen=True)
class ValidationCase:
    customer_id: Any
    seed_time: Any
    gt_articles: set[Any]


def locality_score(candidates: ArticleCandidates, gt_articles: set[Any]) -> float:
    if not gt_articles:
        return 0.0
    return len(candidates.ids & gt_articles) / len(gt_articles)


class LocalityEvaluator:
    def __init__(self, index: RelHMIndex) -> None:
        self.index = index
        self.executor = RuleExecutor(index)

    def evaluate_rule(self, rule: dict[str, Any], cases: list[ValidationCase], budget: int | None = None) -> dict[str, Any]:
        return self.evaluate_ruleset([rule], cases, budget)

    def evaluate_ruleset(self, rules: list[dict[str, Any]], cases: list[ValidationCase], budget: int | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        scores: list[float] = []
        sizes: list[int] = []
        gt_sizes: list[int] = []
        hits = 0
        for case in cases:
            combined = ArticleCandidates()
            for rule in rules:
                if rule.get("status") == "unsupported":
                    continue
                combined = combined.union(self.executor.execute(rule, case.customer_id, case.seed_time))
            combined = combined.topk(budget)
            score = locality_score(combined, case.gt_articles)
            scores.append(score)
            sizes.append(len(combined))
            gt_sizes.append(len(case.gt_articles))
            hits += int(score > 0)
        return {
            "locality": statistics.fmean(scores) if scores else 0.0,
            "hit_rate": hits / len(cases) if cases else 0.0,
            "avg_candidate_size": statistics.fmean(sizes) if sizes else 0.0,
            "median_candidate_size": statistics.median(sizes) if sizes else 0.0,
            "p95_candidate_size": _percentile(sizes, 0.95),
            "empty_candidate_rate": sum(size == 0 for size in sizes) / len(sizes) if sizes else 0.0,
            "avg_gt_size": statistics.fmean(gt_sizes) if gt_sizes else 0.0,
            "num_cases": len(cases),
            "runtime_sec": time.perf_counter() - started,
        }

    def marginal_gain(
        self,
        accepted_rules: list[dict[str, Any]],
        candidate_rule: dict[str, Any],
        cases: list[ValidationCase],
        budget: int | None = None,
    ) -> dict[str, Any]:
        base = self.evaluate_ruleset(accepted_rules, cases, budget)
        new = self.evaluate_ruleset(accepted_rules + [candidate_rule], cases, budget)
        return {
            "base_locality": base["locality"],
            "new_locality": new["locality"],
            "gain": new["locality"] - base["locality"],
            "base": base,
            "new": new,
        }


def _percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))
    return float(ordered[idx])

