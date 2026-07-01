from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from locality.rel_hm.candidate import ArticleCandidates, CustomerCandidates
from locality.rel_hm.index import RelHMIndex


OperatorFn = Callable[[RelHMIndex, dict[str, Any], dict[str, Any]], Any]


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    fn: OperatorFn
    input_params: tuple[str, ...] = ()
    article_feature_params: tuple[str, ...] = ()
    customer_feature_params: tuple[str, ...] = ()


class OperatorRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, OperatorSpec] = {}

    def register(self, spec: OperatorSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> OperatorSpec:
        return self._specs[name]

    def names(self) -> set[str]:
        return set(self._specs)

    def __contains__(self, name: str) -> bool:
        return name in self._specs


def _state_value(state: dict[str, Any], params: dict[str, Any], key: str) -> Any:
    value = params[key]
    return state[value] if isinstance(value, str) and value in state else value


def default_registry() -> OperatorRegistry:
    registry = OperatorRegistry()

    def get_customer_articles(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> ArticleCandidates:
        return index.get_customer_articles(
            _state_value(state, params, "customers"),
            state["seed_time"],
            params.get("window_days"),
            params.get("max_per_customer"),
        )

    def get_article_customers(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> CustomerCandidates:
        return index.get_article_customers(
            _state_value(state, params, "articles"),
            state["seed_time"],
            params.get("window_days"),
            params.get("max_per_article"),
        )

    def get_same_day_basket(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> ArticleCandidates:
        source = _state_value(state, params, "events")
        events = getattr(source, "events", source)
        return index.get_same_day_basket(events, state["seed_time"])

    def get_article_feature_values(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> dict[tuple[Any, ...], float]:
        return index.get_article_feature_values(_state_value(state, params, "articles"), list(params["features"]))

    def match_articles_by_feature_values(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> ArticleCandidates:
        return index.match_articles_by_feature_values(_state_value(state, params, "feature_values"), list(params["features"]))

    def match_articles_by_feature_conjunction(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> ArticleCandidates:
        return index.match_articles_by_feature_conjunction(_state_value(state, params, "anchor_articles"), list(params["features"]))

    def get_customer_feature_values(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> dict[tuple[Any, ...], float]:
        return index.get_customer_feature_values(_state_value(state, params, "customers"), list(params["features"]))

    def match_customers_by_feature_values(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> CustomerCandidates:
        return index.match_customers_by_feature_values(_state_value(state, params, "feature_values"), list(params["features"]))

    def union(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> Any:
        inputs = [_state_value(state, {"v": name}, "v") for name in params["inputs"]]
        out = inputs[0].copy()
        for value in inputs[1:]:
            out = out.union(value)
        return out

    def intersection(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> Any:
        inputs = [_state_value(state, {"v": name}, "v") for name in params["inputs"]]
        out = inputs[0].copy()
        for value in inputs[1:]:
            out = out.intersection(value)
        return out

    def difference(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> Any:
        return _state_value(state, params, "left").difference(_state_value(state, params, "right"))

    def filter_articles(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> ArticleCandidates:
        candidates = _state_value(state, params, "articles")
        min_score = params.get("min_score")
        exclude = set()
        if "exclude" in params:
            exclude = set(_state_value(state, params, "exclude").ids)
        scores = {
            article_id: score
            for article_id, score in candidates.scores.items()
            if article_id not in exclude and (min_score is None or score >= min_score)
        }
        return ArticleCandidates(scores=scores, lineage={k: candidates.lineage.get(k, []) for k in scores}, events=candidates.events)

    def rank_articles(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> ArticleCandidates:
        candidates = _state_value(state, params, "articles")
        ranked = candidates.copy()
        rank_by = params.get("rank_by", [])
        if "recent_popularity_7d" in rank_by:
            pop = index.recent_popular_articles(state["seed_time"], 7)
            for article_id, score in pop.scores.items():
                if article_id in ranked.scores:
                    ranked.scores[article_id] += 0.001 * score
        return ranked.topk(params.get("budget"))

    def recent_popular_articles(index: RelHMIndex, state: dict[str, Any], params: dict[str, Any]) -> ArticleCandidates:
        return index.recent_popular_articles(state["seed_time"], params.get("window_days", 7), params.get("budget"))

    specs = [
        OperatorSpec("get_customer_articles", get_customer_articles, ("customers",)),
        OperatorSpec("get_article_customers", get_article_customers, ("articles",)),
        OperatorSpec("get_same_day_basket", get_same_day_basket, ("events",)),
        OperatorSpec("get_article_feature_values", get_article_feature_values, ("articles",), ("features",)),
        OperatorSpec("match_articles_by_feature_values", match_articles_by_feature_values, ("feature_values",), ("features",)),
        OperatorSpec("match_articles_by_feature_conjunction", match_articles_by_feature_conjunction, ("anchor_articles",), ("features",)),
        OperatorSpec("get_customer_feature_values", get_customer_feature_values, ("customers",), (), ("features",)),
        OperatorSpec("match_customers_by_feature_values", match_customers_by_feature_values, ("feature_values",), (), ("features",)),
        OperatorSpec("union", union, ("inputs",)),
        OperatorSpec("intersection", intersection, ("inputs",)),
        OperatorSpec("difference", difference, ("left", "right")),
        OperatorSpec("filter_articles", filter_articles, ("articles", "exclude")),
        OperatorSpec("rank_articles", rank_articles, ("articles",)),
        OperatorSpec("recent_popular_articles", recent_popular_articles),
    ]
    for spec in specs:
        registry.register(spec)
    return registry

