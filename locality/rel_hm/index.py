from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from locality.rel_hm.candidate import ArticleCandidates, CustomerCandidates, TxEvent


def _ids(value: Any) -> list[Any]:
    if isinstance(value, (ArticleCandidates, CustomerCandidates)):
        return list(value.scores)
    if isinstance(value, (set, list, tuple, pd.Series)):
        return list(value)
    return [value]


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    return value


@dataclass
class RelHMIndex:
    articles: pd.DataFrame
    customers: pd.DataFrame
    transactions: pd.DataFrame
    article_id_col: str = "article_id"
    customer_id_col: str = "customer_id"
    time_col: str = "t_dat"

    def __post_init__(self) -> None:
        self.articles = self.articles.copy()
        self.customers = self.customers.copy()
        self.transactions = self.transactions.copy()
        self.transactions[self.time_col] = pd.to_datetime(self.transactions[self.time_col])
        self.transactions = self.transactions.sort_values(self.time_col).reset_index(drop=True)

        if "age" in self.customers.columns and "age_bin" not in self.customers.columns:
            self.customers["age_bin"] = self.customers["age"].apply(self._age_bin)

        self.article_features = set(self.articles.columns) - {self.article_id_col}
        self.customer_features = set(self.customers.columns) - {self.customer_id_col}
        self.article_rows = self.articles.set_index(self.article_id_col, drop=False).to_dict("index")
        self.customer_rows = self.customers.set_index(self.customer_id_col, drop=False).to_dict("index")

        self.customer_events: dict[Any, list[TxEvent]] = defaultdict(list)
        self.article_events: dict[Any, list[TxEvent]] = defaultdict(list)
        self.basket_by_customer_day: dict[tuple[Any, pd.Timestamp], list[TxEvent]] = defaultdict(list)
        for row in self.transactions.itertuples(index=False):
            row_dict = row._asdict()
            event = TxEvent(
                customer_id=row_dict[self.customer_id_col],
                article_id=row_dict[self.article_id_col],
                t_dat=pd.Timestamp(row_dict[self.time_col]),
            )
            self.customer_events[event.customer_id].append(event)
            self.article_events[event.article_id].append(event)
            self.basket_by_customer_day[(event.customer_id, event.t_dat.normalize())].append(event)

        self.article_feature_index = self._build_feature_index(self.articles, self.article_id_col, self.article_features)
        self.customer_feature_index = self._build_feature_index(self.customers, self.customer_id_col, self.customer_features)
        self.article_conjunction_index: dict[tuple[str, ...], dict[tuple[Any, ...], set[Any]]] = {}
        self.customer_conjunction_index: dict[tuple[str, ...], dict[tuple[Any, ...], set[Any]]] = {}

    @staticmethod
    def _age_bin(age: Any) -> str | None:
        if pd.isna(age):
            return None
        age = int(age)
        lower = (age // 10) * 10
        return f"{lower}-{lower + 9}"

    @staticmethod
    def _build_feature_index(df: pd.DataFrame, id_col: str, features: Iterable[str]) -> dict[str, dict[Any, set[Any]]]:
        indexes: dict[str, dict[Any, set[Any]]] = {}
        for feature in features:
            feature_index: dict[Any, set[Any]] = defaultdict(set)
            for row in df[[id_col, feature]].itertuples(index=False):
                value = _clean_value(getattr(row, feature))
                if value is not None:
                    feature_index[value].add(getattr(row, id_col))
            indexes[feature] = feature_index
        return indexes

    def _events_before(self, events: Iterable[TxEvent], seed_time: Any, window_days: int | None) -> list[TxEvent]:
        seed_ts = pd.Timestamp(seed_time)
        start = seed_ts - pd.Timedelta(days=window_days) if window_days is not None else None
        out = [event for event in events if event.t_dat <= seed_ts and (start is None or event.t_dat > start)]
        return sorted(out, key=lambda event: event.t_dat)

    def get_customer_articles(
        self,
        customers: Any,
        seed_time: Any,
        window_days: int | None = None,
        max_per_customer: int | None = None,
    ) -> ArticleCandidates:
        out = ArticleCandidates()
        for customer_id in _ids(customers):
            events = self._events_before(self.customer_events.get(customer_id, []), seed_time, window_days)
            if max_per_customer is not None:
                events = events[-max_per_customer:]
            for event in events:
                out.add(event.article_id, 1.0, f"customer:{customer_id}")
                out.events.append(event)
        return out

    def get_article_customers(
        self,
        articles: Any,
        seed_time: Any,
        window_days: int | None = None,
        max_per_article: int | None = None,
    ) -> CustomerCandidates:
        out = CustomerCandidates()
        for article_id in _ids(articles):
            events = self._events_before(self.article_events.get(article_id, []), seed_time, window_days)
            if max_per_article is not None:
                events = events[-max_per_article:]
            for event in events:
                out.add(event.customer_id, 1.0, f"article:{article_id}")
                out.events.append(event)
        return out

    def get_same_day_basket(self, events: Iterable[TxEvent], seed_time: Any) -> ArticleCandidates:
        seed_ts = pd.Timestamp(seed_time)
        out = ArticleCandidates()
        for event in events:
            day = pd.Timestamp(event.t_dat).normalize()
            for basket_event in self.basket_by_customer_day.get((event.customer_id, day), []):
                if basket_event.t_dat <= seed_ts:
                    out.add(basket_event.article_id, 1.0, f"basket:{event.customer_id}:{day.date()}")
                    out.events.append(basket_event)
        return out

    def _conjunction_index(self, features: list[str], entity: str) -> dict[tuple[Any, ...], set[Any]]:
        feature_key = tuple(features)
        if entity == "article":
            cache = self.article_conjunction_index
            df = self.articles
            id_col = self.article_id_col
        else:
            cache = self.customer_conjunction_index
            df = self.customers
            id_col = self.customer_id_col
        if feature_key not in cache:
            index: dict[tuple[Any, ...], set[Any]] = defaultdict(set)
            for row in df[[id_col] + features].itertuples(index=False):
                values = tuple(_clean_value(getattr(row, feature)) for feature in features)
                if all(value is not None for value in values):
                    index[values].add(getattr(row, id_col))
            cache[feature_key] = index
        return cache[feature_key]

    def get_article_feature_values(self, articles: Any, features: list[str]) -> dict[tuple[Any, ...], float]:
        counts: dict[tuple[Any, ...], float] = defaultdict(float)
        for article_id in _ids(articles):
            row = self.article_rows.get(article_id)
            if not row:
                continue
            values = tuple(_clean_value(row.get(feature)) for feature in features)
            if all(value is not None for value in values):
                counts[values] += 1.0
        return dict(counts)

    def match_articles_by_feature_values(self, feature_values: dict[tuple[Any, ...], float], features: list[str]) -> ArticleCandidates:
        index = self._conjunction_index(features, "article")
        out = ArticleCandidates()
        for values, weight in feature_values.items():
            for article_id in index.get(tuple(values), set()):
                out.add(article_id, weight, f"article_features:{features}")
        return out

    def match_articles_by_feature_conjunction(self, anchor_articles: Any, features: list[str]) -> ArticleCandidates:
        return self.match_articles_by_feature_values(self.get_article_feature_values(anchor_articles, features), features)

    def get_customer_feature_values(self, customers: Any, features: list[str]) -> dict[tuple[Any, ...], float]:
        counts: dict[tuple[Any, ...], float] = defaultdict(float)
        for customer_id in _ids(customers):
            row = self.customer_rows.get(customer_id)
            if not row:
                continue
            values = tuple(_clean_value(row.get(feature)) for feature in features)
            if all(value is not None for value in values):
                counts[values] += 1.0
        return dict(counts)

    def match_customers_by_feature_values(self, feature_values: dict[tuple[Any, ...], float], features: list[str]) -> CustomerCandidates:
        index = self._conjunction_index(features, "customer")
        out = CustomerCandidates()
        for values, weight in feature_values.items():
            for customer_id in index.get(tuple(values), set()):
                out.add(customer_id, weight, f"customer_features:{features}")
        return out

    def recent_popular_articles(self, seed_time: Any, window_days: int = 7, budget: int | None = None) -> ArticleCandidates:
        events = self._events_before(self.transactions_as_events(), seed_time, window_days)
        out = ArticleCandidates()
        for event in events:
            out.add(event.article_id, 1.0, f"popular:{window_days}d")
        return out.topk(budget)

    def transactions_as_events(self) -> list[TxEvent]:
        events: list[TxEvent] = []
        for customer_events in self.customer_events.values():
            events.extend(customer_events)
        return events

