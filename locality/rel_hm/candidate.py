from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


def _sort_key(item: tuple[Any, float]) -> tuple[float, str]:
    candidate_id, score = item
    return (-score, repr(candidate_id))


@dataclass(frozen=True)
class TxEvent:
    customer_id: Any
    article_id: Any
    t_dat: Any


@dataclass
class CandidateSet:
    scores: dict[Any, float] = field(default_factory=dict)
    lineage: dict[Any, list[str]] = field(default_factory=dict)
    events: list[TxEvent] = field(default_factory=list)

    def __init__(
        self,
        ids: Iterable[Any] | None = None,
        scores: dict[Any, float] | None = None,
        lineage: dict[Any, list[str]] | None = None,
        events: Iterable[TxEvent] | None = None,
    ) -> None:
        self.scores = dict(scores or {})
        if ids is not None:
            for candidate_id in ids:
                self.scores[candidate_id] = self.scores.get(candidate_id, 0.0) + 1.0
        self.lineage = {k: list(v) for k, v in (lineage or {}).items()}
        self.events = list(events or [])

    @property
    def ids(self) -> set[Any]:
        return set(self.scores)

    def __len__(self) -> int:
        return len(self.scores)

    def __iter__(self):
        return iter(self.scores)

    def copy(self):
        return self.__class__(scores=self.scores, lineage=self.lineage, events=self.events)

    def add(self, candidate_id: Any, score: float = 1.0, source: str | None = None) -> None:
        self.scores[candidate_id] = self.scores.get(candidate_id, 0.0) + score
        if source:
            self.lineage.setdefault(candidate_id, []).append(source)

    def union(self, other: "CandidateSet") -> "CandidateSet":
        out = self.copy()
        for candidate_id, score in other.scores.items():
            out.scores[candidate_id] = out.scores.get(candidate_id, 0.0) + score
            out.lineage.setdefault(candidate_id, []).extend(other.lineage.get(candidate_id, []))
        out.events.extend(other.events)
        return out

    def intersection(self, other: "CandidateSet") -> "CandidateSet":
        common = self.ids & other.ids
        scores = {candidate_id: self.scores[candidate_id] + other.scores[candidate_id] for candidate_id in common}
        lineage = {
            candidate_id: self.lineage.get(candidate_id, []) + other.lineage.get(candidate_id, [])
            for candidate_id in common
        }
        return self.__class__(scores=scores, lineage=lineage, events=self.events + other.events)

    def difference(self, other: "CandidateSet") -> "CandidateSet":
        remove = other.ids
        scores = {candidate_id: score for candidate_id, score in self.scores.items() if candidate_id not in remove}
        lineage = {candidate_id: self.lineage.get(candidate_id, []) for candidate_id in scores}
        return self.__class__(scores=scores, lineage=lineage, events=self.events)

    def topk(self, k: int | None) -> "CandidateSet":
        if k is None or k < 0:
            return self.copy()
        items = sorted(self.scores.items(), key=_sort_key)[:k]
        ids = {candidate_id for candidate_id, _ in items}
        lineage = {candidate_id: self.lineage.get(candidate_id, []) for candidate_id in ids}
        return self.__class__(scores=dict(items), lineage=lineage, events=self.events)

    def ordered_ids(self, k: int | None = None) -> list[Any]:
        return list(self.topk(k).scores)


class ArticleCandidates(CandidateSet):
    pass


class CustomerCandidates(CandidateSet):
    pass

