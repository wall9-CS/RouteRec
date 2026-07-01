from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from locality.rel_hm.evaluator import ValidationCase


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported table format: {path}")


def load_relbench_hm(download: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from relbench.datasets import get_dataset

    db = get_dataset("rel-hm", download=download).get_db()
    return (
        db.table_dict["article"].df.copy(),
        db.table_dict["customer"].df.copy(),
        db.table_dict["transactions"].df.copy(),
    )


def load_val_cases(path: str | Path) -> list[ValidationCase]:
    df = read_table(path)
    cases: list[ValidationCase] = []
    for row in df.itertuples(index=False):
        row_dict = row._asdict()
        gt = row_dict.get("gt_articles", row_dict.get("article_id", set()))
        if not isinstance(gt, set):
            if isinstance(gt, str):
                gt = {part.strip() for part in gt.split(",") if part.strip()}
            else:
                gt = set(gt)
        cases.append(
            ValidationCase(
                customer_id=row_dict["customer_id"],
                seed_time=row_dict.get("seed_time", row_dict.get("timestamp")),
                gt_articles=gt,
            )
        )
    return cases

