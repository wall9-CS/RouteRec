import pandas as pd
import pytest

from locality.rel_hm.candidate import ArticleCandidates
from locality.rel_hm.dsl import RuleValidationError, validate_rule
from locality.rel_hm.evaluator import LocalityEvaluator, ValidationCase, locality_score
from locality.rel_hm.executor import RuleExecutor
from locality.rel_hm.index import RelHMIndex
from locality.rel_hm.optimizer import greedy_evaluate


def make_index():
    articles = pd.DataFrame(
        [
            {"article_id": "a1", "product_code": "p1", "product_type_name": "shirt", "colour_group_name": "red"},
            {"article_id": "a2", "product_code": "p1", "product_type_name": "shirt", "colour_group_name": "blue"},
            {"article_id": "a3", "product_code": "p2", "product_type_name": "pants", "colour_group_name": "black"},
            {"article_id": "future", "product_code": "p3", "product_type_name": "coat", "colour_group_name": "green"},
        ]
    )
    customers = pd.DataFrame(
        [
            {"customer_id": "u1", "age": 24},
            {"customer_id": "u2", "age": 25},
            {"customer_id": "u3", "age": 51},
        ]
    )
    transactions = pd.DataFrame(
        [
            {"customer_id": "u1", "article_id": "a1", "t_dat": "2020-01-01"},
            {"customer_id": "u2", "article_id": "a1", "t_dat": "2020-01-02"},
            {"customer_id": "u2", "article_id": "a3", "t_dat": "2020-01-02"},
            {"customer_id": "u1", "article_id": "future", "t_dat": "2020-01-10"},
        ]
    )
    return RelHMIndex(articles, customers, transactions)


def history_rule():
    return {
        "version": 1,
        "name": "history",
        "steps": [
            {
                "op": "get_customer_articles",
                "output": "hist",
                "params": {"customers": "seed_customer", "window_days": 30, "max_per_customer": 50},
            }
        ],
        "return": "hist",
    }


def test_no_temporal_leakage_future_gt_not_in_history():
    index = make_index()
    candidates = RuleExecutor(index).execute(history_rule(), "u1", pd.Timestamp("2020-01-05"))
    assert "a1" in candidates.ids
    assert "future" not in candidates.ids


def test_feature_index_product_code_and_conjunction():
    index = make_index()
    same_product = index.match_articles_by_feature_conjunction(ArticleCandidates(["a1"]), ["product_code"])
    assert same_product.ids == {"a1", "a2"}
    same_conjunction = index.match_articles_by_feature_conjunction(
        ArticleCandidates(["a1"]), ["product_type_name", "colour_group_name"]
    )
    assert same_conjunction.ids == {"a1"}


def test_copurchaser_basket_path():
    index = make_index()
    rule = {
        "version": 1,
        "name": "basket",
        "steps": [
            {"op": "get_customer_articles", "output": "hist", "params": {"customers": "seed_customer"}},
            {"op": "get_article_customers", "output": "buyers", "params": {"articles": "hist"}},
            {"op": "get_same_day_basket", "output": "basket", "params": {"events": "buyers"}},
        ],
        "return": "basket",
    }
    candidates = RuleExecutor(index).execute(rule, "u1", pd.Timestamp("2020-01-05"))
    assert "a3" in candidates.ids


def test_dsl_validation_invalid_operator_feature_and_variable():
    index = make_index()
    bad_op = {"version": 1, "name": "x", "steps": [{"op": "python", "output": "x", "params": {}}], "return": "x"}
    with pytest.raises(RuleValidationError, match="Unknown operator"):
        validate_rule(bad_op, index)

    bad_feature = {
        "version": 1,
        "name": "x",
        "steps": [
            {
                "op": "match_articles_by_feature_conjunction",
                "output": "x",
                "params": {"anchor_articles": "seed_customer", "features": ["missing"]},
            }
        ],
        "return": "x",
    }
    with pytest.raises(RuleValidationError, match="Unknown article feature"):
        validate_rule(bad_feature, index)

    bad_var = {
        "version": 1,
        "name": "x",
        "steps": [{"op": "rank_articles", "output": "x", "params": {"articles": "missing"}}],
        "return": "x",
    }
    with pytest.raises(RuleValidationError, match="Unknown variable"):
        validate_rule(bad_var, index)


def test_unsupported_rule_is_skipped_and_logged(tmp_path):
    index = make_index()
    path = tmp_path / "unsupported.yaml"
    path.write_text(
        "version: 1\nname: text\nstatus: unsupported\nsteps: []\nreturn: candidates\n",
        encoding="utf-8",
    )
    logs = greedy_evaluate(index, [path], [ValidationCase("u1", pd.Timestamp("2020-01-05"), {"a1"})])
    assert logs[0]["status"] == "unsupported"


def test_locality_exact_score():
    assert locality_score(ArticleCandidates(["a1", "a2"]), {"a2", "a3"}) == 0.5
    result = LocalityEvaluator(make_index()).evaluate_rule(
        history_rule(),
        [
            ValidationCase("u1", pd.Timestamp("2020-01-05"), {"a1", "future"}),
            ValidationCase("u3", pd.Timestamp("2020-01-05"), {"a2"}),
        ],
    )
    assert result["locality"] == 0.25
    assert result["hit_rate"] == 0.5


def test_budget_determinism():
    candidates = ArticleCandidates(scores={"b": 1.0, "a": 1.0, "c": 2.0})
    assert candidates.topk(2).ordered_ids() == ["c", "a"]

