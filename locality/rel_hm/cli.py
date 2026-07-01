from __future__ import annotations

import argparse
import json
from pathlib import Path

from locality.rel_hm.dsl import load_rule, validate_rule
from locality.rel_hm.evaluator import LocalityEvaluator
from locality.rel_hm.index import RelHMIndex
from locality.rel_hm.loaders import load_relbench_hm, load_val_cases, read_table
from locality.rel_hm.optimizer import greedy_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Rel-HM locality DSL engine")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("validate-rule", "evaluate-rule", "evaluate-ruleset", "greedy-evaluate"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--articles-path")
        cmd.add_argument("--customers-path")
        cmd.add_argument("--transactions-path")
        cmd.add_argument("--download-relbench", action="store_true")
        if command in {"validate-rule", "evaluate-rule"}:
            cmd.add_argument("--rule", required=True)
        if command == "evaluate-ruleset":
            cmd.add_argument("--ruleset", required=True)
        if command == "greedy-evaluate":
            cmd.add_argument("--config", required=True)
        if command in {"evaluate-rule", "evaluate-ruleset", "greedy-evaluate"}:
            cmd.add_argument("--val-cases-path")
            cmd.add_argument("--budget", type=int)
            cmd.add_argument("--output")
        cmd.add_argument("--split", default="val")
    args = parser.parse_args()

    index = _load_index(args)

    if args.command == "validate-rule":
        rule = load_rule(args.rule)
        validate_rule(rule, index)
        print(json.dumps({"status": "unsupported" if rule.get("status") == "unsupported" else "valid"}))
        return

    if args.command == "evaluate-rule":
        cases = _cases(args)
        result = LocalityEvaluator(index).evaluate_rule(load_rule(args.rule), cases, args.budget)
        _write_result(result, args.output)
        return

    if args.command == "evaluate-ruleset":
        ruleset = load_rule(args.ruleset)
        rule_paths = ruleset.get("rules", [])
        rules = [load_rule(path) for path in rule_paths]
        cases = _cases(args)
        result = LocalityEvaluator(index).evaluate_ruleset(rules, cases, args.budget)
        _write_result(result, args.output)
        return

    config = load_rule(args.config)
    cases = _cases(args)
    greedy_evaluate(
        index,
        config.get("rules", []),
        cases,
        config.get("min_gain", 0.0),
        args.budget or config.get("budget"),
        args.output,
    )


def _load_index(args) -> RelHMIndex:
    if args.articles_path and args.customers_path and args.transactions_path:
        return RelHMIndex(read_table(args.articles_path), read_table(args.customers_path), read_table(args.transactions_path))
    articles, customers, transactions = load_relbench_hm(download=args.download_relbench)
    return RelHMIndex(articles, customers, transactions)


def _cases(args):
    if not args.val_cases_path:
        raise SystemExit("--val-cases-path is required for evaluation commands")
    return load_val_cases(args.val_cases_path)


def _write_result(result, output):
    text = json.dumps(result, indent=2)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()

