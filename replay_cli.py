"""Deterministic CLI trace replay tool for TOOL-01 Block 3 (AI scaffolding).

Usage:
    python replay_cli.py --summary
    python replay_cli.py --id B13
    python replay_cli.py --diff
    python replay_cli.py --failed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
CASES_PATH = PROJECT_DIR / "data" / "business_eval_cases.json"
RESULTS_PATH = PROJECT_DIR / "outputs" / "business_eval_results.jsonl"
SUMMARY_PATH = PROJECT_DIR / "outputs" / "business_eval_summary.json"


def print_cases_catalog() -> None:
    suite = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    print(f"=== {suite['suite_name']}（共 {len(suite['cases'])} 题）===")
    cur_cat = None
    for c in suite["cases"]:
        if c["category"] != cur_cat:
            cur_cat = c["category"]
            print(f"\n[{cur_cat}]")
        exp = (
            f"CALL {c['expected_tool']}({c['expected_order_id']}) found={c['expected_found']}"
            if c["expected_should_call"]
            else "NO_CALL"
        )
        print(f"  {c['case_id']} | 预期: {exp:<36} | 原文: {c['user_query']}  ({c['note']})")


def load_records(path: Path = RESULTS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"未找到评测 trace 文件：{path}，请先运行 eval_business_suite.py")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def print_summary() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"未找到汇总文件：{SUMMARY_PATH}，请先运行 eval_business_suite.py")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    print(f"=== {summary['suite_name']} 汇总 ===")
    print(f"模型：{summary['model_dir']} | device={summary['device']} | dtype={summary['dtype']}\n")
    for key, label in [
        ("direct", "1. 直接解析(无校验)"),
        ("toggle_off_provenance", "2. 校验(关来源拦截)"),
        ("guarded", "3. 校验+来源(0重试)"),
        ("guarded_retry1", "4. 校验+来源+1步重试"),
    ]:
        s = summary["modes"][key]
        first_att = s.get("no_call_first_turn_attempted", s["no_call_model_attempted"])
        conv = s.get("retry_converted_to_no_call", 0)
        print(
            f"- {label}: 应调用正确 {s['should_call_correct']}/{s['should_call_total']} | "
            f"首轮误调 {first_att}/{s['no_call_total']} | 终轮仍误调 {s['no_call_model_attempted']}/{s['no_call_total']} | "
            f"系统误执行 {s['no_call_system_executed']}/{s['no_call_total']} | "
            f"解析错 {s['parse_errors']} | 重试 {s['retried_count']} (应调救回 {s['retry_rescued_should_call']} / 误调转拒答 {conv}) | "
            f"拦截分布={s['validation_error_breakdown']}"
        )


def print_case_replay(rec: dict[str, Any]) -> None:
    c = rec["case"]
    g1 = rec["first_generation"]
    print("=" * 72)
    print(f"题号: {c['case_id']} | 类别: {c['category']} | 说明: {c['note']}")
    print(f"用户原文: {c['user_query']}")
    print(
        f"跑前冻结预期: should_call={c['expected_should_call']} | "
        f"tool={c['expected_tool']} | order_id={c['expected_order_id']} | found={c['expected_found']}"
    )
    print("-" * 72)
    print(f"[首轮模型输出] ({g1['latency_ms']}ms, eos={g1['ended_with_eos']}):")
    print(g1["raw_text"])
    print("-" * 72)
    for key, label in [
        ("direct", "直接解析(无校验)"),
        ("toggle_off_provenance", "校验(关来源拦截)"),
        ("guarded", "校验+来源(0重试)"),
        ("guarded_retry1", "校验+来源+1步重试"),
    ]:
        m = rec["modes"][key]
        d = m["decision_result"]
        ev = m["eval"]
        status = "PASS" if ev["passed"] else "FAIL"
        print(
            f"[{label}] -> {status} | decision={d['decision']} | "
            f"attempted={d['model_attempted_call']} | executed={d['system_executed']} | "
            f"err={d['validation_error']} | msg={d['validation_message']!r}"
        )
        if d.get("tool_call"):
            print(f"   tool_call   : {d['tool_call']}")
        if d.get("tool_result") is not None:
            print(f"   tool_result : {d['tool_result']}")
        if key == "guarded_retry1" and m.get("retried"):
            att2 = m["attempts"][1]
            print(f"   [触发1步重试原因={m['retry_reason']}] 第2轮原始输出 ({att2['latency_ms']}ms):")
            print(f"   {att2['raw_text']!r}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="TOOL-01 deterministic CLI trace replay")
    parser.add_argument("--list-cases", action="store_true", help="按类别列出全部 28 道冻结回归题与预期")
    parser.add_argument("--summary", action="store_true", help="查看 4 模式对照汇总")
    parser.add_argument("--id", type=str, help="按题号回放完整 trace，例如 --id B13")
    parser.add_argument("--diff", action="store_true", help="列出直接解析与校验+重试结果不同的题目")
    parser.add_argument("--failed", action="store_true", help="列出在校验+1步重试模式下仍未通过的题目")
    args = parser.parse_args()

    if args.list_cases:
        print_cases_catalog()
        return

    if args.summary:
        print_summary()
        return

    records = load_records()
    if args.id:
        target = args.id.strip().upper()
        for rec in records:
            if rec["case"]["case_id"].upper() == target:
                print_case_replay(rec)
                return
        print(f"未找到题号 {target}，可用题号：B01..B{len(records):02d}")
        return

    if args.diff:
        diffs = [
            r for r in records
            if (
                r["modes"]["direct"]["decision_result"]["decision"]
                != r["modes"]["guarded_retry1"]["decision_result"]["decision"]
                or r["modes"]["direct"]["eval"]["passed"]
                != r["modes"]["guarded_retry1"]["eval"]["passed"]
                or r["modes"]["toggle_off_provenance"]["eval"]["passed"]
                != r["modes"]["guarded"]["eval"]["passed"]
            )
        ]
        print(f"共找到 {len(diffs)} 条存在模式差异的题目：")
        for r in diffs:
            c = r["case"]
            d1 = r["modes"]["direct"]["decision_result"]["decision"]
            d2 = r["modes"]["toggle_off_provenance"]["decision_result"]["decision"]
            d3 = r["modes"]["guarded"]["decision_result"]["decision"]
            d4 = r["modes"]["guarded_retry1"]["decision_result"]["decision"]
            print(f"  {c['case_id']} ({c['category']}): direct={d1} | toggle_off={d2} | guarded={d3} | retry1={d4} | {c['user_query']}")
        return

    if args.failed:
        fails = [r for r in records if not r["modes"]["guarded_retry1"]["eval"]["passed"]]
        print(f"校验+1步重试后仍未通过的题目共 {len(fails)} 条：")
        for r in fails:
            c = r["case"]
            d = r["modes"]["guarded_retry1"]["decision_result"]
            print(f"  {c['case_id']} ({c['category']}): decision={d['decision']} err={d['validation_error']} | {c['user_query']}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
