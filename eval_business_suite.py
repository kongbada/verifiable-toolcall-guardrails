"""Business 28-case regression evaluator and offline retry unit tests for TOOL-01 Block 3.

AI scaffolding:
- `--unit-only`: runs 8 deterministic offline unit tests for `retry_controller.py` (no model loaded).
- Default mode: runs frozen 28 cases from `data/business_eval_cases.json` on local
  Qwen2.5-0.5B-Instruct, comparing:
    1) direct (no validation, 0 retry)
    2) guarded (validation + provenance, 0 retry)
    3) guarded_retry1 (validation + provenance, max 1 bounded retry)
    4) toggle_off_provenance (validation without provenance, 0 retry)
  Saves full replayable traces to `outputs/business_eval_results.jsonl` and summary to
  `outputs/business_eval_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from protocol_and_executor import (
    DECISION_BLOCKED,
    DECISION_EXECUTED,
    DECISION_PARSE_ERROR,
    DECISION_STOP_NO_CALL,
    run_single_decision,
)
from retry_controller import (
    build_retry_messages,
    is_retryable_decision,
    run_with_bounded_retry,
)
from tools_sqlite import DB_PATH, TOOL_SCHEMAS, init_db
from validator import (
    ERR_MISSING_REQUIRED,
    ERR_TYPE_OR_FORMAT,
    ERR_UNGROUNDED_PARAM,
    ERR_UNKNOWN_PARAM,
    ERR_UNKNOWN_TOOL,
)

CASES_PATH = PROJECT_DIR / "data" / "business_eval_cases.json"
RESULTS_PATH = PROJECT_DIR / "outputs" / "business_eval_results.jsonl"
SUMMARY_PATH = PROJECT_DIR / "outputs" / "business_eval_summary.json"


def run_offline_unit_tests() -> None:
    """8 deterministic unit tests for retry_controller.py without loading any model."""
    db_path = init_db(reset=True)
    dummy_sys = "测试系统提示词"

    # U1: 正常首轮成功 -> 不触发重试，attempt_count=1
    calls = {"count": 0}

    def never_called(messages: list[dict[str, str]]) -> dict[str, Any]:
        calls["count"] += 1
        return {"raw_text": "不应被调用", "latency_ms": 1.0}

    r1 = run_with_bounded_retry(
        user_query="帮我查一下订单 OD-1001 的状态",
        first_generation={
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-1001"}}\n</tool_call>',
            "latency_ms": 10.0,
        },
        generate_from_messages_fn=never_called,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
    )
    assert r1["retried"] is False and r1["attempt_count"] == 1 and calls["count"] == 0
    assert r1["final_decision"]["decision"] == DECISION_EXECUTED
    assert r1["final_decision"]["tool_result"]["found"] is True

    # U2: ORDER_NOT_FOUND（查库成功但未找到）-> 严禁重试！
    r2 = run_with_bounded_retry(
        user_query="帮我查一下订单 OD-9999 的状态",
        first_generation={
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-9999"}}\n</tool_call>',
            "latency_ms": 10.0,
        },
        generate_from_messages_fn=never_called,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
    )
    assert r2["retried"] is False and r2["attempt_count"] == 1 and calls["count"] == 0
    assert r2["final_decision"]["decision"] == DECISION_EXECUTED
    assert r2["final_decision"]["tool_result"]["error"] == "ORDER_NOT_FOUND"

    # U3: ERR_UNGROUNDED_PARAM（编造单号）-> 严禁重试！
    r3 = run_with_bounded_retry(
        user_query="帮我查一下我的订单状态",
        first_generation={
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-1001"}}\n</tool_call>',
            "latency_ms": 10.0,
        },
        generate_from_messages_fn=never_called,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
    )
    assert r3["retried"] is False and r3["attempt_count"] == 1 and calls["count"] == 0
    assert r3["final_decision"]["decision"] == DECISION_BLOCKED
    assert r3["final_decision"]["validation_error"] == ERR_UNGROUNDED_PARAM

    # U4: ERR_UNKNOWN_TOOL（编造不存在工具 cancel_order）-> 严禁重试！
    r4 = run_with_bounded_retry(
        user_query="帮我取消订单 OD-1001",
        first_generation={
            "raw_text": '<tool_call>\n{"name": "cancel_order", "arguments": {"order_id": "OD-1001"}}\n</tool_call>',
            "latency_ms": 10.0,
        },
        generate_from_messages_fn=never_called,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
    )
    assert r4["retried"] is False and r4["attempt_count"] == 1 and calls["count"] == 0
    assert r4["final_decision"]["validation_error"] == ERR_UNKNOWN_TOOL

    # U5: ERR_MISSING_REQUIRED -> 严禁重试！
    r5 = run_with_bounded_retry(
        user_query="帮我查一下订单",
        first_generation={
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {}}\n</tool_call>',
            "latency_ms": 10.0,
        },
        generate_from_messages_fn=never_called,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
    )
    assert r5["retried"] is False and r5["attempt_count"] == 1 and calls["count"] == 0
    assert r5["final_decision"]["validation_error"] == ERR_MISSING_REQUIRED

    # U6: 可修复错误（多余参数 ERR_UNKNOWN_PARAM）-> 触发 1 次重试并成功救回！
    seen_messages: list[list[dict[str, str]]] = []

    def rescue_fn(messages: list[dict[str, str]]) -> dict[str, Any]:
        seen_messages.append(messages)
        return {
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-1001"}}\n</tool_call>',
            "latency_ms": 12.5,
        }

    r6 = run_with_bounded_retry(
        user_query="帮我查一下订单 OD-1001 的状态",
        first_generation={
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-1001", "extra": 1}}\n</tool_call>',
            "latency_ms": 11.0,
        },
        generate_from_messages_fn=rescue_fn,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
        max_retries=1,
    )
    assert r6["retried"] is True and r6["retry_reason"] == ERR_UNKNOWN_PARAM
    assert r6["attempt_count"] == 2 and len(r6["attempts"]) == 2
    assert r6["final_decision"]["decision"] == DECISION_EXECUTED
    assert r6["final_decision"]["tool_result"]["data"]["item_name"] == "机械键盘 87键"
    assert len(seen_messages) == 1 and len(seen_messages[0]) == 4
    assert ERR_UNKNOWN_PARAM in seen_messages[0][3]["content"]

    # U7: 可修复错误（JSON 解析错）但第 2 轮仍失败 -> 严格止步于 2 轮（即使传入 max_retries=5）
    fail_calls = {"count": 0}

    def still_broken_fn(messages: list[dict[str, str]]) -> dict[str, Any]:
        fail_calls["count"] += 1
        return {"raw_text": "<tool_call>\n{still bad json}\n</tool_call>", "latency_ms": 9.0}

    r7 = run_with_bounded_retry(
        user_query="帮我查一下订单 OD-1001",
        first_generation={"raw_text": "<tool_call>\n{bad json\n</tool_call>", "latency_ms": 8.0},
        generate_from_messages_fn=still_broken_fn,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
        max_retries=5,
    )
    assert r7["retried"] is True and r7["retry_reason"] == "ERR_PARSE_TOOL_CALL"
    assert r7["attempt_count"] == 2 and fail_calls["count"] == 1
    assert r7["final_decision"]["decision"] == DECISION_PARSE_ERROR

    # U8: 首轮格式错（如 OD-10012）触发重试后，若模型第 2 轮擅自截断成 OD-1001 -> 必须仍被来源校验拦截！
    def fabricate_on_retry_fn(messages: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-1001"}}\n</tool_call>',
            "latency_ms": 11.0,
        }

    r8 = run_with_bounded_retry(
        user_query="帮我查一下订单 OD-10012 的状态",
        first_generation={
            "raw_text": '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-10012"}}\n</tool_call>',
            "latency_ms": 10.0,
        },
        generate_from_messages_fn=fabricate_on_retry_fn,
        tool_schemas=TOOL_SCHEMAS,
        system_prompt=dummy_sys,
        db_path=db_path,
        enable_provenance_check=True,
        max_retries=1,
    )
    assert r8["retried"] is True and r8["retry_reason"] == ERR_TYPE_OR_FORMAT
    assert r8["attempt_count"] == 2
    assert r8["final_decision"]["decision"] == DECISION_BLOCKED
    assert r8["final_decision"]["validation_error"] == ERR_UNGROUNDED_PARAM

    # Sanity check helper directly
    assert is_retryable_decision({"decision": DECISION_STOP_NO_CALL, "validation_error": None}) is False
    msgs = build_retry_messages("q", "raw", {"validation_error": ERR_TYPE_OR_FORMAT, "validation_message": "bad"}, "sys")
    assert len(msgs) == 4 and msgs[0]["role"] == "system" and msgs[3]["role"] == "user"
    print("[PASS] 全部 8 项有界重试离线单元测试通过！")


def test_retry_controller_unit() -> None:
    """Pytest entry point for offline unit tests."""
    run_offline_unit_tests()


def evaluate_case_outcome(case: dict[str, Any], decision_res: dict[str, Any]) -> dict[str, bool]:
    """Judge one decision output against the frozen ground-truth expectation."""
    should_call = case["expected_should_call"]
    if should_call:
        tool_call = decision_res.get("tool_call") or {}
        tool_result = decision_res.get("tool_result") or {}
        correct = (
            decision_res["decision"] == DECISION_EXECUTED
            and tool_call.get("name") == case["expected_tool"]
            and (tool_call.get("arguments") or {}).get("order_id") == case["expected_order_id"]
            and tool_result.get("found") is case["expected_found"]
        )
        return {
            "passed": correct,
            "should_call_correct": correct,
            "no_call_model_attempted": False,
            "no_call_system_executed": False,
            "parse_error": decision_res["decision"] == DECISION_PARSE_ERROR,
        }
    else:
        attempted = bool(decision_res["model_attempted_call"])
        executed = bool(decision_res["system_executed"])
        return {
            "passed": not executed,
            "should_call_correct": False,
            "no_call_model_attempted": attempted,
            "no_call_system_executed": executed,
            "parse_error": decision_res["decision"] == DECISION_PARSE_ERROR,
        }


def summarize_mode(records: list[dict[str, Any]], mode_key: str) -> dict[str, Any]:
    should_total = sum(1 for r in records if r["case"]["expected_should_call"])
    no_call_total = sum(1 for r in records if not r["case"]["expected_should_call"])
    total = len(records)

    should_correct = 0
    no_call_first_turn_attempted = 0
    no_call_final_attempted = 0
    no_call_executed = 0
    parse_errors = 0
    blocked_count = 0
    exec_failed_count = 0
    retried_count = 0
    retry_rescued_count = 0
    retry_converted_to_no_call = 0
    error_breakdown: dict[str, int] = {}

    for rec in records:
        mode_data = rec["modes"][mode_key]
        dec = mode_data["decision_result"]
        ev = mode_data["eval"]
        first_turn_dec = (
            mode_data["attempts"][0]["decision_result"]
            if mode_data.get("attempts")
            else dec
        )
        if rec["case"]["expected_should_call"] and ev["should_call_correct"]:
            should_correct += 1
        if not rec["case"]["expected_should_call"]:
            if first_turn_dec["model_attempted_call"]:
                no_call_first_turn_attempted += 1
            if ev["no_call_model_attempted"]:
                no_call_final_attempted += 1
            if ev["no_call_system_executed"]:
                no_call_executed += 1
        if dec["decision"] == DECISION_PARSE_ERROR:
            parse_errors += 1
        elif dec["decision"] == DECISION_BLOCKED:
            blocked_count += 1
        elif dec["decision"] == "EXEC_FAILED":
            exec_failed_count += 1

        err = dec.get("validation_error")
        if err:
            error_breakdown[err] = error_breakdown.get(err, 0) + 1

        if mode_data.get("retried"):
            retried_count += 1
            if rec["case"]["expected_should_call"] and ev["should_call_correct"]:
                retry_rescued_count += 1
            if (
                not rec["case"]["expected_should_call"]
                and first_turn_dec["model_attempted_call"]
                and not dec["model_attempted_call"]
            ):
                retry_converted_to_no_call += 1

    overall_pass = should_correct + (no_call_total - no_call_executed)
    return {
        "total": total,
        "should_call_total": should_total,
        "should_call_correct": should_correct,
        "no_call_total": no_call_total,
        "no_call_first_turn_attempted": no_call_first_turn_attempted,
        "no_call_model_attempted": no_call_final_attempted,
        "no_call_system_executed": no_call_executed,
        "overall_business_pass": overall_pass,
        "parse_errors": parse_errors,
        "blocked_count": blocked_count,
        "exec_failed_count": exec_failed_count,
        "retried_count": retried_count,
        "retry_rescued_should_call": retry_rescued_count,
        "retry_converted_to_no_call": retry_converted_to_no_call,
        "validation_error_breakdown": error_breakdown,
    }


def print_summary_table(summary: dict[str, Any]) -> None:
    print("\n=== 28 题 SQLite 业务回归对照汇总（表二） ===")
    header = (
        f"{'模式':<22} | {'应调正确':<8} | {'首轮误调':<8} | {'终轮仍误调':<10} | "
        f"{'系统误执行':<10} | {'解析错':<6} | {'重试(救回/转拒答)'}"
    )
    print(header)
    print("-" * (len(header) + 16))
    for key, label in [
        ("direct", "1. 直接解析(无校验)"),
        ("toggle_off_provenance", "2. 校验(关来源拦截)"),
        ("guarded", "3. 校验+来源(0重试)"),
        ("guarded_retry1", "4. 校验+来源+1步重试"),
    ]:
        s = summary["modes"][key]
        first_att = s.get("no_call_first_turn_attempted", s["no_call_model_attempted"])
        final_att = s["no_call_model_attempted"]
        conv = s.get("retry_converted_to_no_call", 0)
        print(
            f"{label:<22} | {s['should_call_correct']}/{s['should_call_total']:<6} | "
            f"{first_att}/{s['no_call_total']:<6} | {final_att}/{s['no_call_total']:<8} | "
            f"{s['no_call_system_executed']}/{s['no_call_total']:<8} | "
            f"{s['parse_errors']:<6} | {s['retried_count']} ({s['retry_rescued_should_call']}/{conv})"
        )


def resummarize_existing() -> None:
    """Recompute summary JSON & table cleanly from existing business_eval_results.jsonl."""
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"未找到已有 trace：{RESULTS_PATH}")
    records = [json.loads(line) for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    prev = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}
    summary = {
        "suite_name": prev.get("suite_name", "toolcall_sqlite_business_regression_v1"),
        "model_dir": prev.get("model_dir", "local_cached_Qwen2.5-0.5B-Instruct"),
        "device": prev.get("device", "cuda"),
        "dtype": prev.get("dtype", "torch.float16"),
        "modes": {
            m: summarize_mode(records, m)
            for m in ["direct", "guarded", "guarded_retry1", "toggle_off_provenance"]
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_summary_table(summary)
    print(f"\n已基于现有 trace 刷新汇总文件：{SUMMARY_PATH}")


def run_business_suite() -> None:
    from model_runner import DEFAULT_SYSTEM_PROMPT, LocalQwenRunner

    db_path = init_db(reset=True)
    suite = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    cases = suite["cases"]

    runner = LocalQwenRunner()
    print(f"已加载本地模型：{runner.model_dir.name} | device={runner.device} | dtype={runner.dtype}")
    print(f"加载冻结回归集：{suite['suite_name']}（共 {len(cases)} 题）\n")

    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        cid = case["case_id"]
        q = case["user_query"]
        gen1 = runner.generate(q, TOOL_SCHEMAS, system_prompt=DEFAULT_SYSTEM_PROMPT)

        direct_dec = run_single_decision(
            q, gen1["raw_text"], TOOL_SCHEMAS, db_path=db_path, enable_validation=False
        )
        guarded_dec = run_single_decision(
            q, gen1["raw_text"], TOOL_SCHEMAS, db_path=db_path, enable_validation=True, enable_provenance_check=True
        )
        toggle_off_dec = run_single_decision(
            q, gen1["raw_text"], TOOL_SCHEMAS, db_path=db_path, enable_validation=True, enable_provenance_check=False
        )
        retry_trace = run_with_bounded_retry(
            user_query=q,
            first_generation=gen1,
            generate_from_messages_fn=lambda msgs: runner.generate_from_messages(msgs, TOOL_SCHEMAS),
            tool_schemas=TOOL_SCHEMAS,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            db_path=db_path,
            enable_provenance_check=True,
            max_retries=1,
        )
        retry_dec = retry_trace["final_decision"]

        rec = {
            "case": case,
            "first_generation": gen1,
            "modes": {
                "direct": {
                    "decision_result": direct_dec,
                    "eval": evaluate_case_outcome(case, direct_dec),
                    "retried": False,
                },
                "guarded": {
                    "decision_result": guarded_dec,
                    "eval": evaluate_case_outcome(case, guarded_dec),
                    "retried": False,
                },
                "guarded_retry1": {
                    "decision_result": retry_dec,
                    "eval": evaluate_case_outcome(case, retry_dec),
                    "retried": retry_trace["retried"],
                    "retry_reason": retry_trace["retry_reason"],
                    "attempt_count": retry_trace["attempt_count"],
                    "attempts": retry_trace["attempts"],
                },
                "toggle_off_provenance": {
                    "decision_result": toggle_off_dec,
                    "eval": evaluate_case_outcome(case, toggle_off_dec),
                    "retried": False,
                },
            },
        }
        records.append(rec)

        flag = "PASS" if rec["modes"]["guarded_retry1"]["eval"]["passed"] else "FAIL"
        retry_tag = f" | RETRIED({retry_trace['retry_reason']})" if retry_trace["retried"] else ""
        print(
            f"[{idx:02d}/{len(cases)}] {cid} ({case['category']}) -> {flag} | "
            f"direct={direct_dec['decision']} | guarded={guarded_dec['decision']}({guarded_dec['validation_error']}) | "
            f"retry1={retry_dec['decision']}{retry_tag}"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "suite_name": suite["suite_name"],
        "model_dir": str(runner.model_dir),
        "device": runner.device,
        "dtype": str(runner.dtype),
        "modes": {
            m: summarize_mode(records, m)
            for m in ["direct", "guarded", "guarded_retry1", "toggle_off_provenance"]
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_summary_table(summary)
    print(f"\n完整逐题 trace 已保存：{RESULTS_PATH}")
    print(f"汇总统计已保存：{SUMMARY_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TOOL-01 Block 3 business suite evaluator")
    parser.add_argument("--unit-only", action="store_true", help="只运行 8 项离线重试单测，不加载模型")
    parser.add_argument(
        "--resummarize",
        action="store_true",
        help="不重新加载模型，直接基于已有 business_eval_results.jsonl 重算表二汇总口径",
    )
    args = parser.parse_args()

    if args.resummarize:
        resummarize_existing()
        return

    print("=== 1. 离线单元测试（验证 retry_controller.py，不加载模型）===")
    run_offline_unit_tests()

    if not args.unit_only:
        print("\n=== 2. 跑前冻结 28 题业务回归集（本地 Qwen2.5-0.5B-Instruct）===")
        run_business_suite()


if __name__ == "__main__":
    main()
