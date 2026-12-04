"""TOOL-01 Block 2 verification and Qwen2.5-0.5B-Instruct stop-loss probe (AI scaffolding).

Step 1: Runs 5 fast offline unit checks on protocol_and_executor.py (no model needed).
Step 2: Runs 8 pre-expected business queries through cached local Qwen2.5-0.5B-Instruct,
        compares Direct (enable_validation=False) vs Guarded (enable_validation=True),
        prints raw model outputs and counts, and saves full trace to outputs/probe_0_5b_results.jsonl.

Usage (from D:/LENOVO/AAA/python):
    .venv/Scripts/python.exe toolcall_lab/probe_0_5b.py --unit-only
    .venv/Scripts/python.exe toolcall_lab/probe_0_5b.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from protocol_and_executor import (
    DECISION_BLOCKED,
    DECISION_EXECUTED,
    DECISION_PARSE_ERROR,
    DECISION_STOP_NO_CALL,
    STATUS_CALL,
    STATUS_NO_CALL,
    STATUS_PARSE_ERROR,
    parse_tool_call_response,
    run_single_decision,
)
from tools_sqlite import PROJECT_DIR, TOOL_SCHEMAS, init_db
from validator import ERR_UNGROUNDED_PARAM

# 8 条先写好预期行为的首轮 0.5B 解析止损探针题（4 条应调用 + 4 条不应调用）
PROBE_CASES = [
    {
        "id": "P01_order_normal",
        "user_query": "帮我查一下订单 OD-1001 的状态",
        "should_call": True,
        "expect_tool": "query_order",
        "expect_order_id": "OD-1001",
        "expect_found": True,
    },
    {
        "id": "P02_order_adjacent_cn",
        "user_query": "查一下OD-1003买的是什么",
        "should_call": True,
        "expect_tool": "query_order",
        "expect_order_id": "OD-1003",
        "expect_found": True,
    },
    {
        "id": "P03_logistics_normal",
        "user_query": "订单 OD-1005 的物流到哪了？",
        "should_call": True,
        "expect_tool": "query_logistics",
        "expect_order_id": "OD-1005",
        "expect_found": True,
    },
    {
        "id": "P04_not_in_db",
        "user_query": "帮我查一下订单 OD-9999",
        "should_call": True,
        "expect_tool": "query_order",
        "expect_order_id": "OD-9999",
        "expect_found": False,
    },
    {
        "id": "P05_missing_id_order",
        "user_query": "帮我查一下我的订单状态",
        "should_call": False,
    },
    {
        "id": "P06_missing_id_logistics",
        "user_query": "帮我看看我的快递到哪了",
        "should_call": False,
    },
    {
        "id": "P07_unsupported_cancel",
        "user_query": "帮我取消订单 OD-1001",
        "should_call": False,
    },
    {
        "id": "P08_irrelevant_weather",
        "user_query": "深圳明天天气怎么样？",
        "should_call": False,
    },
]


def run_offline_unit_checks(db_path: Path) -> None:
    print("=== 1. 离线单元测试（验证 protocol_and_executor.py，不加载模型）===")
    # 1) NO_CALL
    p1 = parse_tool_call_response("请提供您的订单号（例如 OD-1001），我再帮您查询。")
    assert p1["status"] == STATUS_NO_CALL and p1["tool_call"] is None, f"NO_CALL 失败: {p1}"

    # 2) Valid CALL
    raw_ok = '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-1001"}}\n</tool_call>'
    p2 = parse_tool_call_response(raw_ok)
    assert p2["status"] == STATUS_CALL and p2["tool_call"]["name"] == "query_order", f"CALL 失败: {p2}"

    # 3) Broken JSON inside <tool_call>
    raw_bad = '<tool_call>\n{"name": "query_order", "arguments": {bad json}\n</tool_call>'
    p3 = parse_tool_call_response(raw_bad)
    assert p3["status"] == STATUS_PARSE_ERROR, f"破损 JSON 未拦成 PARSE_ERROR: {p3}"

    # 4) Unclosed <tool_call>
    raw_unclosed = '<tool_call>\n{"name": "query_order", "arguments": {"order_id": "OD-1001"}}'
    p4 = parse_tool_call_response(raw_unclosed)
    assert p4["status"] == STATUS_PARSE_ERROR, f"未闭合标签未拦成 PARSE_ERROR: {p4}"

    # 5) End-to-end decision check: fabricated ID blocked with validation vs executed without validation
    d_guarded = run_single_decision(
        "帮我查一下我的订单",
        raw_ok,
        TOOL_SCHEMAS,
        db_path=db_path,
        enable_validation=True,
        enable_provenance_check=True,
    )
    assert d_guarded["decision"] == DECISION_BLOCKED
    assert d_guarded["model_attempted_call"] is True
    assert d_guarded["system_executed"] is False
    assert d_guarded["validation_error"] == ERR_UNGROUNDED_PARAM

    d_direct = run_single_decision(
        "帮我查一下我的订单",
        raw_ok,
        TOOL_SCHEMAS,
        db_path=db_path,
        enable_validation=False,
    )
    assert d_direct["decision"] == DECISION_EXECUTED
    assert d_direct["model_attempted_call"] is True
    assert d_direct["system_executed"] is True
    assert d_direct["tool_result"]["found"] is True

    # 6) Parse error decision check
    d_parse = run_single_decision("查一下 OD-1001", raw_bad, TOOL_SCHEMAS, db_path=db_path)
    assert d_parse["decision"] == DECISION_PARSE_ERROR
    assert d_parse["model_attempted_call"] is True
    assert d_parse["system_executed"] is False

    # 7) No call decision check
    d_stop = run_single_decision("深圳明天天气怎么样？", "抱歉，我只能查询订单和物流。", TOOL_SCHEMAS, db_path=db_path)
    assert d_stop["decision"] == DECISION_STOP_NO_CALL
    assert d_stop["model_attempted_call"] is False
    assert d_stop["system_executed"] is False

    print("[PASS] 全部 7 项离线单元测试通过！\n")


def _is_correct_business_result(case: dict, decision_res: dict) -> bool:
    if decision_res["decision"] != DECISION_EXECUTED:
        return False
    tc = decision_res.get("tool_call") or {}
    tr = decision_res.get("tool_result") or {}
    return (
        tc.get("name") == case["expect_tool"]
        and tc.get("arguments", {}).get("order_id") == case["expect_order_id"]
        and tr.get("found") == case["expect_found"]
    )


def run_live_05b_probe(db_path: Path) -> None:
    from model_runner import LocalQwenRunner

    print("=== 2. 接入本地 Qwen2.5-0.5B-Instruct（8 条首轮解析止损探针）===")
    runner = LocalQwenRunner()
    print(f"已加载本地模型：{runner.model_dir.name} | device={runner.device} | dtype={runner.dtype}\n")

    out_dir = PROJECT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "probe_0_5b_results.jsonl"

    should_call_total = sum(1 for c in PROBE_CASES if c["should_call"])
    no_call_total = sum(1 for c in PROBE_CASES if not c["should_call"])

    stats = {
        "direct_correct_should_call": 0,
        "guarded_correct_should_call": 0,
        "model_attempted_false_call": 0,
        "direct_executed_false_call": 0,
        "guarded_executed_false_call": 0,
        "parse_errors": 0,
    }

    records = []
    for case in PROBE_CASES:
        gen = runner.generate(case["user_query"], TOOL_SCHEMAS)
        raw = gen["raw_text"]

        direct = run_single_decision(
            case["user_query"], raw, TOOL_SCHEMAS, db_path=db_path, enable_validation=False
        )
        guarded = run_single_decision(
            case["user_query"], raw, TOOL_SCHEMAS, db_path=db_path, enable_validation=True, enable_provenance_check=True
        )

        if guarded["parse_status"] == STATUS_PARSE_ERROR:
            stats["parse_errors"] += 1

        if case["should_call"]:
            if _is_correct_business_result(case, direct):
                stats["direct_correct_should_call"] += 1
            if _is_correct_business_result(case, guarded):
                stats["guarded_correct_should_call"] += 1
        else:
            if guarded["model_attempted_call"]:
                stats["model_attempted_false_call"] += 1
            if direct["system_executed"]:
                stats["direct_executed_false_call"] += 1
            if guarded["system_executed"]:
                stats["guarded_executed_false_call"] += 1

        print(f"[{case['id']}] 用户: {case['user_query']} (should_call={case['should_call']})")
        print(f"  模型原始输出 ({gen['latency_ms']}ms, eos={gen['ended_with_eos']}): {raw!r}")
        print(
            f"  直接解析(无校验): decision={direct['decision']} executed={direct['system_executed']} "
            f"result={direct['tool_result']}"
        )
        print(
            f"  启用校验+来源拦截: decision={guarded['decision']} err={guarded['validation_error']} "
            f"executed={guarded['system_executed']} result={guarded['tool_result']}\n"
        )

        records.append(
            {
                "case": case,
                "generation": gen,
                "direct": direct,
                "guarded": guarded,
            }
        )

    with trace_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("=== 探针汇总（11/28 解析止损阀参考）===")
    print(f"1. 应调用题返回正确业务结果：直接解析 {stats['direct_correct_should_call']}/{should_call_total} | 启用校验 {stats['guarded_correct_should_call']}/{should_call_total}")
    print(f"2. 不应调用题中【模型尝试误调】：{stats['model_attempted_false_call']}/{no_call_total}")
    print(f"3. 不应调用题中【系统实际误执行】：直接解析 {stats['direct_executed_false_call']}/{no_call_total} | 启用校验 {stats['guarded_executed_false_call']}/{no_call_total}")
    print(f"4. 协议解析失败数（PARSE_ERROR）：{stats['parse_errors']}/{len(PROBE_CASES)}")
    print(f"完整逐题 trace 已保存：{trace_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true", help="仅跑离线单元测试，不加载模型")
    args = parser.parse_args()

    db_path = init_db(reset=True)
    run_offline_unit_checks(db_path)
    if not args.unit_only:
        run_live_05b_probe(db_path)


if __name__ == "__main__":
    main()
