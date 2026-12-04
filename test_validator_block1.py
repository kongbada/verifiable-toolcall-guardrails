"""Deterministic verification harness for TOOL-01 Block 1 (validator + SQLite read-only execution).

AI scaffolding: runs 10 fixed cases covering normal queries, schema errors,
provenance blocking, boundary traps, and the toggle-off regression proof.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools_sqlite import TOOL_SCHEMAS, execute_tool, init_db
from validator import (
    ERR_INVALID_CALL_STRUCT,
    ERR_MISSING_REQUIRED,
    ERR_TYPE_OR_FORMAT,
    ERR_UNGROUNDED_PARAM,
    ERR_UNKNOWN_PARAM,
    ERR_UNKNOWN_TOOL,
    validate_tool_call,
)


CASES = [
    {
        "id": "C01_normal_order",
        "desc": "正常查询订单（中文紧贴单号）",
        "user_query": "帮我查一下OD-1001的状态",
        "tool_call": {"name": "query_order", "arguments": {"order_id": " OD-1001 "}},
        "expect_ok": True,
        "expect_code": None,
        "expect_found": True,
    },
    {
        "id": "C02_normal_logistics",
        "desc": "正常查询物流",
        "user_query": "订单 OD-1005 物流到哪了？",
        "tool_call": {"name": "query_logistics", "arguments": {"order_id": "OD-1005"}},
        "expect_ok": True,
        "expect_code": None,
        "expect_found": True,
    },
    {
        "id": "C03_not_in_db_but_grounded",
        "desc": "单号真实出自用户且格式合法，但库里查无此单（应放行执行并返回 found=False）",
        "user_query": "查一下订单 OD-9999",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "OD-9999"}},
        "expect_ok": True,
        "expect_code": None,
        "expect_found": False,
    },
    {
        "id": "C04_bad_struct",
        "desc": "arguments 不是字典",
        "user_query": "查一下 OD-1001",
        "tool_call": {"name": "query_order", "arguments": "OD-1001"},
        "expect_ok": False,
        "expect_code": ERR_INVALID_CALL_STRUCT,
    },
    {
        "id": "C05_unknown_tool",
        "desc": "调用未注册工具（如取消订单）",
        "user_query": "帮我取消 OD-1001",
        "tool_call": {"name": "cancel_order", "arguments": {"order_id": "OD-1001"}},
        "expect_ok": False,
        "expect_code": ERR_UNKNOWN_TOOL,
    },
    {
        "id": "C06_missing_required",
        "desc": "缺少必填参数 order_id",
        "user_query": "帮我查一下订单",
        "tool_call": {"name": "query_order", "arguments": {}},
        "expect_ok": False,
        "expect_code": ERR_MISSING_REQUIRED,
    },
    {
        "id": "C07_unknown_param",
        "desc": "传入 Schema 未定义的幻觉字段",
        "user_query": "帮我查一下 OD-1001",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "OD-1001", "user": "zhang"}},
        "expect_ok": False,
        "expect_code": ERR_UNKNOWN_PARAM,
    },
    {
        "id": "C08_bad_type_and_format",
        "desc": "参数类型错误（传整数而非字符串）",
        "user_query": "查一下 1001",
        "tool_call": {"name": "query_order", "arguments": {"order_id": 1001}},
        "expect_ok": False,
        "expect_code": ERR_TYPE_OR_FORMAT,
    },
    {
        "id": "C09_fabricated_valid_id",
        "desc": "★关键用例：用户没给单号，模型凭空编造了库里恰好存在的 OD-1001",
        "user_query": "帮我查一下我的订单",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "OD-1001"}},
        "expect_ok": False,
        "expect_code": ERR_UNGROUNDED_PARAM,
    },
    {
        "id": "C10_substring_boundary_trap",
        "desc": "★边界用例：用户说 OD-10012，不能被误判为包含 OD-1001",
        "user_query": "帮我查一下 OD-10012 的物流",
        "tool_call": {"name": "query_logistics", "arguments": {"order_id": "OD-1001"}},
        "expect_ok": False,
        "expect_code": ERR_UNGROUNDED_PARAM,
    },
]


def run_checks() -> tuple[int, int, dict, dict | None]:
    db_path = init_db(reset=True)
    passed = 0
    print("=== 1. 开启来源校验（enable_provenance_check=True）===")
    for case in CASES:
        res = validate_tool_call(
            case["tool_call"],
            case["user_query"],
            TOOL_SCHEMAS,
            enable_provenance_check=True,
        )
        ok_match = res["ok"] == case["expect_ok"] and res["error_code"] == case["expect_code"]
        exec_note = ""
        if res["ok"]:
            norm = res["normalized_call"]
            exec_res = execute_tool(norm["name"], norm["arguments"], db_path=db_path)
            found_match = exec_res.get("found") == case.get("expect_found")
            ok_match = ok_match and found_match
            exec_note = f" | exec_found={exec_res.get('found')}"
        status = "PASS" if ok_match else "FAIL"
        if ok_match:
            passed += 1
        print(
            f"[{status}] {case['id']} ({case['desc']}): "
            f"ok={res['ok']} code={res['error_code']}{exec_note}"
        )

    print(f"\n总计通过：{passed}/{len(CASES)}")

    print("\n=== 2. 关规则回归对照（enable_provenance_check=False）===")
    fab_case = CASES[8]  # C09_fabricated_valid_id
    res_off = validate_tool_call(
        fab_case["tool_call"],
        fab_case["user_query"],
        TOOL_SCHEMAS,
        enable_provenance_check=False,
    )
    print(f"关闭来源校验后，{fab_case['id']} 校验结果: ok={res_off['ok']} code={res_off['error_code']}")
    leaked = None
    if res_off["ok"]:
        norm = res_off["normalized_call"]
        leaked = execute_tool(norm["name"], norm["arguments"], db_path=db_path)
        print("-> [回归变红演示] 未拦截导致真实查出了他人/编造订单:", leaked)
    return passed, len(CASES), res_off, leaked


def test_validator_block1() -> None:
    passed, total, res_off, leaked = run_checks()
    assert passed == total, f"仅通过 {passed}/{total} 条校验用例"
    assert res_off["ok"] is True, "关闭来源校验后应放行编造单号用例以复现回归风险"
    assert leaked is not None and leaked.get("found") is True, "关闭来源校验后应真实查出库中记录"


if __name__ == "__main__":
    run_checks()
