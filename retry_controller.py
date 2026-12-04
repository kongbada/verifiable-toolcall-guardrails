"""Bounded 1-step retry controller for TOOL-01 Block 3.

本人核心实现文件：
1. is_retryable_decision: 严格白名单判断单次决策是否允许触发 1 步有界重试。
2. build_retry_messages: 构造带具体错误反馈的重试对话消息。
3. run_with_bounded_retry: 执行首轮决策，仅在命中可修复错误且 max_retries >= 1 时重试 1 次，
   且重试结果仍必须经过完整的校验与来源拦截。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from protocol_and_executor import (
    DECISION_BLOCKED,
    DECISION_PARSE_ERROR,
    run_single_decision,
)
from tools_sqlite import DB_PATH
from validator import (
    ERR_INVALID_CALL_STRUCT,
    ERR_TYPE_OR_FORMAT,
    ERR_UNKNOWN_PARAM,
)

# 仅允许对“协议/格式/多余字段”类可修复错误触发最多 1 次重试。
# 严禁将 ORDER_NOT_FOUND / LOGISTICS_NOT_FOUND / ERR_UNGROUNDED_PARAM /
# ERR_MISSING_REQUIRED / ERR_UNKNOWN_TOOL 加入白名单！
REPAIRABLE_ERRORS: set[str] = {
    "ERR_PARSE_TOOL_CALL",
    ERR_INVALID_CALL_STRUCT,
    ERR_UNKNOWN_PARAM,
    ERR_TYPE_OR_FORMAT,
}


def is_retryable_decision(decision_result: dict[str, Any]) -> bool:
    """判断首轮决策结果是否允许触发 1 次有界重试。

    规则约定：
    - 仅当 decision_result["decision"] 是 DECISION_PARSE_ERROR 或 DECISION_BLOCKED，
      且 decision_result["validation_error"] 在 REPAIRABLE_ERRORS 中时，返回 True。
    - 其余所有情况（包括 DECISION_EXECUTED 无论 found=True/False、DECISION_STOP_NO_CALL、
      ERR_UNGROUNDED_PARAM、ERR_MISSING_REQUIRED、ERR_UNKNOWN_TOOL 等）一律返回 False。
    """
    # TODO(本人实现): 实现可重试白名单判断
    if (decision_result["decision"] == DECISION_BLOCKED or decision_result["decision"] == DECISION_PARSE_ERROR) and decision_result["validation_error"] in REPAIRABLE_ERRORS:
        return True
    return False


def build_retry_messages(
    user_query: str,
    first_raw_text: str,
    decision_result: dict[str, Any],
    system_prompt: str,
) -> list[dict[str, str]]:
    """为单次重试构造 4 条对话消息（system -> user -> assistant -> user 错误反馈）。

    要求：
    - 返回一个长度为 4 的 list[dict[str, str]]：
      1. {"role": "system", "content": system_prompt}
      2. {"role": "user", "content": user_query}
      3. {"role": "assistant", "content": first_raw_text}
      4. {"role": "user", "content": feedback}
    - 第 4 条 feedback 中必须包含：
      - decision_result["validation_error"]（错误码）
      - decision_result["validation_message"]（可读报错说明）
      - 明确要求：仅修复工具调用的 JSON/参数格式问题，绝不可编造用户原文未提供的订单号；
        如果用户并未提供合法订单号，请直接用中文反问或说明，不要调用工具。
    """
    # TODO(本人实现): 构造重试消息列表
    feedback = (f"ERROR:{decision_result['validation_error']},MESSAGE:{decision_result['validation_message']}.明确要求：仅修复工具调用的 JSON/参数格式问题，绝不可编造用户原文未提供的订单号；如果用户并未提供合法订单号，请直接用中文反问或说明，不要调用工具。")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
        {"role": "assistant", "content": first_raw_text},
        {"role": "user", "content": feedback},
    ]


def run_with_bounded_retry(
    user_query: str,
    first_generation: dict[str, Any],
    generate_from_messages_fn: Callable[[list[dict[str, str]]], dict[str, Any]],
    tool_schemas: dict[str, dict[str, Any]],
    system_prompt: str,
    db_path: Path = DB_PATH,
    enable_provenance_check: bool = True,
    max_retries: int = 1,
) -> dict[str, Any]:
    """在启用校验层的条件下执行单轮决策，并在严格边界内允许最多 1 次重试。

    参数说明：
        user_query: 用户原始提问。
        first_generation: 首轮模型生成结果字典，至少含 "raw_text"（可选含 "latency_ms"）。
        generate_from_messages_fn: 回调函数，接收 messages(list[dict])，返回下一轮模型生成字典（含 "raw_text"）。
        tool_schemas: 业务工具 Schema 字典。
        system_prompt: 当前使用的系统提示词。
        db_path: SQLite 数据库路径。
        enable_provenance_check: 是否启用订单号来源拦截（默认 True）。
        max_retries: 允许的最大重试次数（设为 0 表示禁用重试；>=1 时本系统最多也只执行 1 次重试）。

    返回字典（固定 5 个键）：
        {
            "final_decision": dict,      # 最终生效的 run_single_decision 返回值
            "retried": bool,             # 本题是否实际触发了重试
            "retry_reason": str | None,  # 触发重试时的首轮 validation_error；未重试则为 None
            "attempt_count": int,        # 实际执行轮数（1 或 2）
            "attempts": list[dict],      # 每轮详细记录，元素格式：
                                         # {"attempt": 1或2, "raw_text": str, "decision_result": dict, "latency_ms": float | None}
        }

    执行流程：
    1. 用 first_generation["raw_text"] 调用 run_single_decision(..., enable_validation=True, enable_provenance_check=enable_provenance_check) 得到 first_decision。
    2. 把第 1 轮记录放进 attempts 列表。
    3. 仅当 max_retries >= 1 且 is_retryable_decision(first_decision) 为 True 时：
       a. 调用 build_retry_messages 构造 retry_messages。
       b. 调用 second_generation = generate_from_messages_fn(retry_messages) 获取重试输出。
       c. 对 second_generation["raw_text"] 再次调用完整的 run_single_decision(..., enable_validation=True, enable_provenance_check=enable_provenance_check) 得到 second_decision（严禁绕过校验与来源拦截）。
       d. 将第 2 轮记录追加进 attempts，把 final_decision 更新为 second_decision，设置 retried=True、retry_reason=first_decision["validation_error"]。
       e. 无论第 2 轮是否成功，到此立即停止，绝不继续重试。
    4. 返回上述 5 键字典。
    """
    first_decision = run_single_decision(user_query, first_generation["raw_text"], tool_schemas, db_path, enable_validation=True,enable_provenance_check=enable_provenance_check)
    attempts = []
    attempts.append({
        "attempt": 1,
        "raw_text": first_generation["raw_text"],
        "decision_result": first_decision,
        "latency_ms": first_generation.get("latency_ms"),
    })
    if max_retries >= 1 and is_retryable_decision(first_decision):
        retry_messages = build_retry_messages(user_query, first_generation["raw_text"], first_decision, system_prompt)
        second_generation = generate_from_messages_fn(retry_messages)
        second_decision = run_single_decision(user_query, second_generation["raw_text"], tool_schemas, db_path, enable_validation=True,enable_provenance_check=enable_provenance_check)
        attempts.append({
            "attempt": 2,
            "raw_text": second_generation["raw_text"],
            "decision_result": second_decision,
            "latency_ms": second_generation.get("latency_ms"),
        })
        return {
            "final_decision": second_decision,
            "retried": True,
            "retry_reason": first_decision["validation_error"],
            "attempt_count": 2,
            "attempts": attempts,
        }
    else:
        return {
            "final_decision": first_decision,
            "retried": False,
            "retry_reason": None,
            "attempt_count": 1,
            "attempts": attempts,
        }

