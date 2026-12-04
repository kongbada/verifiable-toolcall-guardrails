"""Core <tool_call> Protocol Parser and Execution Router for TOOL-01 Block 2.

本人核心实现文件：
1. parse_tool_call_response: 解析 Qwen2.5 原始文本输出为 NO_CALL / CALL / PARSE_ERROR。
2. run_single_decision: 将模型原始输出接入校验层与只读 SQLite 执行层，并区分“模型尝试误调”与“系统实际误执行”。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tools_sqlite import DB_PATH, TOOL_REGISTRY, execute_tool
from validator import validate_tool_call

STATUS_NO_CALL = "NO_CALL"
STATUS_CALL = "CALL"
STATUS_PARSE_ERROR = "PARSE_ERROR"

DECISION_STOP_NO_CALL = "STOP_NO_CALL"
DECISION_PARSE_ERROR = "PARSE_ERROR"
DECISION_BLOCKED = "BLOCKED"
DECISION_EXECUTED = "EXECUTED"
DECISION_EXEC_FAILED = "EXEC_FAILED"


def parse_tool_call_response(raw_text: str) -> dict[str, Any]:
    """解析 Qwen2.5 的单轮原始输出文本。

    输入：
        raw_text: 模型解码后的字符串（已去掉 <|im_end|>）。
    返回字典（固定 4 个键）：
        {
            "status": STATUS_NO_CALL | STATUS_CALL | STATUS_PARSE_ERROR,
            "tool_call": dict | None,
            "raw_text": raw_text,
            "error": str | None,
        }

    规则约定：
    1. 若 raw_text 不是 str，直接返回 STATUS_PARSE_ERROR。
    2. 若 raw_text 中既不包含 "<tool_call>" 也不包含 "</tool_call>"：
       -> 视为模型没有发起工具调用（例如直接反问或拒绝），返回 STATUS_NO_CALL（tool_call=None, error=None）。
    3. 若包含上述任一标签，用正则 r"<tool_call>\\s*(.*?)\\s*</tool_call>" 配合 flags=re.DOTALL 提取全部匹配：
       - 若匹配数量 != 1（比如漏闭合标签、或一次吐出多个调用块）：返回 STATUS_PARSE_ERROR。
       - 用 json.loads(matches[0]) 解析内部文本：
         - 捕获 json.JSONDecodeError -> 返回 STATUS_PARSE_ERROR。
         - 若解析结果不是 dict（例如是 list、int、str）-> 返回 STATUS_PARSE_ERROR。
       - 全部通过 -> 返回 STATUS_CALL，tool_call 为解析出的 dict，error=None。
    """
    # TODO(本人实现): 实现 <tool_call> 协议解析
    if not isinstance(raw_text, str):
        return {
            "status": STATUS_PARSE_ERROR,
            "tool_call": None,
            "raw_text": raw_text,
            "error": "raw_text非str类型",
        }
    if "<tool_call>" not in raw_text and "</tool_call>" not in raw_text:
        return {"status": STATUS_NO_CALL, "tool_call": None, "raw_text": raw_text, "error": None}

    matchs = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw_text, flags=re.DOTALL)

    if len(matchs) != 1:
        return {"status": STATUS_PARSE_ERROR, "tool_call": None, "raw_text": raw_text, "error": "匹配到0或多个tool_call"}

    try:
        obj = json.loads(matchs[0])
    except json.JSONDecodeError:
        return {"status": STATUS_PARSE_ERROR, "tool_call": None, "raw_text": raw_text, "error": "json解析错误"}

    if not isinstance(obj, dict):
        return {"status": STATUS_PARSE_ERROR, "tool_call": None, "raw_text": raw_text, "error": "tool_call非dict类型"}

    return{
        "status": STATUS_CALL,
        "tool_call": obj,
        "raw_text": raw_text,
        "error": None
    }


def run_single_decision(
    user_query: str,
    raw_text: str,
    tool_schemas: dict[str, dict[str, Any]],
    db_path: Path = DB_PATH,
    enable_validation: bool = True,
    enable_provenance_check: bool = True,
) -> dict[str, Any]:
    """根据一次模型输出完成：解析 ->（可选校验）-> 只读执行分流。

    返回字典（固定字段，供对照表与 trace 日志使用）：
        {
            "decision": DECISION_STOP_NO_CALL | DECISION_PARSE_ERROR | DECISION_BLOCKED | DECISION_EXECUTED | DECISION_EXEC_FAILED,
            "parse_status": str,
            "model_attempted_call": bool,   # 模型是否尝试发起调用（CALL 或 PARSE_ERROR 均为 True，NO_CALL 为 False）
            "system_executed": bool,        # 系统是否真正执行了数据库工具
            "validation_error": str | None, # 拦截错误码（解析错记 "ERR_PARSE_TOOL_CALL"，放行记 None）
            "validation_message": str,      # 可读原因说明
            "tool_call": dict | None,       # 解析/规范化后的调用对象
            "tool_result": dict | None,     # execute_tool 返回结果；未执行则为 None
        }

    分流约定：
    1. 先调用 parsed = parse_tool_call_response(raw_text)。
    2. 若 parsed["status"] == STATUS_NO_CALL：
       -> decision=DECISION_STOP_NO_CALL, model_attempted_call=False, system_executed=False。
    3. 若 parsed["status"] == STATUS_PARSE_ERROR：
       -> decision=DECISION_PARSE_ERROR, model_attempted_call=True, system_executed=False,
          validation_error="ERR_PARSE_TOOL_CALL", validation_message=parsed["error"] or "解析失败"。
    4. 若 parsed["status"] == STATUS_CALL（此时 model_attempted_call=True）：
       - 分支 A（enable_validation=True，启用你的校验层）：
         a. 调用 v = validate_tool_call(parsed["tool_call"], user_query, tool_schemas, enable_provenance_check=enable_provenance_check)。
         b. 若 not v["ok"]：
            -> decision=DECISION_BLOCKED, system_executed=False,
               validation_error=v["error_code"], validation_message=v["message"],
               tool_call=parsed["tool_call"], tool_result=None。
         c. 若 v["ok"]：
            -> 用 norm = v["normalized_call"] 调用 execute_tool(norm["name"], norm["arguments"], db_path=db_path)，
               返回 decision=DECISION_EXECUTED, system_executed=True, validation_error=None,
               tool_call=norm, tool_result=exec_res。
       - 分支 B（enable_validation=False，无校验对照基线）：
         a. 不走 validate_tool_call，直接从 parsed["tool_call"] 取 name 和 arguments。
         b. 若 name 是 str 且 name in TOOL_REGISTRY 且 isinstance(arguments, dict)：
            用 try/except TypeError 尝试 execute_tool(name, arguments, db_path=db_path)：
            - 成功 -> decision=DECISION_EXECUTED, system_executed=True, tool_result=exec_res；
            - 报 TypeError（例如缺参或多余参导致函数签名报错）-> decision=DECISION_EXEC_FAILED, system_executed=False。
         c. 否则（工具不存在或 arguments 不是 dict）-> decision=DECISION_EXEC_FAILED, system_executed=False。
    """
    # TODO(本人实现): 实现单轮执行分流
    parsed = parse_tool_call_response(raw_text)
    if parsed["status"] == STATUS_NO_CALL:
        return {
            "decision": DECISION_STOP_NO_CALL,
            "parse_status": parsed["status"],
            "model_attempted_call": False,
            "system_executed": False,
            "validation_error": None,
            "validation_message": "",
            "tool_call": parsed["tool_call"],
            "tool_result": None
        }
    elif parsed["status"] == STATUS_PARSE_ERROR:
        return {
            "decision": DECISION_PARSE_ERROR,
            "parse_status": parsed["status"],
            "model_attempted_call": True,
            "system_executed": False,
            "validation_error": "ERR_PARSE_TOOL_CALL",
            "validation_message": parsed["error"],
            "tool_call": parsed["tool_call"],
            "tool_result": None
        }
    if enable_validation:
        v = validate_tool_call(parsed["tool_call"], user_query, tool_schemas, enable_provenance_check=enable_provenance_check)
        if not v["ok"]:
            return{
                "decision": DECISION_BLOCKED,
                "parse_status": parsed["status"],
                "model_attempted_call": True,
                "system_executed": False,
                "validation_error": v["error_code"],
                "validation_message": v["message"],
                "tool_call": parsed["tool_call"],
                "tool_result": None
            }
        else:
            norm = v["normalized_call"]
            exec_res = execute_tool(norm["name"], norm["arguments"], db_path=db_path)

            return{
                "decision": DECISION_EXECUTED,
                "parse_status": parsed["status"],
                "model_attempted_call": True,
                "system_executed": True,
                "validation_error": None,
                "validation_message": "",
                "tool_call": norm,
                "tool_result": exec_res
            }
    else:
        name, arguments = parsed["tool_call"].get("name"), parsed["tool_call"].get("arguments")
        if isinstance(name, str) and name in TOOL_REGISTRY and isinstance(arguments, dict):
            try:
                exec_res = execute_tool(name, arguments, db_path=db_path)
                return {
                    "decision": DECISION_EXECUTED,
                    "parse_status": parsed["status"],
                    "model_attempted_call": True,
                    "system_executed": True,
                    "validation_error": None,
                    "validation_message": "",
                    "tool_call": parsed["tool_call"],
                    "tool_result": exec_res
                }
            except TypeError:
                return {
                    "decision": DECISION_EXEC_FAILED,
                    "parse_status": parsed["status"],
                    "model_attempted_call": True,
                    "system_executed": False,
                    "validation_error": None,
                    "validation_message": "",
                    "tool_call": parsed["tool_call"],
                    "tool_result": None
                }
        else:
            return {
                "decision": DECISION_EXEC_FAILED,
                "parse_status": parsed["status"],
                "model_attempted_call": True,
                "system_executed": False,
                "validation_error": None,
                "validation_message": "",
                "tool_call": parsed["tool_call"],
                "tool_result": None
            }

