"""Core Schema and Parameter Provenance Validator for TOOL-01.

本人核心实现文件：实现参数结构校验 + 单号来源拦截规则。
"""

from __future__ import annotations

import re
from typing import Any

# 固定错误码常量（校验按以下优先级顺序返回第一个命中的错误）
ERR_INVALID_CALL_STRUCT = "ERR_INVALID_CALL_STRUCT"  # tool_call 非 dict，或 name 非非空 str，或 arguments 非 dict
ERR_UNKNOWN_TOOL = "ERR_UNKNOWN_TOOL"                # name 不在 tool_schemas 中
ERR_MISSING_REQUIRED = "ERR_MISSING_REQUIRED"        # 缺少必填参数，或必填参数值为 None / 空白字符串
ERR_UNKNOWN_PARAM = "ERR_UNKNOWN_PARAM"              # 出现 Schema 未定义的多余参数（当 additionalProperties 为 False）
ERR_TYPE_OR_FORMAT = "ERR_TYPE_OR_FORMAT"            # 参数类型不对（如 int/bool 而非 str）或正则 pattern 不匹配
ERR_UNGROUNDED_PARAM = "ERR_UNGROUNDED_PARAM"        # 标记 require_in_user_query=True 的参数未在用户原文中独立出现


def _fail(error_code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "error_code": error_code,
        "message": message,
        "normalized_call": None,
    }


def _ok(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "ok": True,
        "error_code": None,
        "message": "",
        "normalized_call": {"name": name, "arguments": arguments},
    }


def is_value_grounded_in_query(value: str, user_query: str) -> bool:
    """判断参数值 value 是否作为独立标识符真实出现在 user_query 中。

    要求：
    - 忽略 user_query 缺失/非字符串时返回 False。
    - 避免子串误命中：例如 value='OD-1001' 在 '查一下 OD-10012' 中应返回 False，
      而在 '帮我查一下OD-1001的物流' 或 '订单号: OD-1001' 中应返回 True。
    - 提示：使用 re.escape(value) 配合前后边界断言 (?<![A-Za-z0-9-]) 和 (?![A-Za-z0-9-])。
    """
    # TODO(本人实现): 实现来源归因边界匹配
    if not isinstance(user_query, str) or not isinstance(value, str) or not value or not user_query:
        return False
    pattern = rf"(?<![A-Za-z0-9-]){re.escape(value)}(?![A-Za-z0-9-])"
    return re.search(pattern, user_query) is not None


def validate_tool_call(
    tool_call: Any,
    user_query: str,
    tool_schemas: dict[str, dict[str, Any]],
    enable_provenance_check: bool = True,
) -> dict[str, Any]:
    """按固定顺序校验一次工具调用，返回统一结构化结果。

    检查顺序与约定：
    1. ERR_INVALID_CALL_STRUCT:
       - tool_call 必须是 dict
       - tool_call.get("name") 必须是 strip 后非空的 str
       - tool_call.get("arguments") 必须是 dict
    2. ERR_UNKNOWN_TOOL:
       - name（strip 后）必须在 tool_schemas 中
    3. ERR_MISSING_REQUIRED:
       - 读取 schema["parameters"].get("required", [])
       - 若必填键不在 arguments 中，或其值为 None，或（若为 str）strip 后为空字符串，则拦截
    4. ERR_UNKNOWN_PARAM:
       - 读取 properties = schema["parameters"].get("properties", {})
       - 若 schema["parameters"].get("additionalProperties") is False，且 arguments 中存在不在 properties 里的键，则拦截
    5. ERR_TYPE_OR_FORMAT:
       - 遍历 arguments 中的每个 (param_name, raw_val)：
         - 取字段定义 prop_spec = properties[param_name]
         - 若 prop_spec.get("type") == "string":
           - raw_val 必须是 str（注意不要把 int/bool 强转成 str）
           - 规范化 val = raw_val.strip()
           - 若 prop_spec 含 "pattern"，必须满足 re.fullmatch(pattern, val)
         - 将规范化后的值存入 normalized_args[param_name]
    6. ERR_UNGROUNDED_PARAM（仅当 enable_provenance_check 为 True 时执行）:
       - 遍历 normalized_args 中的每个 (param_name, val)：
         - 若 properties[param_name].get("require_in_user_query") 为 True，
           且 not is_value_grounded_in_query(val, user_query)，则拦截。

    全部通过时返回 _ok(name, normalized_args)。
    """
    # TODO(本人实现): 按上方 1~6 顺序完成校验逻辑
    if not isinstance(tool_call, dict):
        return _fail(ERR_INVALID_CALL_STRUCT, "tool_call 必须是 dict")
    if not isinstance(tool_call.get("name"), str) or not tool_call.get("name").strip():
        return _fail(ERR_INVALID_CALL_STRUCT, "tool_call.name 必须是非空字符串")
    if not isinstance(tool_call.get("arguments"), dict):
        return _fail(ERR_INVALID_CALL_STRUCT, "tool_call.arguments 必须是 dict")
    name = tool_call.get("name").strip()
    if name not in tool_schemas:
        return _fail(ERR_UNKNOWN_TOOL, f"未知工具: {name}")
    schema = tool_schemas[name]
    required = schema["parameters"].get("required", [])
    for param in required:
        val = tool_call["arguments"].get(param)
        if param not in tool_call["arguments"].keys() or val is None or (isinstance(val, str) and not val.strip()):
            return _fail(ERR_MISSING_REQUIRED, f"缺少必填参数: {param}")

    properties = schema["parameters"].get("properties", {})
    if schema["parameters"].get("additionalProperties") is False:
        for arg in tool_call["arguments"].keys():
            if arg not in properties:
                return _fail(ERR_UNKNOWN_PARAM, f"未定义的多余参数: {arg}")

    normalized_args = {}
    for param_name, raw_val in tool_call["arguments"].items():
        prop_spec = properties[param_name]
        if prop_spec.get("type") == "string":
            if not isinstance(raw_val, str):
                return _fail(ERR_TYPE_OR_FORMAT, f"参数 {param_name} 必须是字符串，实际为 {type(raw_val).__name__}")
            val = raw_val.strip()
            if "pattern" in prop_spec:
                if not re.fullmatch(prop_spec["pattern"], val):
                    return _fail(ERR_TYPE_OR_FORMAT, f"参数 {param_name}={val!r} 不符合格式要求 {prop_spec['pattern']}")
            normalized_args[param_name] = val
        else:
            normalized_args[param_name] = raw_val

    if enable_provenance_check:
        for param_name, val in normalized_args.items():
            if properties[param_name].get("require_in_user_query") and not is_value_grounded_in_query(val, user_query):
                return _fail(ERR_UNGROUNDED_PARAM, f"参数 {param_name}={val!r} 未独立出现在用户原文中")

    return _ok(name, normalized_args)
