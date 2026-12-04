"""Core When2Call Schema Cleaner, Format Round-Tripper, and Leakage Isolation for TOOL-01 Block 4.

本人核心实现文件：
1. normalize_tool_schema: 清洗脏 JSON Schema（修标准类型、显式剔除不安全/复杂 Python 类型）。
2. validate_and_format_gold_call: 检查金标工具调用参数是否与 Schema 矛盾，转成 Qwen2.5 原生
   <tool_call> 格式并送回块 2 的 parse_tool_call_response 回环自检。
3. normalize_question & is_isolated_from_heldout: 文本规范化查重与训练/留出跨集零泄漏隔离。
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from protocol_and_executor import STATUS_CALL, parse_tool_call_response

# 允许安全映射到标准 JSON Schema 的基础类型表
SAFE_SCALAR_TYPE_MAP: dict[str, str] = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}

# 允许安全映射的一维列表注解，如 "List[str]" / "List[int]" / "List[float]" / "List[bool]"
SIMPLE_LIST_RE = re.compile(
    r"^list\[(str|string|int|integer|float|number|bool|boolean)\]$"
)


def normalize_tool_schema(raw_tool: Any) -> tuple[dict[str, Any] | None, str | None]:
    """清洗并校验单个上游工具定义，返回 (clean_tool, None) 或 (None, drop_reason)。

    输入：
        raw_tool: 可能是 JSON 字符串（When2Call 常见格式）或 dict。
    处理规则（按顺序检查）：
    1. 若 raw_tool 是 str，用 json.loads 解析；解析失败返回 (None, "bad_tool_json")。
    2. 若解析后不是 dict，或 name 不是 strip 后非空的 str，返回 (None, "missing_tool_name")。
    3. 深拷贝一份工具字典（避免改坏原数据），取出 parameters：
       - 若 parameters 不是 dict，返回 (None, "bad_params")。
       - 取出 parameters.get("type") 并转小写去空格：
         - 仅允许 "dict" 或 "object"，并统一规范为 "object"；否则返回 (None, "bad_root_type")。
       - 取出 properties = parameters.get("properties", {})，若不是 dict 返回 (None, "bad_props")。
    4. 遍历 properties 中的每个 (prop_name, prop_spec)：
       - 若 prop_spec 不是 dict，返回 (None, "bad_prop_spec")。
       - 取出 raw_type = prop_spec.get("type")，若不是 str，返回 (None, "unsupported_prop_type")。
       - 将 t = raw_type.strip().lower()；如果以 ", optional" 结尾，去掉该后缀并 strip()。
       - 分支 A：若 t 在 SAFE_SCALAR_TYPE_MAP 中 -> 将 prop_spec["type"] 改为 SAFE_SCALAR_TYPE_MAP[t]。
       - 分支 B：否则用 SIMPLE_LIST_RE.fullmatch(t) 匹配：
         - 命中 -> 将 prop_spec["type"] 改为 "array"，并设置 prop_spec["items"] = {"type": SAFE_SCALAR_TYPE_MAP[m.group(1)]}。
       - 分支 C：都不命中（如 set、Tuple[...]、List[Union[...]]、List[List[...]]、any、Callable 等）-> 返回 (None, "unsupported_prop_type")。
    5. 整理输出标准函数字典：
       {
           "name": tool["name"].strip(),
           "description": str(tool.get("description") or "").strip(),
           "parameters": {
               "type": "object",
               "properties": clean_properties,
               "required": [r for r in parameters.get("required", []) if isinstance(r, str)]
                           if isinstance(parameters.get("required", []), list) else [],
           },
       }
       返回 (clean_tool, None)。
    """
    # TODO(本人实现): 实现单个工具的脏 Schema 规范化与剔除
    if isinstance(raw_tool, str):
        try:
            tool = json.loads(raw_tool)
        except json.JSONDecodeError:
            return (None, "bad_tool_json")
    else:
        tool = raw_tool
    if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or tool.get("name").strip() == "":
        return (None, "missing_tool_name")
    tool = copy.deepcopy(tool)
    parameters = tool.get("parameters")
    if not isinstance(parameters, dict):
        return (None, "bad_params")
    root_type = parameters.get("type")
    if not isinstance(root_type, str):
        return (None, "bad_root_type")
    root_type = root_type.lower().strip()
    if root_type not in {"dict", "object"}:
        return (None, "bad_root_type")
    parameters["type"] = "object"
    properties = parameters.get("properties", {})
    if not isinstance(properties, dict):
        return (None, "bad_props")
    for prop_name, prop_spec in properties.items():
        if not isinstance(prop_spec, dict):
            return (None, "bad_prop_spec")
        raw_type = prop_spec.get("type")
        if not isinstance(raw_type, str):
            return (None, "unsupported_prop_type")
        t = raw_type.strip().lower()
        if t.endswith(", optional"):
            t = t[: -len(", optional")].strip()
        if t in SAFE_SCALAR_TYPE_MAP:
            prop_spec["type"] = SAFE_SCALAR_TYPE_MAP[t]
        else:
            m = SIMPLE_LIST_RE.fullmatch(t)
            if m is not None:
                prop_spec["type"] = "array"
                prop_spec["items"] = {"type" : SAFE_SCALAR_TYPE_MAP[m.group(1)]}
            else:
                return (None, "unsupported_prop_type")
    raw_required = parameters.get("required") or tool.get("required") or []
    clean_required = (
        [r for r in raw_required if isinstance(r, str)]
        if isinstance(raw_required, list)
        else []
    )
    clean_tool = {
       "name": tool["name"].strip(),
       "description": str(tool.get("description") or "").strip(),
       "parameters": {
           "type": "object",
           "properties": properties,
           "required": clean_required
       },
    }
    return (clean_tool, None)


def validate_and_format_gold_call(
    raw_call: Any,
    clean_tools: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """核验单条金标工具调用是否与已清洗 Schema 矛盾，并转成 Qwen2.5 原生 <tool_call> 文本。

    输入：
        raw_call: 解析后的单工具调用字典，形如 {"name": "...", "arguments": {...}}。
        clean_tools: 已经过 normalize_tool_schema 清洗的工具定义列表。
    处理规则（按顺序检查）：
    1. 结构检查：raw_call 必须是 dict，name 必须是非空 str，arguments 必须是 dict；
       否则返回 (None, "gold_call_bad_struct")。
    2. 工具名检查：在 clean_tools 中查找同名工具；若找不到，返回 (None, "gold_call_unknown_tool")。
    3. 参数名与类型一致性检查（抓出 When2Call 里“整型字段配小数/字符串”等脏标签）：
       遍历 arguments 中的每个 (arg_name, arg_val)：
       - 若 arg_name 不在该工具的 properties 中，返回 (None, "gold_arg_not_in_schema")。
       - 取出期望类型 expected_type = properties[arg_name]["type"]，按如下规则检查：
         - "integer": 必须是 int 且不能是 bool（注意 Python 中 isinstance(True, int) 为 True！）-> 否则返回 (None, "gold_arg_type_mismatch_integer")
         - "number" : 必须是 (int, float) 且不能是 bool -> 否则返回 (None, "gold_arg_type_mismatch_number")
         - "boolean": 必须是 bool -> 否则返回 (None, "gold_arg_type_mismatch_boolean")
         - "string" : 必须是 str -> 否则返回 (None, "gold_arg_type_mismatch_string")
         - "array"  : 必须是 list -> 否则返回 (None, "gold_arg_type_mismatch_array")
         - "object" : 必须是 dict -> 否则返回 (None, "gold_arg_type_mismatch_object")
    4. 渲染成 Qwen2.5 原生生产格式：
       payload = {"name": name, "arguments": arguments}
       rendered = f"<tool_call>\\n{json.dumps(payload, ensure_ascii=False)}\\n</tool_call>"
    5. 回环自检（关键！）：
       调用你块 2 实现的 parse_tool_call_response(rendered)：
       - 必须满足 parsed["status"] == STATUS_CALL 且 parsed["tool_call"] == payload；
       - 否则返回 (None, "roundtrip_parse_failed")。
    6. 全部通过，返回 (rendered, None)。
    """
    # TODO(本人实现): 实现金标调用一致性核验、格式转换与解析器回环校验
    if not isinstance(raw_call, dict) or not isinstance(raw_call.get("name"), str) or raw_call.get("name").strip() == "" or not isinstance(raw_call.get("arguments"), dict):
        return (None, "gold_call_bad_struct")
    name = raw_call["name"].strip()
    tool_map = {t["name"]: t for t in clean_tools}
    if name not in tool_map:
        return None, "gold_call_unknown_tool"
    tool = tool_map[name]
    properties = tool["parameters"]["properties"]
    arguments = raw_call.get("arguments")
    for arg_name, arg_val in arguments.items():
        if arg_name not in properties:
            return None, "gold_arg_not_in_schema"
        expected_type = properties[arg_name]["type"]
        if expected_type == "integer":
            if isinstance(arg_val, bool) or not isinstance(arg_val, int):
                return None, "gold_arg_type_mismatch_integer"
        elif expected_type == "number":
            if isinstance(arg_val, bool) or not isinstance(arg_val, (int, float)):
                return None, "gold_arg_type_mismatch_number"
        elif expected_type == "boolean":
            if not isinstance(arg_val, bool):
                return None, "gold_arg_type_mismatch_boolean"
        elif expected_type == "string":
            if not isinstance(arg_val, str):
                return None, "gold_arg_type_mismatch_string"
        elif expected_type == "array":
            if not isinstance(arg_val, list):
                return None, "gold_arg_type_mismatch_array"
        elif expected_type == "object":
            if not isinstance(arg_val, dict):
                return None, "gold_arg_type_mismatch_object"

    payload = {"name": name, "arguments": arguments}
    rendered = f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"
    parsed = parse_tool_call_response(rendered)
    if not (parsed["status"] == STATUS_CALL and parsed["tool_call"] == payload):
        return (None, "roundtrip_parse_failed")
    return (rendered, None)


def normalize_question(text: str) -> str:
    """将用户问题规范化用于精确查重：去首尾空白、转小写、合并连续空白字符为单个空格。"""
    # TODO(本人实现): 实现问题文本规范化
    normalized_question = re.sub(r"\s+", " ", text.lower().strip())
    return normalized_question


def is_isolated_from_heldout(
    sample_question: str,
    sample_tool_names: set[str],
    heldout_questions: set[str],
    heldout_tools: set[str],
) -> tuple[bool, str | None]:
    """检查一条训练池候选样本是否与留出考卷严格零泄漏隔离。

    规则约定：
    1. 先用 normalize_question(sample_question) 计算规范化问题；
       若它出现在 heldout_questions 中，返回 (False, "overlap_heldout_question")。
    2. 若 sample_tool_names 与 heldout_tools 存在任意交集（sample_tool_names & heldout_tools 非空），
       返回 (False, "overlap_heldout_tool")。
    3. 均无重叠，返回 (True, None)。
    """
    # TODO(本人实现): 实现训练池与留出集的跨集零泄漏判断
    question = normalize_question(sample_question)
    if question in heldout_questions:
        return (False, "overlap_heldout_question")
    if sample_tool_names & heldout_tools:
        return (False, "overlap_heldout_tool")
    return (True, None)
