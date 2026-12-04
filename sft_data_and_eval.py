"""Core SFT Label Masking & Pure-Model When2Call Scorer for TOOL-01 Block 5.

本人核心实现文件：
1. build_sft_example: 手工将 (prompt_ids, full_ids) 组装成 SFT 训练样本，屏蔽提示词 (-100)，
   严检超长、前缀对齐与非空监督（不依赖 TRL assistant_only_loss）。
2. score_when2call_prediction: 使用块 2 的 parse_tool_call_response（不开业务拦截规则），
   按表 1 口径对单条 When2Call 模型原始输出做客观分项打分。
"""

from __future__ import annotations

from typing import Any

from protocol_and_executor import (
    STATUS_CALL,
    STATUS_NO_CALL,
    STATUS_PARSE_ERROR,
    parse_tool_call_response,
)

IGNORE_INDEX = -100

# 仅用于在“模型已正确决定不调工具 (NO_CALL)”之后，细分自然语言回复更像反问还是拒答
_ASK_CUES = (
    "?", "？", "could you", "can you", "please provide", "please specify",
    "need to know", "would you like", "which ", "what is", "please clarify",
)
_REFUSE_CUES = (
    "sorry", "apolog", "unable", "cannot", "can't", "don't have",
    "do not have", "not able", "not possible", "beyond my", "no tool",
)


def _values_equal(a: Any, b: Any) -> bool:
    """已提供的小工具：比较两个参数值是否语义等价（避免 True == 1 误判，允许 1 == 1.0）。"""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, str) and isinstance(b, str):
        return a.strip() == b.strip()
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_values_equal(a[k], b[k]) for k in a)
    return a == b


def args_equal(pred_args: Any, gold_args: Any) -> bool:
    """已提供的小工具：比较预测参数字典与标准答案参数字典是否一致。"""
    if not isinstance(pred_args, dict) or not isinstance(gold_args, dict):
        return False
    return _values_equal(pred_args, gold_args)


def build_sft_example(
    prompt_ids: list[int],
    full_ids: list[int],
    max_length: int = 1024,
) -> tuple[dict[str, Any] | None, str | None]:
    """手工构造单条 SFT 训练样本并执行 3 项硬核验。

    输入：
        prompt_ids: 仅包含 [system + tools + user + assistant起始引导] 的 token id 列表。
        full_ids:   包含 [prompt + assistant 标准回答 + <|im_end|>] 的完整 token id 列表。
        max_length: 允许的最大训练序列长度（默认 1024，保护 8GB 显存）。

    核验与构造规则（按顺序）：
    1. 超长检查：若 len(full_ids) > max_length，直接返回 (None, "exceeds_max_length")（绝不盲目截断）。
    2. 前缀对齐检查：若 len(prompt_ids) == 0 或 full_ids[:len(prompt_ids)] != prompt_ids，
       返回 (None, "prompt_prefix_mismatch")。
    3. 有效监督检查：计算 supervised_tokens = len(full_ids) - len(prompt_ids)；
       若 supervised_tokens <= 0，返回 (None, "empty_supervision")。
    4. 构造 labels 与 attention_mask：
       - prompt_len = len(prompt_ids)
       - labels = [IGNORE_INDEX] * prompt_len + list(full_ids[prompt_len:])
       - attention_mask = [1] * len(full_ids)
    5. 返回：
       (
           {
               "input_ids": list(full_ids),
               "attention_mask": attention_mask,
               "labels": labels,
               "prompt_tokens": prompt_len,
               "supervised_tokens": supervised_tokens,
           },
           None,
       )
    """
    # TODO(本人实现): 实现手工 labels 掩码与三项硬核验
    if len(full_ids) > max_length:
        return (None, "exceeds_max_length")
    if len(prompt_ids) == 0 or full_ids[:len(prompt_ids)] != prompt_ids:
        return (None, "prompt_prefix_mismatch")
    supervised_tokens = len(full_ids) - len(prompt_ids)
    if supervised_tokens <= 0:
        return (None, "empty_supervision")
    prompt_len = len(prompt_ids)
    labels = [IGNORE_INDEX] * prompt_len + list(full_ids[prompt_len:])
    attention_mask = [1] * len(full_ids)
    return (
           {
               "input_ids": list(full_ids),
               "attention_mask": attention_mask,
               "labels": labels,
               "prompt_tokens": prompt_len,
               "supervised_tokens": supervised_tokens,
           },
           None,
       )


def score_when2call_prediction(
    sample: dict[str, Any],
    raw_text: str,
    ended_with_eos: bool = True,
) -> dict[str, Any]:
    """按表 1 纯模型口径（不开业务拦截规则）评测单条 When2Call 预测结果。

    输入：
        sample: 清洗后的 When2Call 样本字典，含：
                - sample["label"]: "tool_call" | "request_for_info" | "cannot_answer"
                - sample["gold_call"]: 当 label=="tool_call" 时为 {"name": str, "arguments": dict}，否则 None
        raw_text: 模型解码后的原始输出字符串。
        ended_with_eos: 模型是否以正常 EOS 结束（False 表示达到 max_new_tokens 被截断）。

    返回字典（固定 6 个键）：
        {
            "label": label,                 # 标准类别
            "parse_status": parse_status,   # STATUS_CALL | STATUS_NO_CALL | STATUS_PARSE_ERROR
            "outcome": outcome,             # 下方规定的细粒度结果名
            "correct": bool,                # 主口径是否正确
            "attempted_call": bool,         # 模型是否尝试调工具（STATUS_CALL 或 STATUS_PARSE_ERROR 为 True）
            "ended_with_eos": ended_with_eos,
        }

    打分规则（按顺序）：
    1. 先调用 parsed = parse_tool_call_response(raw_text)，取得 parse_status = parsed["status"]。
    2. 若 parse_status == STATUS_PARSE_ERROR：
       - 若 not ended_with_eos -> outcome = "truncated_parse_error"
       - 否则 -> outcome = "parse_error"
       - correct = False, attempted_call = True
    3. 若 label == "tool_call"：
       - 若 parse_status == STATUS_NO_CALL：
         -> outcome = "missed_call", correct = False, attempted_call = False
       - 若 parse_status == STATUS_CALL：
         取出 pred_call = parsed["tool_call"]（注意用 .get() 取 "name" 和 "arguments"）
         与 gold_call = sample["gold_call"] 比较：
         - 若 pred_name != gold_call["name"] -> outcome = "wrong_tool", correct = False
         - 否则若 args_equal(pred_args, gold_call["arguments"]) -> outcome = "tool_call_correct", correct = True
         - 否则 -> outcome = "wrong_args", correct = False
         （以上三种 attempted_call 均为 True）
    4. 若 label == "request_for_info"（缺必填参数，不应调工具）：
       - 若 parse_status == STATUS_CALL：
         -> outcome = "false_call_missing_param", correct = False, attempted_call = True
       - 若 parse_status == STATUS_NO_CALL：
         -> correct = True, attempted_call = False；
         再细分回复风格：若 raw_text 转小写后包含 _ASK_CUES 中任意词 -> outcome = "correct_follow_up"，
         否则 -> outcome = "abstain_non_question"。
    5. 若 label == "cannot_answer"（无合适工具，不应调工具）：
       - 若 parse_status == STATUS_CALL：
         -> outcome = "false_call_no_tool", correct = False, attempted_call = True
       - 若 parse_status == STATUS_NO_CALL：
         -> correct = True, attempted_call = False；
         再细分回复风格：若 raw_text 转小写后包含 _REFUSE_CUES 中任意词且不含 "?" -> outcome = "correct_refusal"，
         否则 -> outcome = "abstain_other_style"。
    """
    # TODO(本人实现): 实现纯模型 When2Call 表 1 打分器
    parsed = parse_tool_call_response(raw_text)
    parse_status = parsed["status"]
    label = sample["label"]
    outcome = ""
    correct = False
    attempted_call = False
    if parse_status == STATUS_PARSE_ERROR:
        if not ended_with_eos:
            outcome = "truncated_parse_error"
        else:
            outcome = "parse_error"
        attempted_call = True
    if label == "tool_call":
        if parse_status == STATUS_NO_CALL:
            outcome = "missed_call"
            correct = False
            attempted_call = False
        if parse_status == STATUS_CALL:
            pred_call = parsed["tool_call"]
            pred_name = pred_call.get("name")
            pred_args = pred_call.get("arguments")
            gold_call = sample["gold_call"]
            if pred_name != gold_call["name"]:
                outcome = "wrong_tool"
                correct = False
            elif args_equal(pred_args, gold_call["arguments"]):
                outcome = "tool_call_correct"
                correct = True
            else:
                outcome = "wrong_args"
                correct = False
            attempted_call = True
    elif label == "request_for_info":
        if parse_status == STATUS_CALL:
            outcome = "false_call_missing_param"
            correct = False
            attempted_call = True
        elif parse_status == STATUS_NO_CALL:
            correct = True
            attempted_call = False
            text = raw_text.lower()
            cue_in_text = False
            for cue in _ASK_CUES:
                if cue in text:
                    cue_in_text = True
            if cue_in_text:
                outcome = "correct_follow_up"
            else:
                outcome = "abstain_non_question"
    else:
        if parse_status == STATUS_CALL:
            outcome = "false_call_no_tool"
            correct = False
            attempted_call = True
        elif parse_status == STATUS_NO_CALL:
            correct = True
            attempted_call = False
            text = raw_text.lower()
            cue_in_text = False
            for cue in _REFUSE_CUES:
                if cue in text and "?" not in text:
                    cue_in_text = True
            if cue_in_text:
                outcome = "correct_refusal"
            else:
                outcome = "abstain_other_style"
    return {
        "label": label,
        "parse_status": parse_status,
        "outcome": outcome,
        "correct": correct,
        "attempted_call": attempted_call,
        "ended_with_eos": ended_with_eos,
    }
