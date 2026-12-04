"""Core Matched-Budget Arm Builder & Dirty-Label Guard for TOOL-01 Block 6b.

本人核心实现文件（约 2 个核心函数，对应块 6a 审计规则与同预算双臂对照）：
1. has_gold_missing_required: 检测单条 tool_call 样本的 gold_call 是否漏填了工具 schema 中
   声明的 required 必填参数（用于在随机臂与筛选臂之间执行同一套全池去脏规则，保证公平）。
2. build_matched_budget_arms: 从同一干净训练池与干净错题池中，按固定三类配比（默认 40/40/40 = 120）
   构造 Random SFT 与 Error-Filtered SFT 两臂训练样本，并输出两臂总 token、有效监督 token
   及工具覆盖对照统计，防止「类别比例漂移」混杂筛选效果。
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

LABELS = ("tool_call", "request_for_info", "cannot_answer")


def summarize_arm_budget(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """已提供的统计小工具：汇总单个训练臂的类别数、token 分布、有效监督 token 与唯一工具数。"""
    by_class = Counter(s["label"] for s in samples)
    tot_lens = sorted(int(s["total_tokens"]) for s in samples)
    sup_lens = sorted(int(s["supervised_tokens"]) for s in samples)
    unique_tools = sorted({t for s in samples for t in s.get("tool_names", [])})
    n = len(samples)

    def _quantiles(arr: list[int]) -> dict[str, Any]:
        if not arr:
            return {"sum": 0, "mean": 0.0, "min": 0, "p50": 0, "p95": 0, "max": 0}
        return {
            "sum": sum(arr),
            "mean": round(sum(arr) / len(arr), 2),
            "min": arr[0],
            "p50": arr[len(arr) // 2],
            "p95": arr[int((len(arr) - 1) * 0.95)],
            "max": arr[-1],
        }

    return {
        "total_samples": n,
        "per_class_counts": {lbl: by_class.get(lbl, 0) for lbl in LABELS},
        "total_tokens": _quantiles(tot_lens),
        "supervised_tokens": _quantiles(sup_lens),
        "unique_tool_count": len(unique_tools),
    }


def has_gold_missing_required(sample: dict[str, Any]) -> bool:
    """判断单条样本是否属于「tool_call 金标自身漏填 required 参数」的脏标签。

    输入：
        sample: 来自 train_pool.jsonl 的单条样本字典，含：
                - sample["label"]: "tool_call" | "request_for_info" | "cannot_answer"
                - sample["gold_call"]: 当 label == "tool_call" 时为 {"name": str, "arguments": dict}
                - sample["tools"]: 工具定义列表，每个工具含 "name" 与 "parameters": {"required": [...]}

    规则（按顺序）：
    1. 若 sample.get("label") != "tool_call"：直接返回 False（非调用类不适用此检查）。
    2. 取出 gold_call = sample.get("gold_call")；若不是 dict，返回 True（视为脏例）。
    3. 取出 tool_name = gold_call.get("name") 与 gold_args = gold_call.get("arguments")；
       若 gold_args 不是 dict，返回 True。
    4. 在 sample.get("tools", []) 中查找名称等于 tool_name 的工具；若找不到，返回 True。
    5. 取出该工具的 required = matched_tool.get("parameters", {}).get("required", [])。
    6. 遍历 required 中的每个必填参数名 req_key：
       - 若 req_key 不在 gold_args 中，返回 True；
       - 若 gold_args[req_key] is None，返回 True；
       - 若 gold_args[req_key] 是 str 且 gold_args[req_key].strip() == ""，返回 True。
       （注意：数字 0、布尔 False、非空列表均属合法值，不能用 `not val` 误杀！）
    7. 全部必填参数都存在且非空，返回 False（表示非脏例）。
    """
    # TODO(本人实现): 实现全池 tool_call 金标缺必填参数检测
    if sample.get("label") != "tool_call":
        return False
    gold_call = sample.get("gold_call")
    if not isinstance(gold_call, dict):
        return True
    tool_name = gold_call.get("name")
    gold_args = gold_call.get("arguments")
    if not isinstance(gold_args, dict):
        return True
    tools = sample.get("tools", [])
    matched_tool = None
    for tool in tools:
        if isinstance(tool, dict) and tool.get("name") == tool_name:
            matched_tool = tool
            break
    if matched_tool is None:
        return True
    required = matched_tool.get("parameters", {}).get("required", [])
    for req_key in required:
        if req_key not in gold_args:
            return True
        elif gold_args[req_key] is None:
            return True
        elif isinstance(gold_args[req_key], str) and gold_args[req_key].strip() == "":
            return True
    return False



def build_matched_budget_arms(
    clean_pool_samples: list[dict[str, Any]],
    clean_error_samples: list[dict[str, Any]],
    per_class: int = 40,
    seed: int = 42,
    class_budgets: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """按严格同类别配比构造 Random SFT 与 Error-Filtered SFT 两臂训练集。

    输入：
        clean_pool_samples:  已完成 <=1024 token 过滤的 train_pool 样本列表
                             （每条均含 sample_id, label, tools, gold_call, tool_names,
                             total_tokens, supervised_tokens 等字段）。
        clean_error_samples: 经过块 6a/6b 审计清洗后的真实错题样本列表（与 clean_pool 同结构）。
        per_class:           每类固定采样数（默认 40 -> 每臂共 120 条）。
        seed:                固定随机种子（默认 42，保证可复现）。

    构造与核验规则（按顺序）：
    1. 全池公平去脏：分别用 `has_gold_missing_required(s)` 过滤 clean_pool_samples 和
       clean_error_samples，得到 `safe_pool` 和 `safe_errors`；
       再把 `safe_errors` 限制在 `sample_id` 属于 `safe_pool` 的集合内（保证筛选臂严格是干净池的子集），
       并按 `sample_id` 去重（保持首次出现）。
    2. 按 LABELS = ("tool_call", "request_for_info", "cannot_answer") 分别分组：
       - 对每个类别 lbl：
         * 先按 `sample_id` 排序，再用局部 `rng = random.Random(seed)` 打乱（避免外部状态影响）；
         * 若该类在 `safe_pool` 或 `safe_errors` 中的数量 < per_class，直接 `raise ValueError(...)`
           明确报错指出缺哪类、当前有几条、需要几条；
         * 分别取前 `per_class` 条加入 `random_arm` 与 `error_arm`。
    3. 分别用 `random.Random(seed + 1)` 和 `random.Random(seed + 2)` 打乱 `random_arm` 和 `error_arm`
       （避免训练时按类别整段聚集导致梯度剧烈震荡）。
    4. 调用 `summarize_arm_budget` 计算两臂预算统计，并额外计算两臂重合 ID 数
       `overlap_ids = sorted({s["sample_id"] for s in random_arm} & {s["sample_id"] for s in error_arm})`。
    5. 返回 `(random_arm, error_arm, report)`，其中 `report` 至少包含：
       - `"per_class"`: per_class
       - `"seed"`: seed
       - `"dropped_dirty_from_pool"`: len(clean_pool_samples) - len(safe_pool)
       - `"dropped_dirty_or_dup_from_errors"`: len(clean_error_samples) - len(safe_errors)
       - `"overlap_count"`: len(overlap_ids)
       - `"random_arm"`: summarize_arm_budget(random_arm)
       - `"error_filtered_arm"`: summarize_arm_budget(error_arm)
    """
    safe_pool = []
    safe_errors = []
    for s in clean_pool_samples:
        if has_gold_missing_required(s) is False:
            safe_pool.append(s)
    for s in clean_error_samples:
        if has_gold_missing_required(s) is False:
            safe_errors.append(s)
    allowed_ids = {item["sample_id"] for item in safe_pool}
    seen = set()
    spec_errors = []
    for e in safe_errors:
        if e["sample_id"] in seen or e["sample_id"] not in allowed_ids:
            continue
        seen.add(e["sample_id"])
        spec_errors.append(e)
    random_arm: list[dict[str, Any]] = []
    error_arm: list[dict[str, Any]] = []
    budgets = {lbl: int(class_budgets[lbl]) for lbl in LABELS} if class_budgets is not None else {lbl: per_class for lbl in LABELS}

    for lbl in LABELS:
        need = budgets[lbl]
        pool_cls = sorted(
            [s for s in safe_pool if s["label"] == lbl],
            key=lambda s: s["sample_id"],
        )
        err_cls = sorted(
            [s for s in spec_errors if s["label"] == lbl],
            key=lambda s: s["sample_id"],
        )
        if len(pool_cls) < need:
            raise ValueError(f"safe_pool 中类别 {lbl} 仅 {len(pool_cls)} 条，不足所需 {need} 条")
        if len(err_cls) < need:
            raise ValueError(f"safe_errors 中类别 {lbl} 仅 {len(err_cls)} 条，不足所需 {need} 条")

        random.Random(seed).shuffle(pool_cls)
        random.Random(seed).shuffle(err_cls)
        random_arm.extend(pool_cls[:need])
        error_arm.extend(err_cls[:need])

    random.Random(seed + 1).shuffle(random_arm)
    random.Random(seed + 2).shuffle(error_arm)

    overlap_ids = sorted({s["sample_id"] for s in random_arm} & {s["sample_id"] for s in error_arm})
    report = {
        "per_class": per_class,
        "class_budgets": budgets,
        "seed": seed,
        "dropped_dirty_from_pool": len(clean_pool_samples) - len(safe_pool),
        "dropped_dirty_or_dup_from_errors": len(clean_error_samples) - len(spec_errors),
        "overlap_count": len(overlap_ids),
        "random_arm": summarize_arm_budget(random_arm),
        "error_filtered_arm": summarize_arm_budget(error_arm),
    }
    return random_arm, error_arm, report


