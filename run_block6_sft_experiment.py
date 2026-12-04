"""Block 6b runner (AI scaffolding): extra tool_call probe, matched-budget arm build,
VRAM precheck, controlled LoRA SFT training, clean-process reload eval, and Table 1 comparison.

执行顺序（明天在 PyCharm / .venv 下由本人依次运行）：
  1. 先完成 `block6_arm_builder.py` 的 2 个核心函数，再跑离线单测：
       python run_block6_sft_experiment.py --unit-only
  2. 按选 A 补摸底 150 条未探过的干净 tool_call（3070 约 2.5–3 分钟）：
       python run_block6_sft_experiment.py --mine-extra-tc
  3. 合并块 6a + 补摸底干净错题，生成严格同预算 40/40/40=120 两臂训练集并验 0 泄漏：
       python run_block6_sft_experiment.py --build-arms
  4. 开训前实测短 / P95 / 最长保留样本显存峰值：
       python run_block6_sft_experiment.py --vram-check
  5. 同超参分别训练两臂 LoRA adapter（每臂在 3070 上约 2–3 分钟）：
       python run_block6_sft_experiment.py --train-arm random
       python run_block6_sft_experiment.py --train-arm error_filtered
  6. 各自从干净进程重载并在冻结 heldout_180（无业务护栏）上跑表 1：
       python run_block6_sft_experiment.py --eval-arm random
       python run_block6_sft_experiment.py --eval-arm error_filtered
  7. 汇总三行完整表 1（Base vs Random SFT vs Error-Filtered SFT）及逐题改退：
       python run_block6_sft_experiment.py --compare-table1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from block6_arm_builder import (
    LABELS,
    build_matched_budget_arms,
    has_gold_missing_required,
    summarize_arm_budget,
)
from run_block5_baseline_and_mine import (
    CLEAN_DIR,
    HELDOUT_PATH,
    MAX_TRAIN_TOKENS,
    OUT_DIR,
    TRAIN_POOL_PATH,
    WHEN2CALL_SYSTEM_PROMPT,
    print_table1_summary,
    summarize_when2call_eval,
    to_openai_tools_list,
    tokenize_pair,
)
from sft_data_and_eval import IGNORE_INDEX, build_sft_example, score_when2call_prediction

# === 冻结的两臂共享超参（严禁只调一臂） ===
PER_CLASS_BUDGET = 40          # 40 * 3 = 120 samples per arm
ARM_SEED = 42
EXTRA_TC_PROBE_COUNT = 150
EXTRA_TC_PROBE_SEED = 106

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

TRAIN_EPOCHS = 3
TRAIN_LR = 1e-4
TRAIN_WEIGHT_DECAY = 0.01
GRAD_ACCUM_STEPS = 8           # effective batch size = 8 -> 15 steps/epoch * 3 = 45 steps
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
TRAIN_SEED = 42

BLOCK6A_AUDIT_PATH = OUT_DIR / "block6a_error_audit.json"
PROBED_450_PATH = OUT_DIR / "train_mine_450_predictions.jsonl"
EXTRA_TC_PROBE_PATH = OUT_DIR / "extra_tc_probe_150.jsonl"
RANDOM_ARM_PATH = CLEAN_DIR / "block6_random_120.jsonl"
ERROR_ARM_PATH = CLEAN_DIR / "block6_error_filtered_120.jsonl"
ARM_REPORT_PATH = OUT_DIR / "block6_arm_budget_report.json"
ADAPTERS_DIR = OUT_DIR / "adapters"

# === v2（50:25:25 = 100 题，1:1 CALL/NO-CALL + 温和 lr/epochs）不覆盖 v1 ===
EXTRA_TC_AUDITED_DIRTY_IDS = {
    "TP02491",  # ungrounded Spotify artist ID not in query
    "TP03055",  # ungrounded Rakuten securities_code not in query
    "TP03911",  # no input word list given in query
    "TP03226",  # ungrounded Watchmode ID tv-1399 not in query
    "TP02166",  # ungrounded Wimbledon tournament_id=123 not in query
    "TP06362",  # memorized Quran chapter number not in query
}

V2_CLASS_BUDGETS = {"tool_call": 50, "request_for_info": 25, "cannot_answer": 25}
V2_TRAIN_EPOCHS = 2
V2_TRAIN_LR = 5e-5
V2_GRAD_ACCUM_STEPS = 4

# === v3（500:250:250 = 1,000 题放量，1:1 CALL/NO-CALL + 全池去脏）不覆盖 v1/v2 ===
V3_CLASS_BUDGETS = {"tool_call": 500, "request_for_info": 250, "cannot_answer": 250}
V3_TRAIN_EPOCHS = 2
V3_TRAIN_LR = 5e-5
V3_GRAD_ACCUM_STEPS = 8


def _exp_cfg(v2: bool, v3: bool = False) -> dict[str, Any]:
    if v3:
        return {
            "tag": "v3_500_250_250",
            "class_budgets": dict(V3_CLASS_BUDGETS),
            "random_arm_path": CLEAN_DIR / "block6_v3_clean_1000.jsonl",
            "error_arm_path": CLEAN_DIR / "block6_v3_clean_1000.jsonl",
            "arm_report_path": OUT_DIR / "block6_v3_budget_report.json",
            "adapter_suffix": "sft_v3_1000",
            "out_infix": "_v3",
            "epochs": V3_TRAIN_EPOCHS,
            "lr": V3_TRAIN_LR,
            "grad_accum": V3_GRAD_ACCUM_STEPS,
            "exclude_extra_dirty": True,
        }
    if not v2:
        return {
            "tag": "v1_40_40_40",
            "class_budgets": {"tool_call": PER_CLASS_BUDGET, "request_for_info": PER_CLASS_BUDGET, "cannot_answer": PER_CLASS_BUDGET},
            "random_arm_path": RANDOM_ARM_PATH,
            "error_arm_path": ERROR_ARM_PATH,
            "arm_report_path": ARM_REPORT_PATH,
            "adapter_suffix": "sft_120",
            "out_infix": "",
            "epochs": TRAIN_EPOCHS,
            "lr": TRAIN_LR,
            "grad_accum": GRAD_ACCUM_STEPS,
            "exclude_extra_dirty": False,
        }
    return {
        "tag": "v2_50_25_25",
        "class_budgets": dict(V2_CLASS_BUDGETS),
        "random_arm_path": CLEAN_DIR / "block6_v2_random_100.jsonl",
        "error_arm_path": CLEAN_DIR / "block6_v2_error_filtered_100.jsonl",
        "arm_report_path": OUT_DIR / "block6_v2_arm_budget_report.json",
        "adapter_suffix": "sft_v2_50_25_25",
        "out_infix": "_v2",
        "epochs": V2_TRAIN_EPOCHS,
        "lr": V2_TRAIN_LR,
        "grad_accum": V2_GRAD_ACCUM_STEPS,
        "exclude_extra_dirty": True,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# === 1. 离线单元测试（验证 block6_arm_builder.py） ===
def run_offline_unit_tests() -> None:
    """6 项离线单测：不加载模型与分词器，核验脏例检测与同预算双臂构造。"""
    tool_spec = [
        {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["city", "days"],
            },
        }
    ]

    # U1: 合法 tool_call（含 0 值）与非 tool_call 均不被误判为脏例
    s_ok = {
        "sample_id": "S1",
        "label": "tool_call",
        "tools": tool_spec,
        "gold_call": {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 0}},
    }
    assert has_gold_missing_required(s_ok) is False
    s_rfi = {"sample_id": "S2", "label": "request_for_info", "tools": tool_spec, "gold_call": None}
    assert has_gold_missing_required(s_rfi) is False

    # U2: 缺失 required、None、纯空格或未知工具名均判为脏例
    s_miss = {
        "sample_id": "S3",
        "label": "tool_call",
        "tools": tool_spec,
        "gold_call": {"name": "get_weather", "arguments": {"city": "Tokyo"}},
    }
    s_blank = {
        "sample_id": "S4",
        "label": "tool_call",
        "tools": tool_spec,
        "gold_call": {"name": "get_weather", "arguments": {"city": "   ", "days": 1}},
    }
    s_unk = {
        "sample_id": "S5",
        "label": "tool_call",
        "tools": tool_spec,
        "gold_call": {"name": "no_such_tool", "arguments": {"city": "Tokyo", "days": 1}},
    }
    assert has_gold_missing_required(s_miss) is True
    assert has_gold_missing_required(s_blank) is True
    assert has_gold_missing_required(s_unk) is True

    # 构造迷你池用于 U3-U6
    def _mk(sid: str, label: str, dirty: bool = False, tot: int = 300, sup: int = 25) -> dict[str, Any]:
        gc = None
        if label == "tool_call":
            gc = (
                {"name": "get_weather", "arguments": {"city": "Tokyo"}}
                if dirty
                else {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 2}}
            )
        return {
            "sample_id": sid,
            "label": label,
            "tools": tool_spec,
            "tool_names": ["get_weather"],
            "gold_call": gc,
            "total_tokens": tot,
            "supervised_tokens": sup,
        }

    pool = []
    errs = []
    for lbl in LABELS:
        for i in range(6):
            row = _mk(f"{lbl}_{i}", lbl, dirty=False, tot=300 + i * 10, sup=20 + i)
            pool.append(row)
            if i < 4:
                errs.append(row)
    # 混入 1 条脏 tool_call 和 1 条重复错题
    dirty_row = _mk("tool_call_dirty", "tool_call", dirty=True)
    pool.append(dirty_row)
    errs.append(dirty_row)
    errs.append(errs[0])  # 重复 ID

    # U3: 正常双臂构造，配比精确 3/3/3=9，脏例被双臂同时排除，无重复
    rand_arm, err_arm, rep = build_matched_budget_arms(pool, errs, per_class=3, seed=42)
    assert len(rand_arm) == 9 and len(err_arm) == 9
    assert rep["random_arm"]["per_class_counts"] == {"tool_call": 3, "request_for_info": 3, "cannot_answer": 3}
    assert rep["error_filtered_arm"]["per_class_counts"] == {"tool_call": 3, "request_for_info": 3, "cannot_answer": 3}
    assert all(s["sample_id"] != "tool_call_dirty" for s in rand_arm + err_arm)
    assert len({s["sample_id"] for s in err_arm}) == 9
    assert rep["dropped_dirty_from_pool"] == 1
    assert rep["dropped_dirty_or_dup_from_errors"] == 2

    # U4: 错题数不足 per_class 时显式抛 ValueError
    raised = False
    try:
        build_matched_budget_arms(pool, errs, per_class=5, seed=42)
    except ValueError:
        raised = True
    assert raised is True

    # U5: 相同 seed 两次结果完全一致
    rand_arm2, err_arm2, _ = build_matched_budget_arms(pool, errs, per_class=3, seed=42)
    assert [s["sample_id"] for s in rand_arm] == [s["sample_id"] for s in rand_arm2]
    assert [s["sample_id"] for s in err_arm] == [s["sample_id"] for s in err_arm2]

    # U6: 预算报告含监督 token 统计
    assert rep["random_arm"]["supervised_tokens"]["sum"] > 0
    assert rep["error_filtered_arm"]["supervised_tokens"]["sum"] > 0

    print("[PASS] 全部 6 项 Block 6b 脏例拦截与同预算双臂单元测试通过！")


def test_block6_unit() -> None:
    """Pytest entry point."""
    run_offline_unit_tests()


# === 2. 补摸底 150 条未探过的干净 tool_call（选 A） ===
def _looks_like_minor_strict_mismatch(sample: dict[str, Any], pred_raw: str) -> str | None:
    """轻量启发式标注疑似无唯一解/极轻微格式差异（仅供审计落盘，具体仍保留原始预测供复查）。"""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", pred_raw, re.S)
    if not m:
        return None
    try:
        pc = json.loads(m.group(1))
    except Exception:
        return None
    gc = sample.get("gold_call") or {}
    if pc.get("name") != gc.get("name"):
        return None
    gargs = gc.get("arguments") or {}
    pargs = pc.get("arguments") or {}
    if not isinstance(gargs, dict) or not isinstance(pargs, dict):
        return None
    if gargs.keys() != pargs.keys():
        return None
    # 检查是否仅差空格/下划线或单复数末尾 's'
    diffs = [k for k in gargs if gargs[k] != pargs[k]]
    if len(diffs) == 1:
        k = diffs[0]
        gv, pv = gargs[k], pargs[k]
        if isinstance(gv, str) and isinstance(pv, str):
            gn = gv.strip().lower().replace("_", " ")
            pn = pv.strip().lower().replace("_", " ")
            if gn == pn:
                return f"minor_space_underscore({k})"
            if gn.rstrip("s") == pn.rstrip("s"):
                return f"minor_plural_singular({k})"
    return None


def run_extra_tc_probe() -> None:
    from model_runner import LocalQwenRunner
    from run_block5_baseline_and_mine import generate_on_when2call_sample

    if not PROBED_450_PATH.exists():
        raise FileNotFoundError(f"未找到块 5 摸底结果：{PROBED_450_PATH}")

    probed_ids = {r["sample_id"] for r in _load_jsonl(PROBED_450_PATH)}
    pool = _load_jsonl(TRAIN_POOL_PATH)

    runner = LocalQwenRunner()
    print(f"已加载本地模型：{runner.model_dir.name} | device={runner.device} | dtype={runner.dtype}")

    eligible_tc: list[dict[str, Any]] = []
    skipped_dirty = 0
    for s in pool:
        if s["label"] != "tool_call":
            continue
        if s["sample_id"] in probed_ids:
            continue
        if has_gold_missing_required(s):
            skipped_dirty += 1
            continue
        p_ids, f_ids = tokenize_pair(runner.tokenizer, s)
        ex, err = build_sft_example(p_ids, f_ids, max_length=MAX_TRAIN_TOKENS)
        if err is None and ex is not None:
            sc = dict(s)
            sc["prompt_tokens"] = ex["prompt_tokens"]
            sc["supervised_tokens"] = ex["supervised_tokens"]
            sc["total_tokens"] = len(ex["input_ids"])
            eligible_tc.append(sc)

    eligible_tc.sort(key=lambda x: x["sample_id"])
    rng = random.Random(EXTRA_TC_PROBE_SEED)
    rng.shuffle(eligible_tc)
    probe_batch = eligible_tc[:EXTRA_TC_PROBE_COUNT]

    print(
        f"\n=== 补摸底 {len(probe_batch)} 条未探过的干净 tool_call"
        f"（已排除原 450 题与 {skipped_dirty} 条缺必填脏例，seed={EXTRA_TC_PROBE_SEED}）==="
    )
    records: list[dict[str, Any]] = []
    clean_err_cnt = 0
    minor_cnt = 0
    t0 = perf_counter()
    for idx, sample in enumerate(probe_batch, start=1):
        gen = generate_on_when2call_sample(runner, sample, max_new_tokens=200)
        sc = score_when2call_prediction(sample, gen["raw_text"], ended_with_eos=gen["ended_with_eos"])
        minor_flag = None if sc["correct"] else _looks_like_minor_strict_mismatch(sample, gen["raw_text"])
        if not sc["correct"]:
            if minor_flag:
                minor_cnt += 1
            else:
                clean_err_cnt += 1
        records.append(
            {
                "sample_id": sample["sample_id"],
                "label": sample["label"],
                "question": sample["question"],
                "tool_names": sample["tool_names"],
                "total_tokens": sample["total_tokens"],
                "supervised_tokens": sample["supervised_tokens"],
                "gold_text": sample["gold_text"],
                "gold_call": sample["gold_call"],
                "generation": gen,
                "score": sc,
                "minor_strict_flag": minor_flag,
            }
        )
        if idx % 30 == 0 or idx == len(probe_batch):
            print(
                f"  [{idx:03d}/{len(probe_batch)}] 累计新捞干净错题 {clean_err_cnt}（轻微格式标记 {minor_cnt}）"
                f" | 用时 {perf_counter() - t0:.1f}s"
            )

    _write_jsonl(EXTRA_TC_PROBE_PATH, records)
    prev_audit = json.loads(BLOCK6A_AUDIT_PATH.read_text(encoding="utf-8"))
    prev_tc = prev_audit["mined_261_summary"]["kept_clean_error_counts"]["tool_call"]
    print(f"\n补摸底完成 -> {EXTRA_TC_PROBE_PATH}")
    print(
        f"原有干净 tool_call 错题 {prev_tc} + 本次新增干净错题 {clean_err_cnt} = {prev_tc + clean_err_cnt} 条"
        f"（目标 >= {PER_CLASS_BUDGET} 条）。"
    )
    print("下一步运行：python run_block6_sft_experiment.py --build-arms")


# === 3. 构建并核验零泄漏的同预算双臂训练集 ===
def run_build_v3_scaled() -> None:
    """从全部 <=1024 干净训练池按 500:250:250=1,000（1:1 CALL/NO-CALL）构建放量训练集并验 0 泄漏。"""
    from transformers import AutoTokenizer
    from model_runner import DEFAULT_MODEL_DIR

    cfg = _exp_cfg(v2=False, v3=True)
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    pool_raw = _load_jsonl(TRAIN_POOL_PATH)
    heldout = _load_jsonl(HELDOUT_PATH)

    safe_pool: list[dict[str, Any]] = []
    dropped_dirty = 0
    for s in pool_raw:
        p_ids, f_ids = tokenize_pair(tokenizer, s)
        ex, err = build_sft_example(p_ids, f_ids, max_length=MAX_TRAIN_TOKENS)
        if err is not None or ex is None:
            continue
        if has_gold_missing_required(s):
            dropped_dirty += 1
            continue
        sc = dict(s)
        sc["prompt_tokens"] = ex["prompt_tokens"]
        sc["supervised_tokens"] = ex["supervised_tokens"]
        sc["total_tokens"] = len(ex["input_ids"])
        safe_pool.append(sc)

    scaled_arm: list[dict[str, Any]] = []
    for lbl in LABELS:
        need = cfg["class_budgets"][lbl]
        cls_rows = sorted([s for s in safe_pool if s["label"] == lbl], key=lambda x: x["sample_id"])
        if len(cls_rows) < need:
            raise ValueError(f"v3 干净池类别 {lbl} 仅 {len(cls_rows)} 条，不足 {need} 条")
        random.Random(ARM_SEED).shuffle(cls_rows)
        scaled_arm.extend(cls_rows[:need])
    random.Random(ARM_SEED + 1).shuffle(scaled_arm)

    h_sids = {r["sample_id"] for r in heldout}
    h_norm_qs = {r["normalized_question"] for r in heldout if r.get("normalized_question")}
    h_qs = {r["question"].strip().lower() for r in heldout}
    h_tools = {t for r in heldout for t in r.get("tool_names", [])}
    assert not ({r["sample_id"] for r in scaled_arm} & h_sids), "v3 sample_id 泄漏!"
    assert not ({r.get("normalized_question") for r in scaled_arm if r.get("normalized_question")} & h_norm_qs), "v3 normalized_question 泄漏!"
    assert not ({r["question"].strip().lower() for r in scaled_arm} & h_qs), "v3 question 泄漏!"
    assert not ({t for r in scaled_arm for t in r.get("tool_names", [])} & h_tools), "v3 tool_name 泄漏!"

    _write_jsonl(cfg["random_arm_path"], scaled_arm)
    budget = summarize_arm_budget(scaled_arm)
    report = {
        "experiment_tag": cfg["tag"],
        "class_budgets": cfg["class_budgets"],
        "seed": ARM_SEED,
        "safe_pool_total": len(safe_pool),
        "dropped_dirty_from_pool": dropped_dirty,
        "zero_leakage_against_heldout180": True,
        "scaled_clean_arm": budget,
    }
    cfg["arm_report_path"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [{cfg['tag']}] 放量干净训练集构建完成（heldout_180 零泄漏校验通过）===")
    print(
        f"  scaled_clean_1000 : n={budget['total_samples']} | 类别={budget['per_class_counts']} | "
        f"总tok(p50/p95/max)={budget['total_tokens']['p50']}/{budget['total_tokens']['p95']}/{budget['total_tokens']['max']} | "
        f"监督tok总计={budget['supervised_tokens']['sum']} (均值 {budget['supervised_tokens']['mean']}) | "
        f"唯一工具={budget['unique_tool_count']}"
    )
    print(f"  全池去脏数：{dropped_dirty} | 报告已存：{cfg['arm_report_path']}")


def run_build_arms(v2: bool = False) -> None:
    from transformers import AutoTokenizer
    from model_runner import DEFAULT_MODEL_DIR

    cfg = _exp_cfg(v2)
    if not BLOCK6A_AUDIT_PATH.exists():
        raise FileNotFoundError(f"缺少块 6a 审计文件：{BLOCK6A_AUDIT_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    pool_raw = _load_jsonl(TRAIN_POOL_PATH)
    heldout = _load_jsonl(HELDOUT_PATH)

    # 给全部 <=1024 训练池补齐精确 token 长度字段
    trainable_pool: list[dict[str, Any]] = []
    pool_by_id: dict[str, dict[str, Any]] = {}
    for s in pool_raw:
        p_ids, f_ids = tokenize_pair(tokenizer, s)
        ex, err = build_sft_example(p_ids, f_ids, max_length=MAX_TRAIN_TOKENS)
        if err is None and ex is not None:
            sc = dict(s)
            sc["prompt_tokens"] = ex["prompt_tokens"]
            sc["supervised_tokens"] = ex["supervised_tokens"]
            sc["total_tokens"] = len(ex["input_ids"])
            trainable_pool.append(sc)
            pool_by_id[sc["sample_id"]] = sc

    # 汇总干净错题池：块 6a 审核保留项 + 可选的补摸底干净 tool_call 错题
    audit = json.loads(BLOCK6A_AUDIT_PATH.read_text(encoding="utf-8"))
    clean_error_ids: list[str] = []
    for lbl in LABELS:
        clean_error_ids.extend(audit["kept_sample_ids_by_label"].get(lbl, []))

    extra_added = 0
    extra_dirty_dropped = 0
    if EXTRA_TC_PROBE_PATH.exists():
        for r in _load_jsonl(EXTRA_TC_PROBE_PATH):
            if (not r["score"]["correct"]) and (r.get("minor_strict_flag") is None):
                if cfg["exclude_extra_dirty"] and r["sample_id"] in EXTRA_TC_AUDITED_DIRTY_IDS:
                    extra_dirty_dropped += 1
                    continue
                clean_error_ids.append(r["sample_id"])
                extra_added += 1

    clean_errors = [pool_by_id[sid] for sid in clean_error_ids if sid in pool_by_id]
    print(
        f"[{cfg['tag']}] 可训池 {len(trainable_pool)} 条；汇总干净错题候选 {len(clean_errors)} 条"
        f"（含补摸底新增 {extra_added} 条，剔除二次审计脏例 {extra_dirty_dropped} 条）"
    )

    random_arm, error_arm, report = build_matched_budget_arms(
        trainable_pool,
        clean_errors,
        per_class=PER_CLASS_BUDGET,
        seed=ARM_SEED,
        class_budgets=cfg["class_budgets"],
    )

    # 零泄漏核验（与 heldout_180 核对 sample_id / normalized_question / question / tool_names）
    h_sids = {r["sample_id"] for r in heldout}
    h_norm_qs = {r["normalized_question"] for r in heldout if r.get("normalized_question")}
    h_qs = {r["question"].strip().lower() for r in heldout}
    h_tools = {t for r in heldout for t in r.get("tool_names", [])}

    for name, arm in [("random_arm", random_arm), ("error_filtered_arm", error_arm)]:
        assert not ({r["sample_id"] for r in arm} & h_sids), f"{name} sample_id 泄漏!"
        assert not ({r.get("normalized_question") for r in arm if r.get("normalized_question")} & h_norm_qs), f"{name} normalized_question 泄漏!"
        assert not ({r["question"].strip().lower() for r in arm} & h_qs), f"{name} question 泄漏!"
        assert not ({t for r in arm for t in r.get("tool_names", [])} & h_tools), f"{name} tool_name 泄漏!"

    _write_jsonl(cfg["random_arm_path"], random_arm)
    _write_jsonl(cfg["error_arm_path"], error_arm)
    report["experiment_tag"] = cfg["tag"]
    report["zero_leakage_against_heldout180"] = True
    report["extra_tc_probe_errors_added"] = extra_added
    report["extra_tc_audited_dirty_dropped"] = extra_dirty_dropped
    cfg["arm_report_path"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== [{cfg['tag']}] 同预算双臂构建完成（heldout_180 零泄漏校验通过）===")
    for key in ["random_arm", "error_filtered_arm"]:
        b = report[key]
        print(
            f"  {key:18s}: n={b['total_samples']} | 类别={b['per_class_counts']} | "
            f"总tok(p50/p95/max)={b['total_tokens']['p50']}/{b['total_tokens']['p95']}/{b['total_tokens']['max']} | "
            f"监督tok总计={b['supervised_tokens']['sum']} (均值 {b['supervised_tokens']['mean']}) | "
            f"唯一工具={b['unique_tool_count']}"
        )
    print(f"  两臂重合样本数：{report['overlap_count']} | 全池去脏数：{report['dropped_dirty_from_pool']}")
    print(f"  报告已存：{cfg['arm_report_path']}")


# === 4. 训练/显存预检共用 LoRA 构造 ===
def _build_lora_model_and_tokenizer() -> tuple[Any, Any, str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from model_runner import DEFAULT_MODEL_DIR

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_DIR,
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    return model, tokenizer, device, dtype


def _encode_arm_examples(tokenizer: Any, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for s in samples:
        p_ids, f_ids = tokenize_pair(tokenizer, s)
        ex, err = build_sft_example(p_ids, f_ids, max_length=MAX_TRAIN_TOKENS)
        if err is not None or ex is None:
            raise ValueError(f"训练样本 {s['sample_id']} 掩码核验失败：{err}")
        ex["sample_id"] = s["sample_id"]
        ex["label"] = s["label"]
        encoded.append(ex)
    return encoded


def run_vram_precheck() -> None:
    import torch

    if not RANDOM_ARM_PATH.exists() or not ERROR_ARM_PATH.exists():
        raise FileNotFoundError("请先运行 --build-arms 生成两臂训练集！")

    all_rows = _load_jsonl(RANDOM_ARM_PATH) + _load_jsonl(ERROR_ARM_PATH)
    all_rows.sort(key=lambda x: int(x["total_tokens"]))
    picks = [
        ("shortest", all_rows[0]),
        ("p95", all_rows[int((len(all_rows) - 1) * 0.95)]),
        ("longest", all_rows[-1]),
    ]

    model, tokenizer, device, dtype = _build_lora_model_and_tokenizer()
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=TRAIN_LR,
        weight_decay=TRAIN_WEIGHT_DECAY,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"\n=== 显存预检（device={device}, dtype={dtype}, "
        f"trainable={trainable:,}/{total:,} = {trainable/total*100:.2f}%）==="
    )

    for tag, sample in picks:
        p_ids, f_ids = tokenize_pair(tokenizer, sample)
        ex, err = build_sft_example(p_ids, f_ids, max_length=MAX_TRAIN_TOKENS)
        assert err is None and ex is not None
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
        attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
        labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)

        t0 = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = out.loss
        loss.backward()
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
            peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            peak_mib = 0.0
        dt = perf_counter() - t0
        print(
            f"  [{tag:8s}] {sample['sample_id']} | total_tok={len(ex['input_ids']):4d}, "
            f"sup_tok={ex['supervised_tokens']:3d} | loss={loss.item():.4f} | "
            f"step={dt:.3f}s | peak_VRAM={peak_mib:.1f} MiB"
        )
    print("显存预检安全通过！下一步分别运行 --train-arm random 与 --train-arm error_filtered。")


# === 5. 同超参控制 LoRA SFT 训练 ===
def run_train_arm(arm: str, v2: bool = False, v3: bool = False) -> None:
    import torch

    cfg = _exp_cfg(v2, v3)
    arm_path = cfg["random_arm_path"] if arm in ("random", "scaled_clean") else cfg["error_arm_path"]
    if not arm_path.exists():
        raise FileNotFoundError(f"未找到训练臂文件：{arm_path}，请先跑 --build-arms")

    epochs = cfg["epochs"]
    lr = cfg["lr"]
    grad_accum = cfg["grad_accum"]

    random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(TRAIN_SEED)

    samples = _load_jsonl(arm_path)
    model, tokenizer, device, dtype = _build_lora_model_and_tokenizer()
    encoded = _encode_arm_examples(tokenizer, samples)

    total_sup_tokens = sum(ex["supervised_tokens"] for ex in encoded)
    total_opt_steps = math.ceil(len(encoded) / grad_accum) * epochs
    warmup_steps = max(1, int(total_opt_steps * WARMUP_RATIO))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=TRAIN_WEIGHT_DECAY,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print(
        f"\n=== [{cfg['tag']}] 开始训练臂：{arm}（n={len(encoded)}, epochs={epochs}, "
        f"grad_accum={grad_accum}, opt_steps={total_opt_steps}, lr={lr}, "
        f"dtype={dtype}, sup_tokens/epoch={total_sup_tokens}）==="
    )

    model.train()
    t0 = perf_counter()
    global_opt_step = 0
    epoch_logs: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        ep_order = list(range(len(encoded)))
        random.Random(TRAIN_SEED + epoch).shuffle(ep_order)
        ep_loss_sum = 0.0
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = perf_counter()

        for step_idx, idx in enumerate(ep_order, start=1):
            ex = encoded[idx]
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            raw_loss = out.loss
            ep_loss_sum += float(raw_loss.item())

            rem = len(ep_order) - ((step_idx - 1) // grad_accum) * grad_accum
            denom = min(grad_accum, rem)
            (raw_loss / denom).backward()

            if step_idx % grad_accum == 0 or step_idx == len(ep_order):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], MAX_GRAD_NORM
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if len(encoded) >= 400 and step_idx % 200 == 0 and step_idx < len(ep_order):
                print(
                    f"    [Epoch {epoch}/{epochs} | {step_idx:04d}/{len(encoded)}] "
                    f"running_loss={ep_loss_sum / step_idx:.4f} | opt_steps={global_opt_step} | "
                    f"elapsed={perf_counter() - ep_t0:.1f}s"
                )

        avg_loss = ep_loss_sum / len(encoded)
        ep_sec = perf_counter() - ep_t0
        cur_lr = scheduler.get_last_lr()[0]
        epoch_logs.append(
            {
                "epoch": epoch,
                "avg_loss": round(avg_loss, 4),
                "lr_end": round(cur_lr, 8),
                "seconds": round(ep_sec, 2),
                "opt_steps_so_far": global_opt_step,
            }
        )
        print(
            f"  [Epoch {epoch}/{epochs}] avg_loss={avg_loss:.4f} | "
            f"lr={cur_lr:.2e} | opt_steps={global_opt_step} | time={ep_sec:.1f}s"
        )

    if device == "cuda":
        torch.cuda.synchronize()
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    else:
        peak_mib = 0.0
    total_sec = round(perf_counter() - t0, 2)

    save_dir = ADAPTERS_DIR / f"{arm}_{cfg['adapter_suffix']}"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    meta = {
        "experiment_tag": cfg["tag"],
        "arm": arm,
        "train_file": str(arm_path.relative_to(PROJECT_DIR)),
        "adapter_dir": str(save_dir.relative_to(PROJECT_DIR)),
        "samples": len(encoded),
        "class_budgets": cfg["class_budgets"],
        "supervised_tokens_per_epoch": total_sup_tokens,
        "total_supervised_tokens_seen": total_sup_tokens * epochs,
        "hyperparams": {
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "target_modules": LORA_TARGET_MODULES,
            "epochs": epochs,
            "lr": lr,
            "grad_accum": grad_accum,
            "opt_steps": global_opt_step,
            "weight_decay": TRAIN_WEIGHT_DECAY,
            "seed": TRAIN_SEED,
            "dtype": str(dtype),
        },
        "peak_vram_mib": peak_mib,
        "total_train_seconds": total_sec,
        "epoch_logs": epoch_logs,
    }
    meta_path = OUT_DIR / f"train_meta_{arm}{cfg['out_infix']}_sft.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n[{cfg['tag']}] 训练完成：{arm} | 用时 {total_sec}s | 峰值显存 {peak_mib} MiB")
    print(f"Adapter 已保存：{save_dir}\n训练元信息：{meta_path}")


# === 6. 干净进程重载 Adapter 并在冻结 heldout_180 上跑表 1 ===
def run_eval_arm(arm: str, v2: bool = False, v3: bool = False) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from model_runner import DEFAULT_MODEL_DIR

    cfg = _exp_cfg(v2, v3)
    adapter_dir = ADAPTERS_DIR / f"{arm}_{cfg['adapter_suffix']}"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"未找到 adapter：{adapter_dir}，请先跑 --train-arm {arm}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_DIR,
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    heldout = _load_jsonl(HELDOUT_PATH)
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos)
    decoding = GenerationConfig(
        do_sample=False,
        max_new_tokens=256,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
    )

    print(f"\n=== 干净进程重载 [{cfg['tag']} / {arm}] 评测冻结 heldout_180（共 {len(heldout)} 题，无业务拦截）===")
    records: list[dict[str, Any]] = []
    t0 = perf_counter()
    for idx, sample in enumerate(heldout, start=1):
        messages = [
            {"role": "system", "content": WHEN2CALL_SYSTEM_PROMPT},
            {"role": "user", "content": sample["question"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=to_openai_tools_list(sample["tools"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = int(inputs["input_ids"].shape[1])

        gt0 = perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(**inputs, generation_config=decoding)
        latency_ms = round((perf_counter() - gt0) * 1000.0, 2)

        gen_ids = output_ids[0][input_len:].tolist()
        end = next((i for i, tok in enumerate(gen_ids) if tok in stop_ids), len(gen_ids))
        ended_with_eos = end < len(gen_ids)
        raw_text = tokenizer.decode(gen_ids[:end], skip_special_tokens=True).strip()

        gen = {
            "raw_text": raw_text,
            "input_tokens": input_len,
            "output_tokens": len(gen_ids),
            "ended_with_eos": ended_with_eos,
            "latency_ms": latency_ms,
            "device": device,
        }
        sc = score_when2call_prediction(sample, raw_text, ended_with_eos=ended_with_eos)
        records.append(
            {
                "eval_id": sample["eval_id"],
                "sample_id": sample["sample_id"],
                "source_id": sample["source_id"],
                "label": sample["label"],
                "question": sample["question"],
                "tool_names": sample["tool_names"],
                "gold_call": sample["gold_call"],
                "generation": gen,
                "score": sc,
            }
        )
        if idx % 20 == 0 or idx == len(heldout):
            so_far = sum(1 for r in records if r["score"]["correct"])
            print(f"  [{idx:03d}/{len(heldout)}] 累计正确 {so_far}/{idx} | 用时 {perf_counter() - t0:.1f}s")

    pred_path = OUT_DIR / f"when2call_{arm}{cfg['out_infix']}_heldout180.jsonl"
    sum_path = OUT_DIR / f"when2call_{arm}{cfg['out_infix']}_summary.json"
    _write_jsonl(pred_path, records)
    summary = summarize_when2call_eval(records, f"{arm}_{cfg['adapter_suffix']} (heldout_180)")
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_table1_summary(summary)
    print(f"逐题结果：{pred_path}\n汇总文件：{sum_path}")


# === 7. 离线汇总表 1 + 逐题改退对照 ===
def run_compare_table1(include_v2: bool = False, include_v3: bool = False) -> None:
    files = [
        ("Base 0.5B", OUT_DIR / "when2call_base_heldout180.jsonl"),
        ("v1 Random (40:40:40)", OUT_DIR / "when2call_random_heldout180.jsonl"),
        ("v1 Error-Filt (40:40:40)", OUT_DIR / "when2call_error_filtered_heldout180.jsonl"),
    ]
    if include_v2 or include_v3:
        files.extend(
            [
                ("v2 Random (50:25:25)", OUT_DIR / "when2call_random_v2_heldout180.jsonl"),
                ("v2 Error-Filt (50:25:25)", OUT_DIR / "when2call_error_filtered_v2_heldout180.jsonl"),
            ]
        )
    if include_v3:
        files.append(("v3 Clean1000 (500:250:250)", OUT_DIR / "when2call_scaled_clean_v3_heldout180.jsonl"))
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    print("\n================ 表 1：frozen heldout_180（180 题，纯模型无业务护栏）================")
    print(f"{'模型臂':26s} | {'总正确':10s} | {'tool_call(60)':16s} | {'req_info(60)':14s} | {'cannot(60)':14s} | {'漏调':4s} | {'解析错':6s}")
    print("-" * 105)
    for title, path in files:
        if not path.exists():
            print(f"{title:26s} | [尚未生成: {path.name}]")
            continue
        rows = _load_jsonl(path)
        loaded[title] = {r["eval_id"]: r for r in rows}
        s = summarize_when2call_eval(rows, title)
        tc = s["per_class"]["tool_call"]
        rfi = s["per_class"]["request_for_info"]
        ca = s["per_class"]["cannot_answer"]
        missed = tc["outcomes"].get("missed_call", 0)
        pe = sum(
            c["outcomes"].get("parse_error", 0) + c["outcomes"].get("truncated_parse_error", 0)
            for c in (tc, rfi, ca)
        )
        print(
            f"{title:26s} | {s['overall_correct']:3d}/180({s['overall_acc']*100:4.1f}%) | "
            f"{tc['correct']:2d}/60({tc['acc']*100:4.1f}%)     | "
            f"{rfi['correct']:2d}/60({rfi['acc']*100:4.1f}%)   | "
            f"{ca['correct']:2d}/60({ca['acc']*100:4.1f}%)   | "
            f"{missed:4d} | {pe:6d}"
        )

    pairs = [
        ("Base 0.5B", "v1 Random (40:40:40)"),
        ("Base 0.5B", "v1 Error-Filt (40:40:40)"),
        ("v1 Random (40:40:40)", "v1 Error-Filt (40:40:40)"),
    ]
    if include_v2 or include_v3:
        pairs.extend(
            [
                ("Base 0.5B", "v2 Random (50:25:25)"),
                ("Base 0.5B", "v2 Error-Filt (50:25:25)"),
                ("v2 Random (50:25:25)", "v2 Error-Filt (50:25:25)"),
            ]
        )
    if include_v3:
        pairs.extend(
            [
                ("Base 0.5B", "v3 Clean1000 (500:250:250)"),
                ("v2 Random (50:25:25)", "v3 Clean1000 (500:250:250)"),
                ("v2 Error-Filt (50:25:25)", "v3 Clean1000 (500:250:250)"),
            ]
        )
    for a_name, b_name in pairs:
        if a_name not in loaded or b_name not in loaded:
            continue
        a_map, b_map = loaded[a_name], loaded[b_name]
        fixed_by_cls: Counter = Counter()
        reg_by_cls: Counter = Counter()
        for eid, ra in a_map.items():
            rb = b_map[eid]
            ca_ok, cb_ok = ra["score"]["correct"], rb["score"]["correct"]
            if (not ca_ok) and cb_ok:
                fixed_by_cls[ra["label"]] += 1
            elif ca_ok and (not cb_ok):
                reg_by_cls[ra["label"]] += 1
        print(
            f"\n[逐题改退] {a_name} -> {b_name}："
            f"改对 +{sum(fixed_by_cls.values())} {dict(fixed_by_cls)} | "
            f"退步 -{sum(reg_by_cls.values())} {dict(reg_by_cls)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="TOOL-01 Block 6b: matched-budget SFT experiment runner")
    parser.add_argument("--v2", action="store_true", help="使用 v2 修复配比（50:25:25=100, lr=5e-5, epochs=2, grad_accum=4），不覆盖 v1")
    parser.add_argument("--v3", action="store_true", help="使用 v3 放量干净训练（500:250:250=1000, lr=5e-5, epochs=2, grad_accum=8），不覆盖 v1/v2")
    parser.add_argument("--unit-only", action="store_true", help="跑 6 项离线单测（验证 block6_arm_builder.py）")
    parser.add_argument("--mine-extra-tc", action="store_true", help="补摸底 150 条未探过的干净 tool_call")
    parser.add_argument("--build-arms", action="store_true", help="生成训练集并验 0 泄漏")
    parser.add_argument("--vram-check", action="store_true", help="开训前测短 / P95 / 最长样本显存峰值")
    parser.add_argument("--train-arm", choices=["random", "error_filtered", "scaled_clean"], help="训练指定臂 LoRA adapter")
    parser.add_argument("--eval-arm", choices=["random", "error_filtered", "scaled_clean"], help="干净进程重载指定臂并跑 heldout_180")
    parser.add_argument("--compare-table1", action="store_true", help="离线汇总表 1 与逐题改退（加 --v2/--v3 含对应行）")
    args = parser.parse_args()

    if args.unit_only:
        run_offline_unit_tests()
        return
    if args.compare_table1:
        run_compare_table1(include_v2=args.v2, include_v3=args.v3)
        return
    if args.mine_extra_tc:
        run_offline_unit_tests()
        run_extra_tc_probe()
        return
    if args.build_arms:
        run_offline_unit_tests()
        if args.v3:
            run_build_v3_scaled()
        else:
            run_build_arms(v2=args.v2)
        return
    if args.vram_check:
        run_vram_precheck()
        return
    if args.train_arm:
        run_train_arm(args.train_arm, v2=args.v2, v3=args.v3)
        return
    if args.eval_arm:
        run_eval_arm(args.eval_arm, v2=args.v2, v3=args.v3)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
