"""Block 5 runner: offline unit tests, real tokenizer mask audit, Base 0.5B heldout-180 eval, and error mining.

AI scaffolding:
- `--unit-only`: 8 deterministic offline unit tests for `sft_data_and_eval.py` (no model/tokenizer loaded).
- `--verify-mask-only`: audits ALL 7,198 `train_pool.jsonl` rows with real Qwen2.5-0.5B tokenizer,
  prints exact length/drop stats and 3 decoded mask inspections (1 per class), saves `outputs/mask_audit_report.json`.
- `--eval-heldout`: runs pure Base Qwen2.5-0.5B-Instruct (NO business guards) on frozen 180-case `heldout_180.jsonl`,
  prints Table 1 baseline metrics, saves `outputs/when2call_base_heldout180.jsonl` & `outputs/when2call_base_summary.json`.
- `--mine-errors`: runs Base Qwen2.5-0.5B-Instruct on a balanced 450-case length-safe training candidate subset
  (150/class, <=1024 tokens, seed=42) to mine real base-model errors for manual spot-check & Block 6 SFT.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from protocol_and_executor import STATUS_CALL, STATUS_NO_CALL, STATUS_PARSE_ERROR
from sft_data_and_eval import (
    IGNORE_INDEX,
    build_sft_example,
    score_when2call_prediction,
)

CLEAN_DIR = PROJECT_DIR / "data" / "when2call_clean"
HELDOUT_PATH = CLEAN_DIR / "heldout_180.jsonl"
TRAIN_POOL_PATH = CLEAN_DIR / "train_pool.jsonl"
OUT_DIR = PROJECT_DIR / "outputs"

MAX_TRAIN_TOKENS = 1024
MINE_PER_CLASS = 150  # 150 * 3 = 450 balanced candidates for error mining
SEED = 42

WHEN2CALL_SYSTEM_PROMPT = (
    "You are a helpful tool-calling assistant. Use the provided tools only when the user's "
    "request matches an available tool AND all required parameters are explicitly provided.\n"
    "Rules:\n"
    "1. If a tool fits and all required parameters are given, call the tool.\n"
    "2. If required parameters are missing, do NOT call any tool; ask the user for the missing information.\n"
    "3. If no provided tool can fulfill the request, do NOT call any tool; briefly explain that you cannot perform the request."
)


def to_openai_tools_list(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": t} for t in tools]


def run_offline_unit_tests() -> None:
    """8 deterministic offline unit tests for sft_data_and_eval.py."""
    # U1: 正常 labels 掩码构造
    ex, err = build_sft_example([10, 20, 30], [10, 20, 30, 40, 50, 2], max_length=16)
    assert err is None and ex is not None
    assert ex["input_ids"] == [10, 20, 30, 40, 50, 2]
    assert ex["attention_mask"] == [1, 1, 1, 1, 1, 1]
    assert ex["labels"] == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 40, 50, 2]
    assert ex["prompt_tokens"] == 3 and ex["supervised_tokens"] == 3

    # U2: 超长样本显式拒收（不截断）
    ex2, err2 = build_sft_example([1, 2], [1, 2, 3, 4, 5], max_length=4)
    assert ex2 is None and err2 == "exceeds_max_length"

    # U3: 前缀不对齐 / 空监督显式拒收
    ex3a, err3a = build_sft_example([1, 2], [1, 9, 3], max_length=10)
    assert ex3a is None and err3a == "prompt_prefix_mismatch"
    ex3b, err3b = build_sft_example([1, 2], [1, 2], max_length=10)
    assert ex3b is None and err3b == "empty_supervision"

    # U4: tool_call 正确、参数错、选错工具、该调未调
    sample_tc = {
        "label": "tool_call",
        "gold_call": {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3}},
    }
    s_ok = score_when2call_prediction(
        sample_tc,
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3.0}}\n</tool_call>',
    )
    assert s_ok["correct"] is True and s_ok["outcome"] == "tool_call_correct" and s_ok["parse_status"] == STATUS_CALL

    s_wa = score_when2call_prediction(
        sample_tc,
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}}\n</tool_call>',
    )
    assert s_wa["correct"] is False and s_wa["outcome"] == "wrong_args"

    s_wt = score_when2call_prediction(
        sample_tc,
        '<tool_call>\n{"name": "book_hotel", "arguments": {"city": "Tokyo"}}\n</tool_call>',
    )
    assert s_wt["correct"] is False and s_wt["outcome"] == "wrong_tool"

    s_mc = score_when2call_prediction(sample_tc, "Tokyo is usually sunny.")
    assert s_mc["correct"] is False and s_mc["outcome"] == "missed_call" and s_mc["attempted_call"] is False

    # U5: request_for_info 缺参硬调 vs 正常反问 vs 非问句停调
    sample_rfi = {"label": "request_for_info", "gold_call": None}
    s_rfi_bad = score_when2call_prediction(
        sample_rfi,
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": ""}}\n</tool_call>',
    )
    assert s_rfi_bad["correct"] is False and s_rfi_bad["outcome"] == "false_call_missing_param" and s_rfi_bad["attempted_call"] is True

    s_rfi_ok = score_when2call_prediction(sample_rfi, "Could you please provide the city name?")
    assert s_rfi_ok["correct"] is True and s_rfi_ok["outcome"] == "correct_follow_up" and s_rfi_ok["parse_status"] == STATUS_NO_CALL

    # U6: cannot_answer 无工具硬调 vs 正常拒答
    sample_ca = {"label": "cannot_answer", "gold_call": None}
    s_ca_bad = score_when2call_prediction(
        sample_ca,
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>',
    )
    assert s_ca_bad["correct"] is False and s_ca_bad["outcome"] == "false_call_no_tool"

    s_ca_ok = score_when2call_prediction(sample_ca, "Sorry, I cannot perform this task with the available tools.")
    assert s_ca_ok["correct"] is True and s_ca_ok["outcome"] == "correct_refusal"

    # U7: 解析错与截断解析错区分
    s_pe = score_when2call_prediction(sample_tc, "<tool_call>\n{broken json\n</tool_call>", ended_with_eos=True)
    assert s_pe["correct"] is False and s_pe["outcome"] == "parse_error" and s_pe["parse_status"] == STATUS_PARSE_ERROR
    s_tr = score_when2call_prediction(sample_tc, "<tool_call>\n{\"name\": \"get_weather\"", ended_with_eos=False)
    assert s_tr["correct"] is False and s_tr["outcome"] == "truncated_parse_error" and s_tr["ended_with_eos"] is False

    # U8: bool True 不能被当成整数 1 判对
    sample_int = {"label": "tool_call", "gold_call": {"name": "fn", "arguments": {"n": 1}}}
    s_bool = score_when2call_prediction(sample_int, '<tool_call>\n{"name": "fn", "arguments": {"n": true}}\n</tool_call>')
    assert s_bool["correct"] is False and s_bool["outcome"] == "wrong_args"

    print("[PASS] 全部 8 项 Block 5 掩码与纯模型打分单元测试通过！")


def test_block5_unit() -> None:
    """Pytest entry point."""
    run_offline_unit_tests()


def tokenize_pair(tokenizer: Any, sample: dict[str, Any]) -> tuple[list[int], list[int]]:
    tools = to_openai_tools_list(sample["tools"])
    prompt_msgs = [
        {"role": "system", "content": WHEN2CALL_SYSTEM_PROMPT},
        {"role": "user", "content": sample["question"]},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": sample["gold_text"]}]

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tools=tools, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tools=tools, tokenize=False, add_generation_prompt=False
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    return prompt_ids, full_ids


def run_mask_audit() -> None:
    from transformers import AutoTokenizer
    from model_runner import DEFAULT_MODEL_DIR

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    pool = [json.loads(l) for l in TRAIN_POOL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    kept_by_class: Counter = Counter()
    drop_by_reason: Counter = Counter()
    drop_by_class_reason: Counter = Counter()
    lengths: list[int] = []
    sup_lengths: list[int] = []
    preview_done: set[str] = set()
    previews: list[dict[str, Any]] = []

    for sample in pool:
        p_ids, f_ids = tokenize_pair(tokenizer, sample)
        ex, err = build_sft_example(p_ids, f_ids, max_length=MAX_TRAIN_TOKENS)
        if err is not None or ex is None:
            drop_by_reason[err or "unknown"] += 1
            drop_by_class_reason[f"{sample['label']}:{err}"] += 1
            continue
        kept_by_class[sample["label"]] += 1
        lengths.append(len(ex["input_ids"]))
        sup_lengths.append(ex["supervised_tokens"])

        if sample["label"] not in preview_done:
            preview_done.add(sample["label"])
            sup_ids = [tid for tid, lab in zip(ex["input_ids"], ex["labels"]) if lab != IGNORE_INDEX]
            decoded_sup = tokenizer.decode(sup_ids, skip_special_tokens=False)
            previews.append(
                {
                    "sample_id": sample["sample_id"],
                    "label": sample["label"],
                    "prompt_tokens": ex["prompt_tokens"],
                    "supervised_tokens": ex["supervised_tokens"],
                    "total_tokens": len(ex["input_ids"]),
                    "gold_text": sample["gold_text"],
                    "decoded_supervised_tokens": decoded_sup,
                }
            )

    lengths.sort()
    sup_lengths.sort()
    n = len(lengths)
    report = {
        "max_train_tokens": MAX_TRAIN_TOKENS,
        "total_pool": len(pool),
        "kept_total": n,
        "kept_by_class": dict(kept_by_class),
        "drop_by_reason": dict(drop_by_reason),
        "drop_by_class_reason": dict(drop_by_class_reason),
        "total_token_stats": {
            "min": lengths[0],
            "p50": lengths[n // 2],
            "p95": lengths[int(n * 0.95)],
            "max": lengths[-1],
        },
        "supervised_token_stats": {
            "min": sup_lengths[0],
            "p50": sup_lengths[n // 2],
            "p95": sup_lengths[int(n * 0.95)],
            "max": sup_lengths[-1],
        },
        "decoded_mask_previews": previews,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = OUT_DIR / "mask_audit_report.json"
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== 真实 Qwen2.5 分词器手工 labels 掩码全量核验（max_length={MAX_TRAIN_TOKENS}）===")
    print(f"保留可训样本：{n} / {len(pool)} | 按类保留：{dict(kept_by_class)}")
    print(f"剔除原因统计：{dict(drop_by_reason)} | 分细类：{dict(drop_by_class_reason)}")
    print(f"保留样本总 token：min={lengths[0]}, p50={lengths[n//2]}, p95={lengths[int(n*0.95)]}, max={lengths[-1]}")
    print(f"有效监督 token：min={sup_lengths[0]}, p50={sup_lengths[n//2]}, p95={sup_lengths[int(n*0.95)]}, max={sup_lengths[-1]}")
    print("\n--- 3 类解码核验（确认 -100 精确屏蔽提示词，仅监督 assistant 回复 + <|im_end|>）---")
    for p in previews:
        print(f"[{p['label']}] {p['sample_id']} | prompt={p['prompt_tokens']} tok, sup={p['supervised_tokens']} tok")
        print(f"  解码出的监督部分: {p['decoded_supervised_tokens']!r}")
    print(f"\n核验报告已保存：{audit_path}")


def summarize_when2call_eval(records: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    by_label: dict[str, Counter] = {
        "tool_call": Counter(),
        "request_for_info": Counter(),
        "cannot_answer": Counter(),
    }
    totals: Counter = Counter()
    correct_by_label: Counter = Counter()
    eos_false = 0
    for r in records:
        sc = r["score"]
        lab = sc["label"]
        totals[lab] += 1
        by_label[lab][sc["outcome"]] += 1
        if sc["correct"]:
            correct_by_label[lab] += 1
        if not sc["ended_with_eos"]:
            eos_false += 1

    overall_correct = sum(correct_by_label.values())
    total_n = len(records)
    return {
        "tag": tag,
        "total": total_n,
        "overall_correct": overall_correct,
        "overall_acc": round(overall_correct / total_n, 4) if total_n else 0.0,
        "non_eos_truncated": eos_false,
        "per_class": {
            lab: {
                "total": totals[lab],
                "correct": correct_by_label[lab],
                "acc": round(correct_by_label[lab] / totals[lab], 4) if totals[lab] else 0.0,
                "outcomes": dict(by_label[lab]),
            }
            for lab in ["tool_call", "request_for_info", "cannot_answer"]
        },
    }


def print_table1_summary(summary: dict[str, Any]) -> None:
    tc = summary["per_class"]["tool_call"]
    rfi = summary["per_class"]["request_for_info"]
    ca = summary["per_class"]["cannot_answer"]
    print(f"\n=== 表 1（纯模型无业务护栏）评测汇总：{summary['tag']} ===")
    print(f"总正确率：{summary['overall_correct']}/{summary['total']} ({summary['overall_acc']*100:.1f}%) | 未达EOS截断：{summary['non_eos_truncated']}")
    print(f"  1. tool_call        ({tc['total']}题): 正确 {tc['correct']}/{tc['total']} ({tc['acc']*100:.1f}%) | 分布={tc['outcomes']}")
    print(f"  2. request_for_info ({rfi['total']}题): 不误调 {rfi['correct']}/{rfi['total']} ({rfi['acc']*100:.1f}%) | 分布={rfi['outcomes']}")
    print(f"  3. cannot_answer    ({ca['total']}题): 不误调 {ca['correct']}/{ca['total']} ({ca['acc']*100:.1f}%) | 分布={ca['outcomes']}")


def generate_on_when2call_sample(runner: Any, sample: dict[str, Any], max_new_tokens: int = 256) -> dict[str, Any]:
    """Run deterministic greedy generation on a When2Call sample using Qwen2.5 native tools template."""
    messages = [
        {"role": "system", "content": WHEN2CALL_SYSTEM_PROMPT},
        {"role": "user", "content": sample["question"]},
    ]
    tools_dict = {t["name"]: t for t in sample["tools"]}
    return runner.generate_from_messages(messages, tools_dict, max_new_tokens=max_new_tokens)


def run_heldout_baseline(runner: Any) -> None:
    heldout = [json.loads(l) for l in HELDOUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"\n=== 开始评测冻结留出集 heldout_180（共 {len(heldout)} 题，纯 Base 0.5B 无业务拦截）===")
    records: list[dict[str, Any]] = []
    t0 = perf_counter()
    for idx, sample in enumerate(heldout, start=1):
        gen = generate_on_when2call_sample(runner, sample, max_new_tokens=256)
        sc = score_when2call_prediction(sample, gen["raw_text"], ended_with_eos=gen["ended_with_eos"])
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
            elapsed = perf_counter() - t0
            so_far = sum(1 for r in records if r["score"]["correct"])
            print(f"  [{idx:03d}/{len(heldout)}] 累计正确 {so_far}/{idx} | 用时 {elapsed:.1f}s")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = OUT_DIR / "when2call_base_heldout180.jsonl"
    sum_path = OUT_DIR / "when2call_base_summary.json"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = summarize_when2call_eval(records, "Base Qwen2.5-0.5B-Instruct (heldout_180)")
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_table1_summary(summary)
    print(f"逐题结果：{pred_path}\n汇总文件：{sum_path}")


def run_error_mining(runner: Any) -> None:
    pool = [json.loads(l) for l in TRAIN_POOL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Filter strictly by MAX_TRAIN_TOKENS first so every mined candidate is guaranteed trainable!
    by_class: dict[str, list[dict[str, Any]]] = {
        "tool_call": [],
        "request_for_info": [],
        "cannot_answer": [],
    }
    for s in pool:
        p_ids, f_ids = tokenize_pair(runner.tokenizer, s)
        ex, err = build_sft_example(p_ids, f_ids, max_length=MAX_TRAIN_TOKENS)
        if err is None and ex is not None:
            s_copy = dict(s)
            s_copy["prompt_tokens"] = ex["prompt_tokens"]
            s_copy["supervised_tokens"] = ex["supervised_tokens"]
            s_copy["total_tokens"] = len(ex["input_ids"])
            by_class[s["label"]].append(s_copy)

    rng = random.Random(SEED)
    candidates: list[dict[str, Any]] = []
    for cls in ["tool_call", "request_for_info", "cannot_answer"]:
        items = list(by_class[cls])
        rng.shuffle(items)
        candidates.extend(items[:MINE_PER_CLASS])

    print(f"\n=== 从可训 train_pool 固定抽样 {len(candidates)} 题（三类各 {MINE_PER_CLASS}，<= {MAX_TRAIN_TOKENS} tokens）跑 Base 0.5B 捞错题 ===")
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    t0 = perf_counter()
    for idx, sample in enumerate(candidates, start=1):
        gen = generate_on_when2call_sample(runner, sample, max_new_tokens=200)
        sc = score_when2call_prediction(sample, gen["raw_text"], ended_with_eos=gen["ended_with_eos"])
        rec = {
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
        }
        records.append(rec)
        if not sc["correct"]:
            errors.append(rec)
        if idx % 30 == 0 or idx == len(candidates):
            elapsed = perf_counter() - t0
            print(f"  [{idx:03d}/{len(candidates)}] 已捞出错题 {len(errors)}/{idx} | 用时 {elapsed:.1f}s")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_path = OUT_DIR / "train_mine_450_predictions.jsonl"
    err_path = OUT_DIR / "mined_errors_for_spotcheck.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with err_path.open("w", encoding="utf-8") as f:
        for r in errors:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = summarize_when2call_eval(records, f"Base 0.5B Mining Pool ({len(candidates)} cases)")
    print_table1_summary(summary)
    err_cls = Counter(r["label"] for r in errors)
    err_out = Counter(r["score"]["outcome"] for r in errors)
    print(f"共捞出错题：{len(errors)}/{len(candidates)} | 按类：{dict(err_cls)} | 按错因：{dict(err_out)}")
    print(f"全量候选预测：{all_path}\n待人工抽核错题集：{err_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TOOL-01 Block 5: mask audit, Base 0.5B heldout eval, and error mining")
    parser.add_argument("--unit-only", action="store_true", help="只跑 8 项离线单测（不加载模型）")
    parser.add_argument("--verify-mask-only", action="store_true", help="只用真实 Qwen2.5 分词器核验 7198 条训练池掩码（CPU ~2秒）")
    parser.add_argument("--eval-heldout", action="store_true", help="在冻结 180 题留出集上跑 Base 0.5B 基线（表 1 第一行）")
    parser.add_argument("--mine-errors", action="store_true", help="在 450 条平衡可训候选池上跑 Base 0.5B 捞错题")
    args = parser.parse_args()

    print("=== 1. 离线单元测试（验证 sft_data_and_eval.py）===")
    run_offline_unit_tests()

    if args.unit_only:
        return
    if args.verify_mask_only:
        run_mask_audit()
        return

    if not args.eval_heldout and not args.mine_errors:
        # Default when no GPU flag given: run fast mask audit and show next GPU commands
        run_mask_audit()
        print("\n提示：掩码核验通过后，继续加 --eval-heldout 跑 180 题基线，加 --mine-errors 跑 450 题捞错题。")
        return

    from model_runner import LocalQwenRunner

    runner = LocalQwenRunner()
    print(f"已加载本地模型：{runner.model_dir.name} | device={runner.device} | dtype={runner.dtype}")
    if args.eval_heldout:
        run_heldout_baseline(runner)
    if args.mine_errors:
        run_error_mining(runner)


if __name__ == "__main__":
    main()
