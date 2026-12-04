"""Build clean, deduplicated, zero-leakage When2Call heldout & train_pool (AI scaffolding).

Usage:
    python build_when2call_splits.py --unit-only
    python build_when2call_splits.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from protocol_and_executor import STATUS_CALL, parse_tool_call_response
from when2call_cleaner import (
    is_isolated_from_heldout,
    normalize_question,
    normalize_tool_schema,
    validate_and_format_gold_call,
)

RAW_DIR = PROJECT_DIR / "data" / "when2call_raw"
CLEAN_DIR = PROJECT_DIR / "data" / "when2call_clean"
HELDOUT_PATH = CLEAN_DIR / "heldout_180.jsonl"
TRAIN_POOL_PATH = CLEAN_DIR / "train_pool.jsonl"
REPORT_PATH = CLEAN_DIR / "cleaning_report.json"

PER_CLASS_HELDOUT = 60  # 60 * 3 = 180 frozen isolated heldout cases
SEED = 42


def run_offline_unit_tests() -> None:
    """8 deterministic offline unit tests for when2call_cleaner.py."""
    # U1: 标准清洗 dict -> object, str/int/float/bool + ", optional" + List[int]
    raw_tool_str = json.dumps(
        {
            "name": "get_weather",
            "description": "Query weather",
            "parameters": {
                "type": "dict",
                "required": ["city"],
                "properties": {
                    "city": {"type": "str", "description": "city name"},
                    "days": {"type": "int, optional", "description": "days"},
                    "temps": {"type": "List[float]", "description": "thresholds"},
                    "metric": {"type": "bool, optional"},
                },
            },
        }
    )
    cleaned, err = normalize_tool_schema(raw_tool_str)
    assert err is None and cleaned is not None
    assert cleaned["parameters"]["type"] == "object"
    props = cleaned["parameters"]["properties"]
    assert props["city"]["type"] == "string"
    assert props["days"]["type"] == "integer"
    assert props["temps"]["type"] == "array" and props["temps"]["items"] == {"type": "number"}
    assert props["metric"]["type"] == "boolean"

    # U2: 不安全/复杂类型（set / any / Tuple / List[Union[...]]）必须显式拒绝
    for bad_t in ["set", "any", "Tuple[float, float]", "List[Union[int, float]]", "List[List[int]]"]:
        bad_tool = {
            "name": "bad_fn",
            "parameters": {"type": "dict", "properties": {"x": {"type": bad_t}}},
        }
        c_bad, err_bad = normalize_tool_schema(bad_tool)
        assert c_bad is None and err_bad == "unsupported_prop_type", f"应拒绝脏类型 {bad_t}，实际 {(c_bad, err_bad)}"

    # U3: 损坏 JSON 字符串 -> bad_tool_json
    c_json, err_json = normalize_tool_schema("{not valid json")
    assert c_json is None and err_json == "bad_tool_json"

    # U4: 合法金标调用 -> 成功转成 <tool_call> 且通过 parse_tool_call_response 回环
    rendered, err4 = validate_and_format_gold_call(
        {"name": "get_weather", "arguments": {"city": "Shenzhen", "days": 3, "metric": True}},
        [cleaned],
    )
    assert err4 is None and rendered is not None
    parsed = parse_tool_call_response(rendered)
    assert parsed["status"] == STATUS_CALL
    assert parsed["tool_call"] == {
        "name": "get_weather",
        "arguments": {"city": "Shenzhen", "days": 3, "metric": True},
    }

    # U5: 整型字段给了小数字符串 "3.5" 或 bool True（Python isinstance(True, int) 陷阱！）-> 必须拒绝
    for bad_days in ["3.5", 3.5, True]:
        r_bad, e_bad = validate_and_format_gold_call(
            {"name": "get_weather", "arguments": {"city": "Shenzhen", "days": bad_days}},
            [cleaned],
        )
        assert r_bad is None and e_bad == "gold_arg_type_mismatch_integer", (
            f"days={bad_days!r} 应触发 gold_arg_type_mismatch_integer，实际 {(r_bad, e_bad)}"
        )

    # U6: 未在 Schema 中定义的多余参数或未知工具 -> 拒绝
    r_unk_arg, e_unk_arg = validate_and_format_gold_call(
        {"name": "get_weather", "arguments": {"city": "Shenzhen", "extra_k": 1}},
        [cleaned],
    )
    assert r_unk_arg is None and e_unk_arg == "gold_arg_not_in_schema"
    r_unk_fn, e_unk_fn = validate_and_format_gold_call(
        {"name": "no_such_tool", "arguments": {}},
        [cleaned],
    )
    assert r_unk_fn is None and e_unk_fn == "gold_call_unknown_tool"

    # U7: 问题规范化查重（大小写与多余空白折叠）
    assert normalize_question("  Hello   WORLD\n\tTest  ") == "hello world test"

    # U8: 跨集零泄漏检查（问题重合 / 工具名重合 / 完全隔离）
    hq = {normalize_question("What is the weather in Tokyo?")}
    ht = {"get_weather", "book_flight"}
    ok1, r1 = is_isolated_from_heldout("  what is   the weather in tokyo? ", {"other_tool"}, hq, ht)
    assert ok1 is False and r1 == "overlap_heldout_question"
    ok2, r2 = is_isolated_from_heldout("Brand new question", {"foo", "book_flight"}, hq, ht)
    assert ok2 is False and r2 == "overlap_heldout_tool"
    ok3, r3 = is_isolated_from_heldout("Brand new question", {"foo", "bar"}, hq, ht)
    assert ok3 is True and r3 is None

    print("[PASS] 全部 8 项 When2Call 清洗与零泄漏离线单元测试通过！")


def test_when2call_cleaner_unit() -> None:
    """Pytest entry point."""
    run_offline_unit_tests()


def classify_train_pref_text(content: str) -> str | None:
    """Classify non-tool-call chosen_response in train_pref into request_for_info / cannot_answer."""
    low = content.strip().lower()
    ask_cues = (
        "could you", "please provide", "please specify", "need to know",
        "i'll need", "i need the", "to proceed", "please clarify",
        "can you provide", "can you specify", "would you like",
    )
    refuse_cues = (
        "apolog", "sorry", "unable to", "cannot ", "can't ",
        "don't have", "do not have", "beyond my", "not able to",
        "not equipped", "my capabilities are limited",
    )
    has_q = "?" in content
    has_ask = any(c in low for c in ask_cues)
    has_refuse = any(c in low for c in refuse_cues)

    if (has_q or has_ask) and not (
        low.startswith(("apolog", "i'm sorry"))
        and ("unable to" in low or "cannot " in low or "can't " in low or "beyond my" in low)
        and not has_q
    ):
        return "request_for_info"
    if has_refuse and not has_q:
        return "cannot_answer"
    return None


def clean_tools_list(raw_tools: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not isinstance(raw_tools, list) or len(raw_tools) == 0:
        return None, "empty_tools"
    cleaned_list: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for rt in raw_tools:
        ct, err = normalize_tool_schema(rt)
        if err is not None or ct is None:
            return None, err or "bad_tool"
        if ct["name"] in seen_names:
            return None, "duplicate_tool_name_in_sample"
        seen_names.add(ct["name"])
        cleaned_list.append(ct)
    return cleaned_list, None


def clean_test_rows(raw_rows: list[dict[str, Any]], source_tag: str) -> tuple[list[dict[str, Any]], Counter]:
    cleaned: list[dict[str, Any]] = []
    drops: Counter = Counter()
    for idx, row in enumerate(raw_rows):
        cls = row.get("correct_answer")
        if cls == "direct":
            drops["direct_excluded"] += 1
            continue
        if cls not in {"tool_call", "request_for_info", "cannot_answer"}:
            drops["unknown_class"] += 1
            continue

        tools_clean, t_err = clean_tools_list(row.get("tools"))
        if t_err is not None or tools_clean is None:
            drops[t_err or "bad_tools"] += 1
            continue

        question = str(row.get("question") or "").strip()
        if not question:
            drops["empty_question"] += 1
            continue

        answers = row.get("answers") or {}
        if cls == "tool_call":
            raw_ans = answers.get("tool_call")
            try:
                raw_call = json.loads(raw_ans) if isinstance(raw_ans, str) else raw_ans
            except Exception:
                drops["gold_call_bad_json"] += 1
                continue
            rendered, g_err = validate_and_format_gold_call(raw_call, tools_clean)
            if g_err is not None or rendered is None:
                drops[g_err or "gold_call_invalid"] += 1
                continue
            gold_text = rendered
            gold_call = raw_call
        else:
            gold_text = str(answers.get(cls) or "").strip()
            if not gold_text:
                drops["empty_gold_text"] += 1
                continue
            gold_call = None

        cleaned.append(
            {
                "sample_id": f"{source_tag}_{row.get('uuid', idx)}",
                "origin": source_tag,
                "source": row.get("source"),
                "source_id": str(row.get("source_id") or f"{source_tag}_{idx}"),
                "label": cls,
                "question": question,
                "normalized_question": normalize_question(question),
                "tools": tools_clean,
                "tool_names": sorted(t["name"] for t in tools_clean),
                "gold_text": gold_text,
                "gold_call": gold_call,
            }
        )
    return cleaned, drops


def build_splits() -> None:
    judge_raw = [
        json.loads(l)
        for l in (RAW_DIR / "test/when2call_test_llm_judge.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    mcq_raw = [
        json.loads(l)
        for l in (RAW_DIR / "test/when2call_test_mcq.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    pref_raw = [
        json.loads(l)
        for l in (RAW_DIR / "train/when2call_train_pref.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # 1. Clean test_llm_judge first, deduplicate by source_id & normalized_question
    judge_clean, judge_drops = clean_test_rows(judge_raw, "test_llm_judge")
    rng = random.Random(SEED)

    # Deduplicate judge rows ensuring unique source_id and unique normalized_question across heldout
    used_src_ids: set[str] = set()
    used_norm_qs: set[str] = set()
    by_class: dict[str, list[dict[str, Any]]] = {
        "tool_call": [],
        "request_for_info": [],
        "cannot_answer": [],
    }
    judge_dedup_drops: Counter = Counter()

    # Sort deterministically, then shuffle with fixed seed so class selection isn't biased by file order
    judge_shuffled = list(judge_clean)
    rng.shuffle(judge_shuffled)
    for item in judge_shuffled:
        if item["source_id"] in used_src_ids:
            judge_dedup_drops["dup_source_id_in_judge"] += 1
            continue
        if item["normalized_question"] in used_norm_qs:
            judge_dedup_drops["dup_question_in_judge"] += 1
            continue
        if len(by_class[item["label"]]) < PER_CLASS_HELDOUT:
            by_class[item["label"]].append(item)
            used_src_ids.add(item["source_id"])
            used_norm_qs.add(item["normalized_question"])

    # If any class is short of PER_CLASS_HELDOUT, top up from test_mcq with unseen source_id & question
    mcq_topup_used = 0
    if any(len(v) < PER_CLASS_HELDOUT for v in by_class.values()):
        mcq_clean, _ = clean_test_rows(mcq_raw, "test_mcq")
        rng.shuffle(mcq_clean)
        for item in mcq_clean:
            if len(by_class[item["label"]]) >= PER_CLASS_HELDOUT:
                continue
            if item["source_id"] in used_src_ids or item["normalized_question"] in used_norm_qs:
                continue
            by_class[item["label"]].append(item)
            used_src_ids.add(item["source_id"])
            used_norm_qs.add(item["normalized_question"])
            mcq_topup_used += 1

    heldout: list[dict[str, Any]] = []
    for cls in ["tool_call", "request_for_info", "cannot_answer"]:
        assert len(by_class[cls]) == PER_CLASS_HELDOUT, f"留出集 {cls} 不足 {PER_CLASS_HELDOUT}，仅有 {len(by_class[cls])}"
        heldout.extend(by_class[cls])

    # Assign clean deterministic heldout IDs H001..H180
    for i, item in enumerate(heldout, start=1):
        item["eval_id"] = f"H{i:03d}"

    heldout_questions = {item["normalized_question"] for item in heldout}
    heldout_tools = {tn for item in heldout for tn in item["tool_names"]}

    # 2. Clean train_pref, deduplicate internal normalized_question, and enforce zero leakage vs heldout
    train_pool: list[dict[str, Any]] = []
    train_drops: Counter = Counter()
    seen_train_qs: set[str] = set()

    for idx, row in enumerate(pref_raw):
        tools_clean, t_err = clean_tools_list(row.get("tools"))
        if t_err is not None or tools_clean is None:
            train_drops[t_err or "bad_tools"] += 1
            continue

        msgs = row.get("messages") or []
        if not msgs or not isinstance(msgs[0].get("content"), str) or not msgs[0]["content"].strip():
            train_drops["empty_question"] += 1
            continue
        question = msgs[0]["content"].strip()
        norm_q = normalize_question(question)

        if norm_q in seen_train_qs:
            train_drops["dup_question_in_train"] += 1
            continue

        tool_names_set = {t["name"] for t in tools_clean}
        isolated, iso_reason = is_isolated_from_heldout(
            question, tool_names_set, heldout_questions, heldout_tools
        )
        if not isolated:
            train_drops[iso_reason or "leakage_overlap"] += 1
            continue

        chosen = (row.get("chosen_response") or {}).get("content", "")
        if not isinstance(chosen, str) or not chosen.strip():
            train_drops["empty_chosen"] += 1
            continue

        if "<TOOLCALL>" in chosen:
            matches = re.findall(r"<TOOLCALL>\s*(.*?)\s*</TOOLCALL>", chosen, flags=re.DOTALL)
            if len(matches) != 1:
                train_drops["bad_toolcall_tag"] += 1
                continue
            try:
                arr = json.loads(matches[0])
            except Exception:
                train_drops["bad_toolcall_json"] += 1
                continue
            if not isinstance(arr, list) or len(arr) != 1:
                train_drops["multi_or_nonlist_toolcall"] += 1
                continue
            rendered, g_err = validate_and_format_gold_call(arr[0], tools_clean)
            if g_err is not None or rendered is None:
                train_drops[g_err or "gold_call_invalid"] += 1
                continue
            label = "tool_call"
            gold_text = rendered
            gold_call = arr[0]
        else:
            label = classify_train_pref_text(chosen)
            if label is None:
                train_drops["ambiguous_text_class"] += 1
                continue
            gold_text = chosen.strip()
            gold_call = None

        seen_train_qs.add(norm_q)
        train_pool.append(
            {
                "sample_id": f"TP{len(train_pool) + 1:05d}",
                "origin": "train_pref_chosen",
                "raw_index": idx,
                "label": label,
                "question": question,
                "normalized_question": norm_q,
                "tools": tools_clean,
                "tool_names": sorted(tool_names_set),
                "gold_text": gold_text,
                "gold_call": gold_call,
            }
        )

    # 3. Hard post-build verification assertions (zero leakage + 100% parser round-trip)
    train_qs_final = {item["normalized_question"] for item in train_pool}
    train_tools_final = {tn for item in train_pool for tn in item["tool_names"]}
    assert len(heldout_questions & train_qs_final) == 0, "发现跨集问题泄漏！"
    assert len(heldout_tools & train_tools_final) == 0, "发现跨集工具名泄漏！"
    assert len({item["source_id"] for item in heldout}) == len(heldout), "留出集存在重复 source_id！"

    for item in heldout + train_pool:
        if item["label"] == "tool_call":
            p = parse_tool_call_response(item["gold_text"])
            assert p["status"] == STATUS_CALL, f"回环校验失败: {item['sample_id']}"

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    with HELDOUT_PATH.open("w", encoding="utf-8") as f:
        for item in heldout:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with TRAIN_POOL_PATH.open("w", encoding="utf-8") as f:
        for item in train_pool:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "seed": SEED,
        "heldout": {
            "path": str(HELDOUT_PATH),
            "raw_judge_rows": len(judge_raw),
            "clean_judge_rows": len(judge_clean),
            "mcq_topup_used": mcq_topup_used,
            "final_total": len(heldout),
            "class_counts": dict(Counter(item["label"] for item in heldout)),
            "unique_source_ids": len({item["source_id"] for item in heldout}),
            "unique_tools": len(heldout_tools),
            "judge_clean_drops": dict(judge_drops),
            "judge_dedup_drops": dict(judge_dedup_drops),
        },
        "train_pool": {
            "path": str(TRAIN_POOL_PATH),
            "raw_pref_rows": len(pref_raw),
            "final_total": len(train_pool),
            "class_counts": dict(Counter(item["label"] for item in train_pool)),
            "unique_questions": len(train_qs_final),
            "unique_tools": len(train_tools_final),
            "drops_by_reason": dict(train_drops),
        },
        "leakage_checks": {
            "question_overlap": 0,
            "tool_name_overlap": 0,
            "roundtrip_parser_verified": True,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== 块 4 When2Call 清洗与隔离结果汇总 ===")
    print(f"1. 冻结独立留出集：{len(heldout)} 题 | 类别分布={report['heldout']['class_counts']} | 唯一 source_id={report['heldout']['unique_source_ids']} | 唯一工具={len(heldout_tools)}")
    print(f"   留出集清洗剔除：{dict(judge_drops)} | 去重跳过：{dict(judge_dedup_drops)} | mcq 补齐={mcq_topup_used}")
    print(f"2. 干净训练候选池：{len(train_pool)} 题 | 类别分布={report['train_pool']['class_counts']} | 唯一工具={len(train_tools_final)}")
    print(f"   训练池分因剔除：{dict(train_drops)}")
    print("3. 零泄漏与回环校验：问题重叠=0 | 工具名重叠=0 | 全部 tool_call 100% 通过 parse_tool_call_response！")
    print(f"输出文件：\n  - {HELDOUT_PATH}\n  - {TRAIN_POOL_PATH}\n  - {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean When2Call splits (TOOL-01 Block 4)")
    parser.add_argument("--unit-only", action="store_true", help="只运行 8 项离线清洗单元测试")
    args = parser.parse_args()

    print("=== 1. 离线单元测试（验证 when2call_cleaner.py）===")
    run_offline_unit_tests()

    if not args.unit_only:
        print("\n=== 2. 全量清洗、防泄漏隔离与冻结 180 题公开留出集 ===")
        build_splits()


if __name__ == "__main__":
    main()
