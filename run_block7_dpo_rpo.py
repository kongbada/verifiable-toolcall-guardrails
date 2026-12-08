"""TOOL-01 Block 7 (v4): Controlled LoRA DPO + NLL (RPO) Experiment on When2Call.

严格对标 v3 Clean1000（同 500:250:250=1,000 chosen 预算、同 Qwen2.5-0.5B-Instruct 底模、
同 LoRA r=8/alpha=16 7 线性层 bf16、同冻结 heldout_180 零护栏贪心评测），唯一变量为：
  v3: 纯 SFT 交叉熵
  v4: DPO + NLL (RPO) 成对偏好优化（复用硬盘现成 when2call_train_pref.jsonl）

核心工程防坑：
1. 1-to-1 通过 train_pool.raw_index 精确回溯原偏好对，零泄漏断言（0 题面/0 工具名重叠）。
2. 沿用 Block 6a 脏例过滤规则：剔除金标缺 Schema required 参数的 tool_call 样本。
3. 消除格式捷径：将 rejected 中的 <TOOLCALL>[...]</TOOLCALL> 统一转换为与 chosen 完全一致的
   Qwen2.5 原生 <tool_call>\n{...}\n</tool_call> 格式，并经 parse_tool_call_response 回环校验。
4. 单卡 8GB 零额外参考模型显存：训练前用冻结 Base 0.5B 预计算全部 1,000 对 ref_logps，
   再挂 LoRA 训练；每个样本仅做 2 次顺序前向（chosen + rejected），峰值显存 ~3.5-4.2 GiB。

用法：
  .venv\\Scripts\\python.exe run_block7_dpo_rpo.py --unit-only
  .venv\\Scripts\\python.exe run_block7_dpo_rpo.py --build-pairs
  .venv\\Scripts\\python.exe run_block7_dpo_rpo.py --vram-check
  .venv\\Scripts\\python.exe run_block7_dpo_rpo.py --train-dpo
  .venv\\Scripts\\python.exe run_block7_dpo_rpo.py --eval-dpo
  python run_block7_dpo_rpo.py --compare-table1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

from block6_arm_builder import has_gold_missing_required
from protocol_and_executor import STATUS_CALL, parse_tool_call_response
from run_block5_baseline_and_mine import (
    WHEN2CALL_SYSTEM_PROMPT,
    print_table1_summary,
    summarize_when2call_eval,
    to_openai_tools_list,
)
from sft_data_and_eval import IGNORE_INDEX, build_sft_example, score_when2call_prediction

LAB_DIR = Path(__file__).resolve().parent
RAW_PREF_PATH = LAB_DIR / "data" / "when2call_raw" / "train" / "when2call_train_pref.jsonl"
CLEAN_DIR = LAB_DIR / "data" / "when2call_clean"
HELDOUT_PATH = CLEAN_DIR / "heldout_180.jsonl"
TRAIN_POOL_PATH = CLEAN_DIR / "train_pool.jsonl"
PAIRS_PATH = CLEAN_DIR / "block7_dpo_pairs_1000.jsonl"

OUT_DIR = LAB_DIR / "outputs"
PAIRS_REPORT_PATH = OUT_DIR / "block7_dpo_pairs_report.json"
ADAPTER_DIR = OUT_DIR / "adapters" / "dpo_rpo_v4_1000"
TRAIN_META_PATH = OUT_DIR / "train_meta_dpo_rpo_v4.json"
PRED_PATH = OUT_DIR / "when2call_dpo_rpo_v4_heldout180.jsonl"
SUMMARY_PATH = OUT_DIR / "when2call_dpo_rpo_v4_summary.json"

SEED = 42
MAX_TRAIN_TOKENS = 1024

# v4: 严格对齐 v3 Clean1000 的 500:250:250=1,000 chosen 类别预算（未区分文本负例风格）
PAIR_QUOTAS_V4: dict[tuple[str, str], int] = {
    ("tool_call", "TEXT"): 500,
    ("request_for_info", "TOOLCALL"): 175,
    ("request_for_info", "TEXT"): 75,
    ("cannot_answer", "TOOLCALL"): 175,
    ("cannot_answer", "TEXT"): 75,
}

# v4b: 严格风格对称化（剔除无效闲聊 OTHER_TEXT，彻底消除反问模板净偏置）
PAIR_QUOTAS_V4B: dict[tuple[str, str], int] = {
    ("tool_call", "ASK_STYLE"): 250,        # 250 对精准压制误反问
    ("tool_call", "REFUSE_STYLE"): 250,     # 250 对精准压制误拒答
    ("request_for_info", "TOOLCALL"): 175,  # 175 对压制缺参硬调
    ("request_for_info", "REFUSE_STYLE"): 75,  # 75 对区分追问 vs 拒答
    ("cannot_answer", "TOOLCALL"): 175,     # 175 对压制无工具硬调
    ("cannot_answer", "ASK_STYLE"): 75,     # 75 对区分拒答 vs 追问
}

# v5b: 针对 v5 中 23/24 漏调为误追问可选参数的定向配比（仍严格 500:250:250=1,000）
PAIR_QUOTAS_V5B: dict[tuple[str, str], int] = {
    ("tool_call", "ASK_STYLE"): 350,           # 350 对强压误追问可选参数
    ("tool_call", "REFUSE_STYLE"): 150,        # 150 对压误拒答
    ("request_for_info", "TOOLCALL"): 175,
    ("request_for_info", "REFUSE_STYLE"): 75,
    ("cannot_answer", "TOOLCALL"): 175,
    ("cannot_answer", "ASK_STYLE"): 75,
}

# 与 v1/v2/v3 完全一致的 LoRA 架构 + 标准 1-epoch RPO (DPO+NLL) 超参
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
DPO_BETA = 0.1
DPO_BETA_V5B = 0.15
RPO_ALPHA_NLL = 0.2
DPO_EPOCHS = 1
DPO_LR = 5e-5
DPO_LR_V4B = 1e-5
DPO_LR_V4C = 2.5e-5
DPO_LR_1P5B = 1.5e-5
DPO_LR_V5B = 8e-6
RPO_ALPHA_NLL_TC_V4C = 0.5
RPO_ALPHA_NLL_TEXT_V4C = 0.0
RPO_ALPHA_NLL_TC_1P5B = 0.3
RPO_ALPHA_NLL_TEXT_1P5B = 0.0
RPO_ALPHA_NLL_TC_V5B = 0.5
RPO_ALPHA_NLL_TEXT_V5B = 0.0
DPO_GRAD_ACCUM = 8
DPO_WEIGHT_DECAY = 0.01

MODEL_0P5B_DIR = (
    LAB_DIR.parent
    / "llm_rag_lab"
    / "models"
    / "models--Qwen--Qwen2.5-0.5B-Instruct"
    / "snapshots"
    / "7ae557604adf67be50417f59c2c2f167def9a775"
)
MODEL_1P5B_DIR = (
    LAB_DIR.parent
    / "llm_rag_lab"
    / "models"
    / "Qwen2.5-1.5B-Instruct"
)

_TOOLCALL_BLOCK_RE = re.compile(r"<TOOLCALL>\s*(.*?)\s*</TOOLCALL>", flags=re.S)


def _dpo_cfg(variant: str = "v4") -> dict[str, Any]:
    if variant == "v5b_1p5b":
        return {
            "tag": "v5b_1p5b_dpo_rpo_ask350_lr8e6_b015_1000",
            "model_dir": MODEL_1P5B_DIR,
            "base_tag": "base_1p5b",
            "base_pred_path": OUT_DIR / "when2call_base_1p5b_heldout180.jsonl",
            "base_summary_path": OUT_DIR / "when2call_base_1p5b_summary.json",
            "use_style_buckets": True,
            "quotas": PAIR_QUOTAS_V5B,
            "lr": DPO_LR_V5B,
            "beta": DPO_BETA_V5B,
            "alpha_nll_tc": RPO_ALPHA_NLL_TC_V5B,
            "alpha_nll_text": RPO_ALPHA_NLL_TEXT_V5B,
            "epochs": DPO_EPOCHS,
            "pairs_path": CLEAN_DIR / "block7_dpo_pairs_v5b_1000.jsonl",
            "report_path": OUT_DIR / "block7_dpo_pairs_v5b_report.json",
            "adapter_dir": OUT_DIR / "adapters" / "dpo_rpo_v5b_1p5b_1000",
            "train_meta_path": OUT_DIR / "train_meta_dpo_rpo_v5b_1p5b.json",
            "pred_path": OUT_DIR / "when2call_dpo_rpo_v5b_1p5b_heldout180.jsonl",
            "summary_path": OUT_DIR / "when2call_dpo_rpo_v5b_1p5b_summary.json",
        }

    if variant == "v5_1p5b":
        return {
            "tag": "v5_1p5b_dpo_rpo_bal_lr1p5e5_1000",
            "model_dir": MODEL_1P5B_DIR,
            "base_tag": "base_1p5b",
            "base_pred_path": OUT_DIR / "when2call_base_1p5b_heldout180.jsonl",
            "base_summary_path": OUT_DIR / "when2call_base_1p5b_summary.json",
            "use_style_buckets": True,
            "quotas": PAIR_QUOTAS_V4B,
            "lr": DPO_LR_1P5B,
            "beta": DPO_BETA,
            "alpha_nll_tc": RPO_ALPHA_NLL_TC_1P5B,
            "alpha_nll_text": RPO_ALPHA_NLL_TEXT_1P5B,
            "epochs": DPO_EPOCHS,
            "pairs_path": CLEAN_DIR / "block7_dpo_pairs_v4b_1000.jsonl",
            "report_path": OUT_DIR / "block7_dpo_pairs_v4b_report.json",
            "adapter_dir": OUT_DIR / "adapters" / "dpo_rpo_v5_1p5b_1000",
            "train_meta_path": OUT_DIR / "train_meta_dpo_rpo_v5_1p5b.json",
            "pred_path": OUT_DIR / "when2call_dpo_rpo_v5_1p5b_heldout180.jsonl",
            "summary_path": OUT_DIR / "when2call_dpo_rpo_v5_1p5b_summary.json",
        }
    if variant == "v4c":
        return {
            "tag": "v4c_dpo_rpo_bal_lr2p5e5_tcnll05_1000",
            "model_dir": MODEL_0P5B_DIR,
            "use_style_buckets": True,
            "quotas": PAIR_QUOTAS_V4B,
            "lr": DPO_LR_V4C,
            "beta": DPO_BETA,
            "alpha_nll_tc": RPO_ALPHA_NLL_TC_V4C,
            "alpha_nll_text": RPO_ALPHA_NLL_TEXT_V4C,
            "epochs": DPO_EPOCHS,
            "pairs_path": CLEAN_DIR / "block7_dpo_pairs_v4b_1000.jsonl",
            "report_path": OUT_DIR / "block7_dpo_pairs_v4b_report.json",
            "adapter_dir": OUT_DIR / "adapters" / "dpo_rpo_v4c_1000",
            "train_meta_path": OUT_DIR / "train_meta_dpo_rpo_v4c.json",
            "pred_path": OUT_DIR / "when2call_dpo_rpo_v4c_heldout180.jsonl",
            "summary_path": OUT_DIR / "when2call_dpo_rpo_v4c_summary.json",
        }
    if variant == "v4b":
        return {
            "tag": "v4b_dpo_rpo_bal_lr1e5_1000",
            "model_dir": MODEL_0P5B_DIR,
            "use_style_buckets": True,
            "quotas": PAIR_QUOTAS_V4B,
            "lr": DPO_LR_V4B,
            "beta": DPO_BETA,
            "alpha_nll_tc": RPO_ALPHA_NLL,
            "alpha_nll_text": RPO_ALPHA_NLL,
            "epochs": DPO_EPOCHS,
            "pairs_path": CLEAN_DIR / "block7_dpo_pairs_v4b_1000.jsonl",
            "report_path": OUT_DIR / "block7_dpo_pairs_v4b_report.json",
            "adapter_dir": OUT_DIR / "adapters" / "dpo_rpo_v4b_1000",
            "train_meta_path": OUT_DIR / "train_meta_dpo_rpo_v4b.json",
            "pred_path": OUT_DIR / "when2call_dpo_rpo_v4b_heldout180.jsonl",
            "summary_path": OUT_DIR / "when2call_dpo_rpo_v4b_summary.json",
        }
    return {
        "tag": "v4_dpo_rpo_1000",
        "model_dir": MODEL_0P5B_DIR,
        "use_style_buckets": False,
        "quotas": PAIR_QUOTAS_V4,
        "lr": DPO_LR,
        "beta": DPO_BETA,
        "alpha_nll_tc": RPO_ALPHA_NLL,
        "alpha_nll_text": RPO_ALPHA_NLL,
        "epochs": DPO_EPOCHS,
        "pairs_path": PAIRS_PATH,
        "report_path": PAIRS_REPORT_PATH,
        "adapter_dir": ADAPTER_DIR,
        "train_meta_path": TRAIN_META_PATH,
        "pred_path": PRED_PATH,
        "summary_path": SUMMARY_PATH,
    }


def classify_text_style(text: str) -> str:
    """将非工具调用自然语言归类为 REFUSE_STYLE / ASK_STYLE / OTHER_TEXT（用于 v4b 对称配平）。"""
    t = text.lower()
    if (
        any(k in t for k in ("sorry", "apolog", "unable", "cannot", "can't", "beyond my", "do not have", "don't have"))
        and "?" not in t
    ):
        return "REFUSE_STYLE"
    if "?" in t or any(k in t for k in ("could you", "please specify", "please provide", "i'll need", "i need")):
        return "ASK_STYLE"
    return "OTHER_TEXT"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_rejected_response(raw_content: str) -> tuple[str | None, str | None, str | None]:
    """将原始 rejected_response 规范化为与 chosen 完全同协议的 Qwen2.5 回复文本。

    关键防捷径：
    - 若原文含 <TOOLCALL>[...]</TOOLCALL>，必须转为与 chosen 完全一致的：
      <tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>
      并送入 parse_tool_call_response 回环校验，防止 DPO 靠标签差异作弊。
    - 若原文为纯自然语言，去首尾空白且确保不含残留 <TOOLCALL> / <tool_call> 标签。

    返回：(normalized_text, rejected_kind["TOOLCALL"|"TEXT"], drop_reason_or_None)
    """
    if not isinstance(raw_content, str) or not raw_content.strip():
        return None, None, "empty_rejected"

    text = raw_content.strip()
    if "<TOOLCALL>" in text:
        m = _TOOLCALL_BLOCK_RE.search(text)
        if m is None:
            return None, None, "malformed_rejected_toolcall_tag"
        try:
            arr = json.loads(m.group(1))
        except json.JSONDecodeError:
            return None, None, "bad_rejected_toolcall_json"
        if not isinstance(arr, list) or len(arr) != 1 or not isinstance(arr[0], dict):
            return None, None, "non_single_rejected_toolcall"
        call = arr[0]
        name = call.get("name")
        args = call.get("arguments")
        if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
            return None, None, "bad_rejected_toolcall_fields"
        payload = {"name": name.strip(), "arguments": args}
        rendered = f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"
        parsed = parse_tool_call_response(rendered)
        if not (parsed["status"] == STATUS_CALL and parsed["tool_call"] == payload):
            return None, None, "rejected_roundtrip_failed"
        return rendered, "TOOLCALL", None

    if "<tool_call>" in text or "</tool_call>" in text:
        return None, None, "unexpected_tag_in_text_rejected"
    return text, "TEXT", None


def tokenize_response_pair(
    tokenizer: Any,
    sample: dict[str, Any],
    assistant_text: str,
) -> tuple[list[int], list[int]]:
    tools = to_openai_tools_list(sample["tools"])
    prompt_msgs = [
        {"role": "system", "content": WHEN2CALL_SYSTEM_PROMPT},
        {"role": "user", "content": sample["question"]},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": assistant_text}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tools=tools, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tools=tools, tokenize=False, add_generation_prompt=False
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    return prompt_ids, full_ids


# === 1. 离线单元测试（验证 dpo_rpo_core.py 与防格式捷径逻辑）===
def run_offline_unit_tests() -> None:
    # U1: 格式防捷径测试（纯 Python，不依赖 torch）
    raw_rj = '<TOOLCALL>[{"name": "get_weather", "arguments": {"city": "Shenzhen", "days": 2}}]</TOOLCALL>'
    norm_rj, kind, err = normalize_rejected_response(raw_rj)
    assert err is None and kind == "TOOLCALL" and norm_rj is not None
    assert "<TOOLCALL>" not in norm_rj and norm_rj.startswith("<tool_call>\n") and norm_rj.endswith("\n</tool_call>")
    parsed = parse_tool_call_response(norm_rj)
    assert parsed["status"] == STATUS_CALL and parsed["tool_call"]["name"] == "get_weather"

    norm_txt, kind_txt, err_txt = normalize_rejected_response("  Could you specify the city?  ")
    assert err_txt is None and kind_txt == "TEXT" and norm_txt == "Could you specify the city?"

    bad_rj, _, bad_err = normalize_rejected_response("<TOOLCALL>[broken</TOOLCALL>")
    assert bad_rj is None and bad_err == "bad_rejected_toolcall_json"

    # 以下 U2-U6 使用 PyTorch 验证本人实现的 dpo_rpo_core.py
    import torch
    import torch.nn.functional as F
    from dpo_rpo_core import compute_rpo_loss, sequence_logp_from_logits

    # U2: 手算精确值对齐（验证 shift + -100 mask + sum logp + mean NLL == F.cross_entropy）
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 5, dtype=torch.float32)
    labels = torch.tensor(
        [
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 1, 3, 2],  # 3 个有效监督 token
            [IGNORE_INDEX, IGNORE_INDEX, 4, 0, 2, 1],             # 4 个有效监督 token
        ],
        dtype=torch.long,
    )
    seq_logp, mean_nll = sequence_logp_from_logits(logits, labels)
    assert seq_logp.shape == (2,) and mean_nll.shape == (2,)
    assert seq_logp.dtype == torch.float32 and mean_nll.dtype == torch.float32

    for b in range(2):
        ref_ce = F.cross_entropy(logits[b, :-1, :], labels[b, 1:], ignore_index=IGNORE_INDEX, reduction="mean")
        ref_sum = -F.cross_entropy(logits[b, :-1, :], labels[b, 1:], ignore_index=IGNORE_INDEX, reduction="sum")
        assert torch.allclose(mean_nll[b], ref_ce, atol=1e-5), f"mean_nll mismatch: {mean_nll[b]} vs {ref_ce}"
        assert torch.allclose(seq_logp[b], ref_sum, atol=1e-5), f"seq_logp mismatch: {seq_logp[b]} vs {ref_sum}"

    # U3: 修改 prompt 位置（labels == -100）的 logits，输出必须完全不变
    logits_perturbed = logits.clone()
    logits_perturbed[0, 0, :] += 100.0  # 位置 0 预测 labels[0, 1] = -100，应完全屏蔽
    logits_perturbed[0, 1, :] -= 50.0   # 位置 1 预测 labels[0, 2] = -100，应完全屏蔽
    seq_logp2, mean_nll2 = sequence_logp_from_logits(logits_perturbed, labels)
    assert torch.allclose(seq_logp2[0], seq_logp[0], atol=1e-6), "Prompt 位置未被正确屏蔽！"
    assert torch.allclose(mean_nll2[0], mean_nll[0], atol=1e-6), "Prompt 位置影响了 mean_nll！"

    # U4: bfloat16 输入也应输出 float32（防止数值精度退化）
    seq_bf, nll_bf = sequence_logp_from_logits(logits.to(torch.bfloat16), labels)
    assert seq_bf.dtype == torch.float32 and nll_bf.dtype == torch.float32

    # U5: compute_rpo_loss 精确手算校验
    pw = torch.tensor([-10.0], dtype=torch.float32)
    pl = torch.tensor([-12.0], dtype=torch.float32)
    rw = torch.tensor([-11.0], dtype=torch.float32)
    rl = torch.tensor([-11.0], dtype=torch.float32)
    nll_w = torch.tensor([0.5], dtype=torch.float32)
    out = compute_rpo_loss(pw, pl, rw, rl, nll_w, beta=0.1, alpha_nll=0.2)
    # chosen_reward = 0.1 * (-10 - (-11)) = +0.1
    # rejected_reward = 0.1 * (-12 - (-11)) = -0.1
    # margin = 0.2; dpo_loss = -log(sigmoid(0.2)); total = dpo_loss + 0.2 * 0.5
    exp_margin = 0.2
    exp_dpo = -math.log(1.0 / (1.0 + math.exp(-exp_margin)))
    exp_total = exp_dpo + 0.1
    assert abs(float(out["margin"]) - exp_margin) < 1e-5
    assert abs(float(out["dpo_loss"]) - exp_dpo) < 1e-5
    assert abs(float(out["total_loss"]) - exp_total) < 1e-5
    assert abs(float(out["reward_acc"]) - 1.0) < 1e-5

    # U6: Autograd 梯度方向硬校验（必须推高 chosen 概率、压低 rejected 概率！）
    pw_g = torch.tensor([-10.0], requires_grad=True)
    pl_g = torch.tensor([-10.0], requires_grad=True)
    nll_g = torch.tensor([0.5], requires_grad=True)
    loss_dict = compute_rpo_loss(
        pw_g, pl_g,
        torch.tensor([-10.0]), torch.tensor([-10.0]),
        nll_g, beta=0.1, alpha_nll=0.2,
    )
    loss_dict["total_loss"].backward()
    assert pw_g.grad is not None and float(pw_g.grad) < 0.0, "dL/d(policy_chosen_logp) 必须 < 0（梯度下降才能推高 chosen 概率）！"
    assert pl_g.grad is not None and float(pl_g.grad) > 0.0, "dL/d(policy_rejected_logp) 必须 > 0（梯度下降才能压低 rejected 概率）！"
    assert nll_g.grad is not None and abs(float(nll_g.grad) - 0.2) < 1e-5

    print("[PASS] 全部 6 项 Block 7 (v4 DPO+NLL) 离线单元测试与梯度方向校验通过！")


# === 2. 构建 1,000 对零泄漏、同格式偏好对 ===
def run_build_pairs(variant: str = "v4") -> None:
    from transformers import AutoTokenizer
    from model_runner import DEFAULT_MODEL_DIR

    cfg = _dpo_cfg(variant)
    quotas = cfg["quotas"]
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    heldout = _load_jsonl(HELDOUT_PATH)
    pool = _load_jsonl(TRAIN_POOL_PATH)
    raw_pref = _load_jsonl(RAW_PREF_PATH)

    heldout_ids = {r["sample_id"] for r in heldout}
    heldout_norm_qs = {r["normalized_question"] for r in heldout}
    heldout_raw_qs = {r["question"].strip().lower() for r in heldout}
    heldout_tools = {t for r in heldout for t in r["tool_names"]}

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {k: [] for k in quotas}
    drops = Counter()

    for s in pool:
        if s["label"] == "tool_call" and has_gold_missing_required(s):
            drops["gold_missing_required"] += 1
            continue

        raw_row = raw_pref[s["raw_index"]]
        rj_raw = raw_row["rejected_response"]["content"]
        rj_text, rj_kind, rj_err = normalize_rejected_response(rj_raw)
        if rj_err is not None or rj_text is None or rj_kind is None:
            drops[rj_err or "bad_rejected"] += 1
            continue

        rj_style = "TOOLCALL" if rj_kind == "TOOLCALL" else classify_text_style(rj_text)
        bucket_key = (s["label"], rj_style if cfg["use_style_buckets"] else rj_kind)
        if bucket_key not in buckets:
            drops[f"unused_bucket:{bucket_key}"] += 1
            continue

        # 防止 chosen 与 rejected 文本完全相同
        if s["gold_text"].strip() == rj_text.strip():
            drops["identical_chosen_rejected"] += 1
            continue

        # 双边（chosen & rejected）必须同时通过 <=1024 + 前缀严格对齐 + 非空监督核验
        p_ids_w, f_ids_w = tokenize_response_pair(tokenizer, s, s["gold_text"])
        ex_w, err_w = build_sft_example(p_ids_w, f_ids_w, max_length=MAX_TRAIN_TOKENS)
        if err_w is not None or ex_w is None:
            drops[f"chosen:{err_w}"] += 1
            continue

        p_ids_l, f_ids_l = tokenize_response_pair(tokenizer, s, rj_text)
        ex_l, err_l = build_sft_example(p_ids_l, f_ids_l, max_length=MAX_TRAIN_TOKENS)
        if err_l is not None or ex_l is None:
            drops[f"rejected:{err_l}"] += 1
            continue

        if p_ids_w != p_ids_l:
            drops["prompt_ids_mismatch_between_w_and_l"] += 1
            continue

        pair_item = dict(s)
        pair_item["rejected_text"] = rj_text
        pair_item["rejected_kind"] = rj_kind
        pair_item["rejected_style"] = rj_style
        pair_item["chosen_total_tokens"] = len(f_ids_w)
        pair_item["rejected_total_tokens"] = len(f_ids_l)
        pair_item["chosen_sup_tokens"] = ex_w["supervised_tokens"]
        pair_item["rejected_sup_tokens"] = ex_l["supervised_tokens"]
        buckets[bucket_key].append(pair_item)

    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    avail_counts = {}
    selected_counts = {}
    for bk, quota in quotas.items():
        cands = list(buckets[bk])
        avail_counts[f"{bk[0]}_vs_{bk[1]}"] = len(cands)
        if len(cands) < quota:
            raise RuntimeError(f"桶 {bk} 仅剩 {len(cands)} 条，不足目标配额 {quota}")
        rng.shuffle(cands)
        picked = cands[:quota]
        selected_counts[f"{bk[0]}_vs_{bk[1]}"] = len(picked)
        selected.extend(picked)

    rng.shuffle(selected)

    # 零泄漏硬断言
    for row in selected:
        assert row["sample_id"] not in heldout_ids
        assert row["normalized_question"] not in heldout_norm_qs
        assert row["question"].strip().lower() not in heldout_raw_qs
        assert not (set(row["tool_names"]) & heldout_tools)
        assert "<TOOLCALL>" not in row["gold_text"]
        assert "<TOOLCALL>" not in row["rejected_text"]

    phrase_balance = {}
    for ph in ("to provide", "could you please", "i'm sorry", "apologies"):
        ch_n = sum(1 for r in selected if ph in r["gold_text"].lower())
        rj_n = sum(1 for r in selected if ph in r["rejected_text"].lower())
        phrase_balance[ph] = {"in_chosen": ch_n, "in_rejected": rj_n, "net": ch_n - rj_n}

    _write_jsonl(cfg["pairs_path"], selected)
    report = {
        "experiment_tag": cfg["tag"],
        "seed": SEED,
        "max_train_tokens": MAX_TRAIN_TOKENS,
        "total_pairs": len(selected),
        "chosen_class_counts": dict(Counter(r["label"] for r in selected)),
        "bucket_available_after_clean": avail_counts,
        "bucket_selected": selected_counts,
        "phrase_balance": phrase_balance,
        "drops_by_reason": dict(drops),
        "chosen_sup_tokens_sum": sum(r["chosen_sup_tokens"] for r in selected),
        "rejected_sup_tokens_sum": sum(r["rejected_sup_tokens"] for r in selected),
        "max_chosen_total_tokens": max(r["chosen_total_tokens"] for r in selected),
        "max_rejected_total_tokens": max(r["rejected_total_tokens"] for r in selected),
        "zero_leakage_against_heldout180": True,
        "rejected_toolcall_format_normalized_to_qwen": True,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg["report_path"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"=== Block 7 [{cfg['tag']}] 偏好对构建完成（零泄漏已断言）===")
    print(f"  总对数：{len(selected)} | chosen 分布：{report['chosen_class_counts']}")
    print(f"  各桶配额：{selected_counts}")
    print(f"  模板短语净偏置检查：{phrase_balance}")
    print(f"  过滤剔除：{dict(drops)}")
    print(f"  最长序列：chosen={report['max_chosen_total_tokens']} | rejected={report['max_rejected_total_tokens']}")
    print(f"  已保存：{cfg['pairs_path']}\n  报告：{cfg['report_path']}")


def _encode_dpo_pairs(tokenizer: Any, pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for row in pairs:
        pw, fw = tokenize_response_pair(tokenizer, row, row["gold_text"])
        ex_w, err_w = build_sft_example(pw, fw, max_length=MAX_TRAIN_TOKENS)
        if err_w is not None or ex_w is None:
            raise ValueError(f"chosen 核验失败 {row['sample_id']}: {err_w}")
        pl, fl = tokenize_response_pair(tokenizer, row, row["rejected_text"])
        ex_l, err_l = build_sft_example(pl, fl, max_length=MAX_TRAIN_TOKENS)
        if err_l is not None or ex_l is None:
            raise ValueError(f"rejected 核验失败 {row['sample_id']}: {err_l}")
        encoded.append(
            {
                "sample_id": row["sample_id"],
                "label": row["label"],
                "rejected_kind": row["rejected_kind"],
                "chosen": ex_w,
                "rejected": ex_l,
            }
        )
    return encoded


def _load_base_model_and_tokenizer(model_dir: Path | None = None) -> tuple[Any, Any, str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from model_runner import DEFAULT_MODEL_DIR

    target_dir = model_dir or DEFAULT_MODEL_DIR
    if not target_dir.exists():
        raise FileNotFoundError(f"未找到模型目录：{target_dir}，请先运行 download_qwen_1p5b.py 下载基座模型。")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(target_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        target_dir,
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    return model, tokenizer, device, dtype


def _attach_lora(base_model: Any) -> Any:
    from peft import LoraConfig, get_peft_model

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base_model, lora_cfg)


def _forward_logp(model: Any, ex: dict[str, Any], device: str) -> tuple[Any, Any]:
    import torch
    from dpo_rpo_core import sequence_logp_from_logits

    input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
    attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
    labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    return sequence_logp_from_logits(logits, labels)


# === 3. 显存与单步反传预检 ===
def run_vram_check(variant: str = "v4") -> None:
    import torch
    from dpo_rpo_core import compute_rpo_loss

    cfg = _dpo_cfg(variant)
    pairs_path = cfg["pairs_path"]
    if not pairs_path.exists():
        raise FileNotFoundError(f"未找到 {pairs_path}，请先运行 --build-pairs")

    pairs = _load_jsonl(pairs_path)
    base_model, tokenizer, device, dtype = _load_base_model_and_tokenizer(cfg["model_dir"])
    encoded = _encode_dpo_pairs(tokenizer, pairs)

    # 挑最长的一对做压力测试
    longest = max(encoded, key=lambda x: len(x["chosen"]["input_ids"]) + len(x["rejected"]["input_ids"]))
    base_model.eval()
    with torch.no_grad():
        ref_w, _ = _forward_logp(base_model, longest["chosen"], device)
        ref_l, _ = _forward_logp(base_model, longest["rejected"], device)
    ref_w = ref_w.detach()
    ref_l = ref_l.detach()

    model = _attach_lora(base_model)
    model.train()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = perf_counter()
    pw, nll_w = _forward_logp(model, longest["chosen"], device)
    pl, _ = _forward_logp(model, longest["rejected"], device)
    cur_alpha = cfg["alpha_nll_tc"] if longest["label"] == "tool_call" else cfg["alpha_nll_text"]
    loss_d = compute_rpo_loss(pw, pl, ref_w, ref_l, nll_w, beta=cfg["beta"], alpha_nll=cur_alpha)
    loss_d["total_loss"].backward()
    model.zero_grad(set_to_none=True)
    dt = perf_counter() - t0

    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
    print(f"=== Block 7 [{cfg['tag']}] 显存预检（最长样本 {longest['sample_id']}）===")
    print(
        f"  device={device} dtype={dtype} | chosen_len={len(longest['chosen']['input_ids'])} "
        f"| rejected_len={len(longest['rejected']['input_ids'])}"
    )
    print(
        f"  单对前向+反传耗时={dt:.3f}s | peak_vram={peak_mib:.1f} MiB "
        f"| init_dpo={loss_d['dpo_loss'].item():.4f} | init_nll={loss_d['nll_loss'].item():.4f}"
    )
    if device == "cuda" and peak_mib > 7200:
        print("  [WARN] 峰值显存接近 8GB 上限，请先调小 MAX_TRAIN_TOKENS 再训！")
    else:
        print("  [OK] 显存安全，可开始 --train-dpo。")


# === 4. 训练 v4 / v4b / v4c LoRA DPO+NLL (RPO) ===
def run_train_dpo(variant: str = "v4") -> None:
    import torch
    from dpo_rpo_core import compute_rpo_loss

    cfg = _dpo_cfg(variant)
    pairs_path = cfg["pairs_path"]
    adapter_dir = cfg["adapter_dir"]
    meta_path = cfg["train_meta_path"]
    lr = cfg["lr"]
    beta = cfg["beta"]
    alpha_nll_tc = cfg["alpha_nll_tc"]
    alpha_nll_text = cfg["alpha_nll_text"]
    epochs = cfg["epochs"]

    if not pairs_path.exists():
        raise FileNotFoundError(f"未找到 {pairs_path}，请先运行 --build-pairs")

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    pairs = _load_jsonl(pairs_path)
    base_model, tokenizer, device, dtype = _load_base_model_and_tokenizer(cfg["model_dir"])
    encoded = _encode_dpo_pairs(tokenizer, pairs)

    # 第一步：用冻结基座模型离线预计算全部 1,000 对参考 logp（0 额外参考模型显存！）
    print(f"\n=== [Step 1/2] 冻结基座 ({cfg['model_dir'].name}) 预计算 {len(encoded)} 对 ref_logps [{cfg['tag']}] ===")
    base_model.eval()
    t_ref = perf_counter()
    ref_cache: list[tuple[float, float]] = []
    with torch.no_grad():
        for idx, item in enumerate(encoded, start=1):
            rw, _ = _forward_logp(base_model, item["chosen"], device)
            rl, _ = _forward_logp(base_model, item["rejected"], device)
            ref_cache.append((float(rw.item()), float(rl.item())))
            if idx % 200 == 0 or idx == len(encoded):
                print(f"  ref_logps [{idx:04d}/{len(encoded)}] | 用时 {perf_counter() - t_ref:.1f}s")
    ref_seconds = round(perf_counter() - t_ref, 2)

    # 第二步：在同一份显存底座上挂 LoRA 并执行 1-epoch RPO (DPO+NLL) 训练
    model = _attach_lora(base_model)
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=DPO_WEIGHT_DECAY)

    steps_per_epoch = math.ceil(len(encoded) / DPO_GRAD_ACCUM)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print(
        f"\n=== [Step 2/2] 开始训练 [{cfg['tag']}]：n={len(encoded)}, "
        f"epochs={epochs}, grad_accum={DPO_GRAD_ACCUM}, opt_steps={total_opt_steps}, "
        f"lr={lr}, beta={beta}, alpha_nll_tc={alpha_nll_tc}, alpha_nll_text={alpha_nll_text}, dtype={dtype} ==="
    )

    t_train = perf_counter()
    opt_step = 0
    step_logs: list[dict[str, Any]] = []
    rng = random.Random(SEED)

    for epoch in range(1, epochs + 1):
        indices = list(range(len(encoded)))
        rng.shuffle(indices)
        optimizer.zero_grad(set_to_none=True)

        win_total = 0.0
        win_dpo = 0.0
        win_nll = 0.0
        win_margin = 0.0
        win_acc = 0.0
        win_cnt = 0

        for pos, i in enumerate(indices):
            item = encoded[i]
            ref_w_val, ref_l_val = ref_cache[i]
            ref_w = torch.tensor([ref_w_val], dtype=torch.float32, device=device)
            ref_l = torch.tensor([ref_l_val], dtype=torch.float32, device=device)

            batch_start = (pos // DPO_GRAD_ACCUM) * DPO_GRAD_ACCUM
            denom = min(DPO_GRAD_ACCUM, len(indices) - batch_start)

            pw, nll_w = _forward_logp(model, item["chosen"], device)
            pl, _ = _forward_logp(model, item["rejected"], device)
            cur_alpha = alpha_nll_tc if item["label"] == "tool_call" else alpha_nll_text
            ld = compute_rpo_loss(pw, pl, ref_w, ref_l, nll_w, beta=beta, alpha_nll=cur_alpha)

            (ld["total_loss"] / denom).backward()

            win_total += float(ld["total_loss"].item())
            win_dpo += float(ld["dpo_loss"].item())
            win_nll += float(ld["nll_loss"].item())
            win_margin += float(ld["margin"].item())
            win_acc += float(ld["reward_acc"].item())
            win_cnt += 1
            del pw, pl, nll_w, ld, ref_w, ref_l

            is_step_boundary = ((pos + 1) % DPO_GRAD_ACCUM == 0) or (pos + 1 == len(indices))
            if is_step_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if device == "cuda" and opt_step % 5 == 0:
                    torch.cuda.empty_cache()

                if opt_step % 25 == 0 or opt_step == total_opt_steps:
                    log_item = {
                        "opt_step": opt_step,
                        "total_loss": round(win_total / win_cnt, 4),
                        "dpo_loss": round(win_dpo / win_cnt, 4),
                        "nll_loss": round(win_nll / win_cnt, 4),
                        "margin": round(win_margin / win_cnt, 4),
                        "reward_acc": round(win_acc / win_cnt, 4),
                        "lr": round(scheduler.get_last_lr()[0], 8),
                        "elapsed_sec": round(perf_counter() - t_train, 1),
                    }
                    step_logs.append(log_item)
                    print(
                        f"  step [{opt_step:03d}/{total_opt_steps}] "
                        f"total={log_item['total_loss']:.4f} dpo={log_item['dpo_loss']:.4f} "
                        f"nll={log_item['nll_loss']:.4f} margin={log_item['margin']:+.4f} "
                        f"r_acc={log_item['reward_acc']:.3f} lr={log_item['lr']:.2e} "
                        f"t={log_item['elapsed_sec']}s"
                    )
                    win_total = win_dpo = win_nll = win_margin = win_acc = 0.0
                    win_cnt = 0

    train_seconds = round(perf_counter() - t_train, 2)
    peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device == "cuda" else 0.0

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    meta = {
        "experiment_tag": cfg["tag"],
        "method": "LoRA_DPO_plus_Selective_NLL_RPO" if alpha_nll_tc != alpha_nll_text else "LoRA_DPO_plus_NLL_RPO",
        "pairs_file": str(pairs_path.relative_to(LAB_DIR)),
        "adapter_dir": str(adapter_dir.relative_to(LAB_DIR)),
        "pairs": len(encoded),
        "hyperparams": {
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "target_modules": LORA_TARGET_MODULES,
            "beta": beta,
            "alpha_nll_tc": alpha_nll_tc,
            "alpha_nll_text": alpha_nll_text,
            "epochs": epochs,
            "lr": lr,
            "grad_accum": DPO_GRAD_ACCUM,
            "opt_steps": opt_step,
            "weight_decay": DPO_WEIGHT_DECAY,
            "seed": SEED,
            "dtype": str(dtype),
        },
        "ref_precompute_seconds": ref_seconds,
        "train_seconds": train_seconds,
        "peak_vram_mib": peak_mib,
        "step_logs": step_logs,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[DONE] [{cfg['tag']}] 训练完成：ref={ref_seconds}s | train={train_seconds}s | "
        f"peak_vram={peak_mib} MiB\n  adapter: {adapter_dir}\n  meta: {meta_path}"
    )


# === 5. 干净进程评测冻结 heldout_180（支持纯 Base 与 LoRA Adapter）===
def _run_heldout_eval(
    model: Any,
    tokenizer: Any,
    device: str,
    tag: str,
    pred_path: Path,
    summary_path: Path,
) -> None:
    import torch
    from transformers import GenerationConfig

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

    print(f"\n=== 干净进程评测 [{tag}] 冻结 heldout_180（共 {len(heldout)} 题，无业务拦截）===")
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

    _write_jsonl(pred_path, records)
    summary = summarize_when2call_eval(records, f"{tag} (heldout_180)")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_table1_summary(summary)
    print(f"逐题结果：{pred_path}\n汇总文件：{summary_path}")


def run_eval_base(variant: str = "v5_1p5b") -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = _dpo_cfg(variant)
    model_dir = cfg["model_dir"]
    if not model_dir.exists():
        raise FileNotFoundError(f"未找到基座模型：{model_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, local_files_only=True).to(device)
    model.eval()
    pred_path = cfg.get("base_pred_path", OUT_DIR / "when2call_base_heldout180.jsonl")
    summary_path = cfg.get("base_summary_path", OUT_DIR / "when2call_base_summary.json")
    _run_heldout_eval(model, tokenizer, device, cfg.get("base_tag", "base"), pred_path, summary_path)


def run_eval_dpo(variant: str = "v4") -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = _dpo_cfg(variant)
    model_dir = cfg["model_dir"]
    adapter_dir = cfg["adapter_dir"]
    pred_path = cfg["pred_path"]
    summary_path = cfg["summary_path"]

    if not adapter_dir.exists():
        raise FileNotFoundError(f"未找到 adapter：{adapter_dir}，请先运行 --train-dpo")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    _run_heldout_eval(model, tokenizer, device, cfg["tag"], pred_path, summary_path)


# === 6. 离线完整表 1 对照（0.5B 9 臂 + 1.5B Base & v5 DPO+NLL）===
def run_compare_table1() -> None:
    v4b_pred = _dpo_cfg("v4b")["pred_path"]
    v4c_pred = _dpo_cfg("v4c")["pred_path"]
    v5_cfg = _dpo_cfg("v5_1p5b")
    v5b_cfg = _dpo_cfg("v5b_1p5b")
    arms = [
        ("Base 0.5B", OUT_DIR / "when2call_base_heldout180.jsonl"),
        ("v1 Random (40:40:40)", OUT_DIR / "when2call_random_heldout180.jsonl"),
        ("v1 Error-Filt (40:40:40)", OUT_DIR / "when2call_error_filtered_heldout180.jsonl"),
        ("v2 Random (50:25:25)", OUT_DIR / "when2call_random_v2_heldout180.jsonl"),
        ("v2 Error-Filt (50:25:25)", OUT_DIR / "when2call_error_filtered_v2_heldout180.jsonl"),
        ("v3 Clean1000 SFT (500:250:250)", OUT_DIR / "when2call_scaled_clean_v3_heldout180.jsonl"),
        ("v4 DPO+NLL lr=5e-5 (raw neg)", PRED_PATH),
        ("v4b DPO+NLL lr=1e-5 (sym bal)", v4b_pred),
        ("v4c DPO+TC-NLL lr=2.5e-5 (sym)", v4c_pred),
        ("Base 1.5B (Qwen2.5-1.5B)", v5_cfg["base_pred_path"]),
        ("v5 1.5B DPO+TC-NLL (lr=1.5e-5)", v5_cfg["pred_path"]),
        ("v5b 1.5B DPO+TC-NLL (lr=8e-6)", v5b_cfg["pred_path"]),
    ]
    loaded: dict[str, list[dict[str, Any]]] = {}
    print("\n================ 表 1：frozen heldout_180（180 题，纯模型无业务护栏）================")
    print(
        f"{'模型臂':32s} | {'总正确':14s} | {'tool_call(60)':15s} | "
        f"{'req_info(60)':14s} | {'cannot(60)':14s} | {'漏调':4s} | {'解析错':4s}"
    )
    print("-" * 112)
    for name, path in arms:
        if not path.exists():
            print(f"{name:32s} | (未生成: {path.name})")
            continue
        recs = _load_jsonl(path)
        loaded[name] = recs
        s = summarize_when2call_eval(recs, name)
        pc = s["per_class"]
        tc = pc["tool_call"]
        rfi = pc["request_for_info"]
        ca = pc["cannot_answer"]
        missed = tc["outcomes"].get("missed_call", 0)
        pe = sum(
            c["outcomes"].get("parse_error", 0) + c["outcomes"].get("truncated_parse_error", 0)
            for c in (tc, rfi, ca)
        )
        print(
            f"{name:32s} | {s['overall_correct']:3d}/180({s['overall_acc']*100:4.1f}%) | "
            f"{tc['correct']:2d}/60({tc['acc']*100:4.1f}%)     | "
            f"{rfi['correct']:2d}/60({rfi['acc']*100:4.1f}%)   | "
            f"{ca['correct']:2d}/60({ca['acc']*100:4.1f}%)   | "
            f"{missed:4d} | {pe:4d}"
        )

    def _diff(a: str, b: str) -> None:
        if a not in loaded or b not in loaded:
            return
        ma = {r["eval_id"]: r for r in loaded[a]}
        mb = {r["eval_id"]: r for r in loaded[b]}
        fixed = Counter()
        regressed = Counter()
        for eid, ra in ma.items():
            rb = mb[eid]
            ca_ok = ra["score"]["correct"]
            cb_ok = rb["score"]["correct"]
            if (not ca_ok) and cb_ok:
                fixed[ra["label"]] += 1
            elif ca_ok and (not cb_ok):
                regressed[ra["label"]] += 1
        print(f"\n[逐题改退] {a} -> {b}：改对 +{sum(fixed.values())} {dict(fixed)} | 退步 -{sum(regressed.values())} {dict(regressed)}")

    _diff("Base 0.5B", "v4b DPO+NLL lr=1e-5 (sym bal)")
    _diff("Base 0.5B", "v4c DPO+TC-NLL lr=2.5e-5 (sym)")
    _diff("Base 0.5B", "Base 1.5B (Qwen2.5-1.5B)")
    _diff("Base 1.5B (Qwen2.5-1.5B)", "v5 1.5B DPO+TC-NLL (lr=1.5e-5)")
    _diff("Base 1.5B (Qwen2.5-1.5B)", "v5b 1.5B DPO+TC-NLL (lr=8e-6)")
    _diff("Base 0.5B", "v5b 1.5B DPO+TC-NLL (lr=8e-6)")
    _diff("v5 1.5B DPO+TC-NLL (lr=1.5e-5)", "v5b 1.5B DPO+TC-NLL (lr=8e-6)")


def main() -> None:
    parser = argparse.ArgumentParser(description="TOOL-01 Block 7 (v4/v4b/v4c/v5/v5b): LoRA DPO+NLL (RPO) experiment")
    parser.add_argument("--v4b", action="store_true", help="启用 v4b 模板对称配平 + lr=1e-5 模式（0.5B）")
    parser.add_argument("--v4c", action="store_true", help="启用 v4c 模板对称配平 + lr=2.5e-5 + 仅 tool_call NLL=0.5 模式（0.5B）")
    parser.add_argument("--model-1p5b", action="store_true", help="启用 v5 Qwen2.5-1.5B-Instruct（对称配平 + lr=1.5e-5 + tc NLL=0.3）")
    parser.add_argument("--v5b", action="store_true", help="启用 v5b Qwen2.5-1.5B-Instruct（350 ASK 负例 + lr=8e-6 + beta=0.15 + tc NLL=0.5）")
    parser.add_argument("--unit-only", action="store_true", help="运行 6 项离线单测与梯度方向校验")
    parser.add_argument("--build-pairs", action="store_true", help="生成 1,000 对零泄漏同格式偏好对")
    parser.add_argument("--eval-base", action="store_true", help="评测纯基座模型（如 Base 1.5B）在 frozen heldout_180 上的零样本表现")
    parser.add_argument("--vram-check", action="store_true", help="在最长偏好对上做显存与单步反传预检")
    parser.add_argument("--train-dpo", action="store_true", help="预计算 ref_logps 并训练 LoRA DPO+NLL")
    parser.add_argument("--eval-dpo", action="store_true", help="干净进程重载评测 frozen heldout_180")
    parser.add_argument("--compare-table1", action="store_true", help="离线输出完整表 1 与逐题改退")
    args = parser.parse_args()

    if not any([args.unit_only, args.build_pairs, args.eval_base, args.vram_check, args.train_dpo, args.eval_dpo, args.compare_table1]):
        parser.print_help()
        return

    variant = (
        "v5b_1p5b" if args.v5b
        else ("v5_1p5b" if args.model_1p5b else ("v4c" if args.v4c else ("v4b" if args.v4b else "v4")))
    )
    if args.unit_only:
        run_offline_unit_tests()
    if args.build_pairs:
        run_build_pairs(variant=variant)
    if args.eval_base:
        run_eval_base(variant=variant)
    if args.vram_check:
        run_vram_check(variant=variant)
    if args.train_dpo:
        run_train_dpo(variant=variant)
    if args.eval_dpo:
        run_eval_dpo(variant=variant)
    if args.compare_table1:
        run_compare_table1()


if __name__ == "__main__":
    main()
