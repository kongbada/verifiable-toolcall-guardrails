"""Core DPO + NLL (RPO) Math & Log-Prob Extraction for TOOL-01 Block 7 (v4).

本人核心实现文件（共 2 个函数，约 25 行）：
1. sequence_logp_from_logits:
   对自回归 logits 与 labels 做错位（shift）对齐、屏蔽 -100 提示词位置，
   计算每个样本 assistant 回复段的对数概率总和 (seq_logp) 与平均交叉熵损失 (mean_nll)。
2. compute_rpo_loss:
   基于策略模型与冻结参考模型的对数概率差计算 DPO 损失，并叠加轻量 NLL 锚定项（RPO）。
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def sequence_logp_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从自回归输出 logits 提取 assistant 回复段的序列对数概率和与平均 NLL。

    输入：
        logits:       shape (B, T, V)，模型前向输出（训练时可能是 bfloat16）。
        labels:       shape (B, T)，提示词位置为 ignore_index (-100)，assistant 回复段为真实 token id。
        ignore_index: 屏蔽标签值，默认 -100。

    返回：
        (seq_logp, mean_nll)，均为 shape (B,) 的 float32 张量：
        - seq_logp: 每个样本所有有效 assistant token 的 log p(y_t | x, y_<t) 之和（供 DPO 使用）。
        - mean_nll: 每个样本所有有效 assistant token 的平均负对数似然（供 RPO 的 NLL 项使用，
                    数值上应与 F.cross_entropy(..., ignore_index=-100) 等价）。

    实现步骤：
    1. 错位对齐：
       - shift_logits = logits[:, :-1, :]  # 第 t 位预测第 t+1 位
       - shift_labels = labels[:, 1:]
    2. 构造有效掩码与安全索引：
       - mask = shift_labels != ignore_index
       - 注意：torch.gather 不能直接索引 -100！先构造 safe_labels = shift_labels.clamp(min=0)
         （或 torch.where(mask, shift_labels, torch.zeros_like(shift_labels))）。
    3. 数值稳定地取每个目标 token 的 log_prob：
       - 先将 shift_logits 转 float32 再做 F.log_softmax(..., dim=-1)（避免 bf16 差值精度损失）
       - 用 gather(..., dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1) 取出 token_logp
    4. 屏蔽 prompt 位置并汇总：
       - token_logp = token_logp * mask.to(token_logp.dtype)
       - seq_logp = token_logp.sum(dim=-1)
       - valid_counts = mask.sum(dim=-1).clamp(min=1).to(token_logp.dtype)
       - mean_nll = -seq_logp / valid_counts
    5. 返回 (seq_logp, mean_nll)。
    """
    # 先按 mask 只抽取有效 assistant token（~35 个）再转 float32 做 log_softmax，
    # 避免对 ~960 个无用 prompt token 分配 600MB+ 的 fp32 词表缓存（数学上与全序列后乘 mask 完全等价）。
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != ignore_index

    valid_logits = shift_logits[mask]
    valid_labels = shift_labels[mask]
    valid_log_probs = F.log_softmax(valid_logits.float(), dim=-1)
    valid_token_logp = valid_log_probs.gather(dim=-1, index=valid_labels.unsqueeze(-1)).squeeze(-1)

    token_logp = torch.zeros(shift_labels.shape, dtype=valid_token_logp.dtype, device=shift_logits.device)
    token_logp[mask] = valid_token_logp
    seq_logp = token_logp.sum(dim=-1)
    valid_counts = mask.sum(dim=-1).clamp(min=1).to(token_logp.dtype)
    mean_nll = -seq_logp / valid_counts
    return seq_logp, mean_nll


def compute_rpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    chosen_nll: torch.Tensor,
    beta: float = 0.1,
    alpha_nll: float = 0.2,
) -> dict[str, torch.Tensor]:
    """计算 RPO（DPO + 轻量 NLL）总损失与诊断指标。

    输入（均为 shape (B,) 或标量 float32 张量）：
        policy_chosen_logp:   当前策略模型对 chosen 回复的序列对数概率和 log pi_theta(y_w | x)
        policy_rejected_logp: 当前策略模型对 rejected 回复的序列对数概率和 log pi_theta(y_l | x)
        ref_chosen_logp:      冻结参考模型对 chosen 回复的序列对数概率和 log pi_ref(y_w | x)
        ref_rejected_logp:    冻结参考模型对 rejected 回复的序列对数概率和 log pi_ref(y_l | x)
        chosen_nll:           当前策略模型对 chosen 回复的平均负对数似然 L_NLL(y_w | x)
        beta:                 KL 约束强度（默认 0.1）
        alpha_nll:            chosen NLL 锚定权重（默认 0.2）

    计算公式：
        1. chosen_reward   = beta * (policy_chosen_logp - ref_chosen_logp)
        2. rejected_reward = beta * (policy_rejected_logp - ref_rejected_logp)
        3. margin          = chosen_reward - rejected_reward
        4. dpo_loss        = -F.logsigmoid(margin).mean()
        5. nll_loss        = chosen_nll.mean()
        6. total_loss      = dpo_loss + alpha_nll * nll_loss
        7. reward_acc      = (margin > 0).float().mean()

    返回字典（固定 5 个键）：
        {
            "total_loss": total_loss,
            "dpo_loss": dpo_loss,
            "nll_loss": nll_loss,
            "margin": margin.mean(),
            "reward_acc": reward_acc,
        }
    """
    # TODO(本人实现): 实现 RPO (DPO + NLL) 损失与 margin/reward_acc 诊断返回
    chosen_reward = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_reward = beta * (policy_rejected_logp - ref_rejected_logp)
    margin = chosen_reward - rejected_reward
    dpo_loss = -F.logsigmoid(margin).mean()
    nll_loss = chosen_nll.mean()
    total_loss = dpo_loss + alpha_nll * nll_loss
    reward_acc = (margin > 0).float().mean()
    return {
        "total_loss": total_loss,
        "dpo_loss": dpo_loss,
        "nll_loss": nll_loss,
        "margin": margin.mean(),
        "reward_acc": reward_acc,
    }
