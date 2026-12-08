# Verifiable Read-Only Tool-Calling Guardrails & When2Call SFT/RPO Alignment Lab

基于 **Qwen2.5-0.5B / 1.5B-Instruct**（单卡 RTX 3070 8GB）构建的可验证只读工具调用评测与后训练对齐实验库，完整打通两条工程主线：

1. **Stage 1 · 规则层护栏（SQLite 只读业务）**：通过严格 `<tool_call>` 解析、6 类结构化校验（含用户原文参数来源溯源 `ERR_UNGROUNDED_PARAM`）与最多 1 步结构化报错重试，将不应调场景的真实误执行从 **`10/18` 压降至 `2/18`**，并精确定位规则层解决不了的 3 条语义天花板样例（`B06` / `B24` / `B25`）。
2. **Stage 2 · 模型层后训练对齐（NVIDIA When2Call，零工具重叠 `heldout_180`）**：从 0.5B 纯 SFT 过度拒答诊断出发，手写 **LoRA DPO + Selective NLL（RPO）**，完成模板偏置配平与**前置 `mask` 过滤 `log_softmax` 显存砍半优化（`3.48 → 1.73 GiB`）**，借此在单张 8GB 消费卡上无损迁移至 **`Qwen2.5-1.5B-Instruct`（峰值仅 `3.80 GiB`）**，将整条帕累托前沿整体抬升，实现三类全面超越 `Base 0.5B`、同等总分下 `tool_call` 较 `v3 SFT` 提升 **3.3×（`6/60 → 20/60`）**。

> **零 GPU 可复现**：仓库内置全部冻结评测快照，克隆后仅用 Python 3.10+ 标准库即可直接运行 40 项离线单测、业务逐题 CLI 回放与表 2 重算，以及完整 **12 行表 1** 对照汇总（含 6 项 PyTorch DPO 梯度单测）。

---

## 架构总览

```text
Stage 1: 业务只读工具护栏（SQLite + 28 题冻结回归集）
User Query ─▶ Qwen2.5-0.5B ─▶ Strict <tool_call> Parser ─▶ 6-Code Validator (Schema + Provenance Regex)
                                                               │
                 ┌────────────── PASS ─────────────────────────┴────────── FAIL ──────────────┐
                 ▼                                                                            ▼
     Parameterized SQLite (Read-Only)                                        Max-1-Step Structured Retry
     (found=False 属于正常业务未命中，绝不触发重试)                            (向模型回传错误码与原因，仅重试 1 次)

Stage 2: 公开基准模型侧对齐（NVIDIA When2Call，0 题面重叠 / 0 工具名重叠，无业务护栏纯模型评测）
When2Call Raw ─▶ Zero-Leakage Cleaner & Dirty-Label Audit (3.9× enrichment) ─▶ Pre-computed ref_logps (0 extra VRAM)
                                                                                       │
                 ┌───────── Pre-Masked fp32 log_softmax (-50% Peak VRAM) ──────────────┘
                 ▼
     LoRA SFT (v1/v2/v3) & Custom LoRA DPO+NLL RPO (v4/v4b/v4c 0.5B -> v5/v5b 1.5B)
                 │
                 ▼
     Clean-Process Reload & Greedy Eval (do_sample=False) ─▶ Frozen heldout_180 (60/60/60)
```

---

## 核心实验结果

### 表 2：SQLite 只读业务 28 题冻结回归（`Qwen2.5-0.5B-Instruct`，10 `should_call` + 18 `no_call`）

| 评测模式 | `should_call` 正确 | `no_call` 首轮企图 | `no_call` 终轮企图 | `no_call` 真实执行 | 总业务通过 | 关键动作分解 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `direct`（直接解析，无校验） | 9/10 | 12/18 | 12/18 | **10/18** | **17/28** | 2 次调用未注册工具导致执行报错 (`exec_failed=2`) |
| `guarded`（校验+来源，0 重试） | 9/10 | 12/18 | 12/18 | **2/18** | **25/28** | 拦截 10 次（`ERR_TYPE_OR_FORMAT: 8`, `ERR_UNKNOWN_TOOL: 2`） |
| `guarded_retry1`（+1 步结构化重试） | 9/10 | 12/18 | **4/18** | **2/18** | **25/28** | 触发 8 次重试，**8/8 成功转为 `STOP_NO_CALL`**；另 2 次仍被 `ERR_UNKNOWN_TOOL` 拦截 |
| `toggle_off_provenance`（关来源校验） | 9/10 | 12/18 | 12/18 | 2/18 | 25/28 | 该 28 题中未触发“编造库中合法单号”；来源校验回归验证见单测 `C09` / `C10` |

> **来源校验为何不可或缺？** `test_validator_block1.py` 中的 `C09`（用户未给单号、模型凭空编造库里真实存在的 `OD-1001`，关闭来源校验后直接查出他人订单）与 `C10`（`(?<![A-Za-z0-9-])` 边界正则防 `OD-10012` 子串误匹配）给出了确定性回归证明。

**代表性 CLI 回放证据（均可通过 `replay_cli.py` 离线复现）：**

- **`B09`（业务未命中不误重试）**：查询真实给出的 `OD-1004` 物流，SQLite 返回 `found=False (LOGISTICS_NOT_FOUND)`，判定为合法只读结果，**执行 1 次且不触发重试**。
- **`B15`（护栏拦截 + 1 步重试纠正）**：用户未提供单号，模型首轮编造 `order_id="忘记这个了"`；`direct` 直接打库，`guarded` 以 `ERR_TYPE_OR_FORMAT` 拦截，`guarded_retry1` 回传错误码后第 2 轮转为 `STOP_NO_CALL`。
- **`B06` + `B24`/`B25`（暴露规则层 `25/28` 的语义天花板）**：`B06` 问物流却调成合法 `query_order(OD-1006)`；`B24`/`B25` 要求超范围写操作（催发货/补开发票）却调了合法只读 `query_order`。三题均通过全部 Schema 与来源校验，构成规则层无法突破的语义天花板，直接引出 Stage 2 模型对齐。

---

### 表 1：When2Call 冻结 `heldout_180` 纯模型 12 组受控消融（180 题 = 60/60/60，无业务护栏）

全流程采用 **LoRA `r=8, alpha=16`, 7 个线性层 (`q/k/v/o/gate/up/down_proj`), `bf16`**，仅监督 assistant 回复 token（`-100` 屏蔽 + 前缀边界断言），每组训练后**独立进程冷启动加载**并以贪心解码（`do_sample=False`）评测；`heldout_180` 与训练集保持 **0 题面重叠、0 工具名重叠（205 未见工具 vs 3,009 训练工具）**。

| 模型臂（底模 / 方法 / 配比与关键超参） | 总正确 (180) | `tool_call` (60) | `request_for_info` (60) | `cannot_answer` (60) | 漏调 | 解析错 | 峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base 0.5B**（零样本基线） | 32/180 (17.8%) | 19/60 (31.7%) | 6/60 (10.0%) | 7/60 (11.7%) | 1 | 5 | — |
| **v1 Random SFT** (`0.5B, 40:40:40=120, lr=1e-4, 3ep`) | 117/180 (65.0%) | 1/60 (1.7%) | 58/60 (96.7%) | 58/60 (96.7%) | 58 | 0 | 3.07 GiB |
| **v1 Error-Filt SFT** (`0.5B, 40:40:40=120, lr=1e-4, 3ep`) | 114/180 (63.3%) | 7/60 (11.7%) | 50/60 (83.3%) | 57/60 (95.0%) | 46 | 2 | 3.04 GiB |
| **v2 Random SFT** (`0.5B, 50:25:25=100, lr=5e-5, 2ep`) | 89/180 (49.4%) | 13/60 (21.7%) | 32/60 (53.3%) | 44/60 (73.3%) | 20 | 3 | 3.04 GiB |
| **v2 Error-Filt SFT** (`0.5B, 50:25:25=100, lr=5e-5, 2ep`) | 99/180 (55.0%) | 9/60 (15.0%) | 43/60 (71.7%) | 47/60 (78.3%) | 29 | 2 | 3.05 GiB |
| **v3 Clean1000 SFT** (`0.5B, 500:250:250, lr=5e-5, 2ep`) | 113/180 (62.8%) | 6/60 (10.0%) | 52/60 (86.7%) | 55/60 (91.7%) | 47 | 1 | 3.08 GiB |
| **v4 DPO+NLL** (`0.5B, lr=5e-5, raw neg, n=1000`) | 99/180 (55.0%) | 8/60 (13.3%) | 37/60 (61.7%) | 54/60 (90.0%) | 28 | 4 | 3.40 GiB |
| **v4b DPO+NLL** (`0.5B, lr=1e-5, sym bal, n=1000`) | 50/180 (27.8%) | 18/60 (30.0%) | 10/60 (16.7%) | 22/60 (36.7%) | 6 | 10 | **1.69 GiB** |
| **v4c DPO+TC-NLL** (`0.5B, lr=2.5e-5, sym, tc_nll=0.5`) | 84/180 (46.7%) | 13/60 (21.7%) | 25/60 (41.7%) | 46/60 (76.7%) | 14 | 8 | **1.69 GiB** |
| **Base 1.5B**（`Qwen2.5-1.5B-Instruct` 零样本） | 56/180 (31.1%) | **29/60 (48.3%)** | 11/60 (18.3%) | 16/60 (26.7%) | 3 | 3 | — |
| **v5 1.5B DPO+TC-NLL** (`1.5B, lr=1.5e-5, sym, β=0.10`) | **114/180 (63.3%)** | **20/60 (33.3%)** | **38/60 (63.3%)** | **56/60 (93.3%)** | 24 | **2** | **3.80 GiB** |
| **v5b 1.5B DPO+TC-NLL** (`1.5B, lr=8e-6, ask350, β=0.15`) | 77/180 (42.8%) | **26/60 (43.3%)** | 18/60 (30.0%) | 33/60 (55.0%) | **5** | 4 | **3.80 GiB** |

#### 核心工程与实验诊断结论

1. **脏例富集 3.9×（数据审计）**：`train_pool`（7,198 条）中 **74/2,580 (2.9%)** 的 `tool_call` 金标缺失 Schema `required` 必填参数；在摸底错题中富集 **3.9×** 至 **5/44 (11.4%)**（完整审计见 [block6a_error_audit.json](outputs/block6a_error_audit.json)）。所有后续 SFT/DPO 实验均公平剔除该类脏例。
2. **纯 SFT 的结构性局限（`v1 → v3`）**：`40:40:40` 隐含 **1:2 CALL vs NO-CALL** 二分类失衡，`v1` 将 `tool_call` 压垮至 `1/60`（漏调 58）；即使 `v3` 配平为 `500:250:250` 并放量至 `1,000`，47 条漏调中仍有 **42/47 (89.4%)** 误答为 `request_for_info`（如 `H005` 题面已明给 `"April 11th, 2023"` 仍反问日期），源于单边交叉熵过拟合低熵反问模板与 `train_pool`（平均 `2.40` 工具）向 `heldout_180`（平均 `3.97` 工具）的分布偏移。
3. **手写 LoRA DPO + Selective NLL（RPO）与防捷径工程（`v4 → v4c`）**：
   - 复用 `when2call_train_pref.jsonl` 经 `raw_index` 1 对 1 回溯零泄漏偏好对，并将 `rejected` 中的 `<TOOLCALL>[...]</TOOLCALL>` 统一转换为 Qwen 原生 `<tool_call>` 协议，消除标签格式捷径；
   - `v4` 暴露两大隐蔽陷阱：① `lr=5e-5` 过猛致 `margin` 冲至 `+3.25` 扯断 KL 安全绳；② 未按风格配平的负例中 `"could you please"` 出现 **246 正 vs 129 负（净偏置 `+117`）**，劫持模型在 `H022`/`H042` 嘴上说出参数仍复读反问；
   - `v4b/v4c` 剔除无效闲聊负例、实行严格风格对称配平并降学习率后，模板劫持彻底消除（`v5 1.5B` 在 `H122`–`H125` 均输出高质量真实拒答），在 0.5B 上清晰绘出平滑的容量帕累托前沿。
4. **单卡 8GB 显存砍半优化（`3,481.8 → 1,731.9 MiB`）**：
   - `v4` 训练期触发 `601,882,624 bytes`（`≈ 990 tokens × 151,936 vocab × 4 bytes`）fp32 `log_softmax` 瞬时 OOM 并诱发 Windows PCIe 换页降速 6×；
   - 在 [dpo_rpo_core.py](dpo_rpo_core.py) 中改为**先按 `mask` 仅抽取约 35 个有效 assistant 位置再转 `float32` 做 `log_softmax`**（与全序列后乘 mask 数学上 100% 等价），单次 softmax 显存直降 **28×**，叠加预计算冻结 `ref_logps`（显存仅驻留单份基座模型），0.5B DPO 峰值显存从 **`3,481.8 MiB` 压降至 `1,731.9 MiB`**，从而可在单张 8GB RTX 3070 上无损跑通 `1.5B bf16` LoRA DPO（峰值仅 **`3,889.5 MiB`**）。
5. **跨尺度帕累托跃迁（`0.5B → 1.5B`）**：
   - **`v5 1.5B` (`114/180 = 63.3%`, `tc 20/60`, `rfi 38/60`, `ca 56/60`)**：首次实现**三类全面严格超越 `Base 0.5B`**；在同等总分（`114` vs `113`）下 `tool_call` 是 `v3 0.5B SFT` 的 **3.3×**，在同等拒答（`94` vs `91`）下 `tool_call` 是 `v4 0.5B DPO` 的 **2.5×**；相对 `Base 1.5B` 总分翻倍（`56→114`，`+68 / -10`），且条件调用精确率由 `50.9%` 提升至 **`55.6%`（`20/36`）**。
   - **`v5b 1.5B` (`77/180 = 42.8%`, `tc 26/60`, 漏调仅 `5`)**：通过 `lr=8e-6, β=0.15` 与 `350 ASK` 负例定向抑制追问可选参数（如 `H008`/`H029`/`H040`），仅距 `Base 1.5B` 盲调上限 `29/60` 差 3 题，同时防误调净增 `+24`，验证了在 1.5B 前沿上按业务需求平滑调节「高召回 vs 高安全」操作点的能力。

---

## 快速复现

### 1. 零 GPU 离线复现（仅需 Python 3.10+ 标准库）

```bash
# 1) 运行全部 5 组纯标准库离线单元测试（共 40 项断言：校验器 10 + 重试控制 8 + 清洗零泄漏 8 + 掩码打分 8 + 双臂防脏例 6）
python test_validator_block1.py
python eval_business_suite.py --unit-only
python build_when2call_splits.py --unit-only
python run_block5_baseline_and_mine.py --unit-only
python run_block6_sft_experiment.py --unit-only

# 2) 离线重算表 2 汇总，并回放 SQLite 业务回归逐题记录
python eval_business_suite.py --resummarize
python replay_cli.py --id B09
python replay_cli.py --id B15
python replay_cli.py --id B06
python replay_cli.py --id B24

# 3) 离线重算 When2Call 完整 12 行表 1 对照与逐题改退明细
python run_block7_dpo_rpo.py --compare-table1
```

### 2. PyTorch 梯度单测与完整 GPU 复现流水线（可选，需 CUDA）

```bash
pip install -r requirements.txt

# 验证手写 DPO+NLL (RPO) 6 项离线单测（含 F.cross_entropy 等价性、prompt 屏蔽不变性与 autograd 梯度符号校验）
python run_block7_dpo_rpo.py --unit-only

# Stage 1: 运行 28 题 SQLite 业务 4 模式评测（在 model_runner.py 配置本地 Qwen2.5-0.5B 路径）
python eval_business_suite.py

# Stage 2: 下载清洗 When2Call -> 0.5B SFT (v1/v2/v3) -> 下载 Qwen2.5-1.5B -> 1.5B RPO (v5/v5b)
python download_when2call.py
python build_when2call_splits.py
python run_block5_baseline_and_mine.py --verify-mask-only --eval-heldout --mine-errors
python download_qwen_1p5b.py --source modelscope
python run_block7_dpo_rpo.py --model-1p5b --eval-base
python run_block7_dpo_rpo.py --v5b --build-pairs --train-dpo --eval-dpo --compare-table1
```

---

## 仓库结构

```text
toolcall_lab/
├── validator.py                      # 6 类结构化工具调用校验器 + 边界正则来源溯源
├── tools_sqlite.py                   # 只读 SQLite 订单/物流建表与参数化查询工具
├── protocol_and_executor.py          # 严格 <tool_call> 解析、路由分发与状态判定
├── retry_controller.py               # 最多 1 步结构化错误回传重试控制器
├── model_runner.py                   # 本地 Qwen2.5-0.5B-Instruct 贪心推理封装
├── probe_0_5b.py                     # Block 0 基座工具调用协议快速探针脚本
├── eval_business_suite.py            # 28 题冻结业务回归评测主脚本（4 模式 + 8 项单测）
├── replay_cli.py                     # 离线逐题 CLI 回放工具
├── test_validator_block1.py          # Block 1 校验器 10 项单测 + 关规则回归演示
├── download_when2call.py             # When2Call 原始数据下载与 SHA256 清单校验
├── when2call_cleaner.py              # Schema 过滤、去重、零泄漏切分与解析往返校验
├── build_when2call_splits.py         # 构建 frozen heldout_180 与 train_pool + 8 项单测
├── sft_data_and_eval.py              # ChatML 样本构造、assistant-only 掩码与纯模型打分
├── run_block5_baseline_and_mine.py   # Base 评测、450 题错题挖掘、掩码审计 + 8 项单测
├── block6_arm_builder.py             # 脏例过滤、同预算双臂构造与零泄漏硬校验
├── run_block6_sft_experiment.py      # v1/v2/v3 LoRA SFT 训练、冷启动评测与表 1 汇总 + 6 项单测
├── dpo_rpo_core.py                   # 手写前置 mask 省显存 sequence_logp 与 RPO (DPO+NLL) 核心损失
├── run_block7_dpo_rpo.py             # v4/v4b/v4c (0.5B) & v5/v5b (1.5B) RPO 完整流水线 + 6 项单测
├── download_qwen_1p5b.py             # Qwen2.5-1.5B-Instruct 国内魔搭直连断点续传与 SHA256 校验脚本
├── data/
│   ├── business_eval_cases.json      # 28 题冻结业务回归题库（跑前冻结预期）
│   ├── when2call_raw/download_manifest.json
│   └── when2call_clean/cleaning_report.json
└── outputs/
    ├── business_eval_summary.json    # 表 2 汇总指标
    ├── business_eval_results.jsonl   # 表 2 逐题冻结快照（驱动 replay_cli.py）
    ├── block6a_error_audit.json      # 261 题脏例全量审计报告（3.9× 富集证据）
    ├── block7_dpo_pairs*_report.json # v4/v4b/v5b 偏好对配比、零泄漏与模板短语净偏置报告
    ├── mask_audit_report.json        # Assistant-only 掩码长度分布与解码抽检报告
    ├── train_meta_*.json             # 全系列 SFT/RPO 训练超参、步数、loss/margin 与峰值显存元数据
    ├── when2call_*_summary.json      # 表 1 全部 12 组模型臂汇总指标
    └── when2call_*_heldout180.jsonl  # 表 1 冻结 180 题逐题预测（驱动 --compare-table1）
```

---

## 已知局限与后续路线

- **零工具重叠下的严格填参上限**：`Base 1.5B` 的 22 条 `wrong_args` 中有 18 条属于严格等值评测下的多填/漏填可选参数键（值错仅 4 条）；继续扩展至 `Qwen2.5-3B / 7B` 或引入面向可选参数宽松语义判分的 LLM-as-a-Judge 辅助指标可进一步分离“能力错”与“风格差异”。
- **`request_for_info` 训练集可选参数噪声**：`When2Call` 原始反问样本中存在部分针对可选参数的反问标注（如 `H008`/`H029`/`H040` 触发的保守追问），后续可结合必填字段覆盖率对反问偏好对做二次自动清洗。
- **业务场景范围**：Stage 1 当前限定在单轮、只读 SQLite 查询与固定正则单号；多轮槽位追问、写操作二次确认（Human-in-the-Loop）与 FastAPI 异步服务化留待后续扩展。
