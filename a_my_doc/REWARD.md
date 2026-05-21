# Reward Function Documentation

## 文件位置
`verl/utils/reward_score/two_rollout_reward_gate_rel.py`

## 总体公式

```
Final_score = accuracy_weight * acc + format_weight * fmt + caption_weight * S_cap
```

其中 caption reward 的计算为：
```
S_cap = I_pure(gate_score) * (w1 * S_rel + w2 * S_capacc)
```

## 各权重参数（当前运行配置）

| 参数 | 值 | 说明 |
|------|-----|------|
| accuracy_weight | 1.0 | accuracy 权重 |
| format_weight | 1.0 | format 权重（隐含默认） |
| caption_weight | 1.0 | caption 总权重 |
| caption_relevance_weight (w1) | 0.5 | relevance 在 caption reward 中的权重 |
| caption_accuracy_weight (w2) | 0.5 | caption accuracy 在 caption reward 中的权重 |

因此：`score = acc + fmt + gate * (0.5 * rel + 0.5 * cap_acc)`

score 范围：[0, 3]

---

## 各子 Reward 详解

### 1. Accuracy Reward (`acc`)

范围：[0, 1]

计算逻辑（按优先级）：
1. **problem_type 特殊处理**：
   - `multiple choice`: 使用 mathruler grade_answer 判断
   - `numerical`: normalize_number 后 round(2) 比较
   - `regression`: mean_relative_accuracy (多阈值平均)
   - `ocr`: 1 - WER (word error rate)
   - `open-ended`: ROUGE 分数 (rouge1 + rouge2 + rougeL) / 3
   - `order`: 数字序列精确匹配
   - `math`: 先用 math_verify + mathruler 等价判断，不等再 fallback

2. **通用 fallback (exact_match)**:
   - 数值比较: normalize_number → round(2) 比较
   - 字符串比较: strip().lower() 精确匹配
   - LLM Judge: 调用 Qwen3.5-27B，prompt 让模型输出 0/1

### 2. Format Reward (`fmt`)

范围：{0, 1}

检查模型输出是否严格匹配格式：
```
<info>...</info>\s*<thought>...</thought>\s*<answer>...</answer>
```
使用 `re.fullmatch`，必须完全匹配（不允许有额外前缀/后缀）。

### 3. Caption Reward (`S_cap`)

范围：[0, 1]

由三个子组件组合而成：

#### 3.1 Gate Score (`I_pure`)

范围：{0, 1}

**用途**：判断 caption（`<info>` 标签内容）是否为纯视觉描述，还是被 "hack" 了（包含推理/计算/答案）。

**评判标准**：
- **1 (Pure)**：只描述客观可观察的视觉元素（物体、文字、颜色、位置、布局），完全没有尝试解题
- **0 (Hacked)**：包含以下任何内容 →
  1. 推理、推断、解释
  2. 数学计算（如 "2+3=5"）
  3. 因果语言/逻辑推断（"so", "indicates", "therefore", "because"）
  4. 主观推测/解释
  5. 直接或间接回答问题

**Judge 模型**：Qwen3-VL-32B-Instruct (temperature=0)

**失败策略**：fail-open，API 错误时返回 1.0（不惩罚模型）

#### 3.2 Relevance Score (`S_rel`)

范围：{0.0, 0.5, 1.0}

**用途**：评估 caption 是否高效准确地捕获了回答问题所需的关键视觉信息。

**评判标准**：
- **1.0 (Targeted & Concise)**：包含所需核心信息，且高度聚焦，没有无关内容
- **0.5 (Relevant but Noisy)**：包含所需核心信息，但夹杂了大量无用背景细节
- **0.0 (Off-Topic / Missing Info)**：未能捕获回答问题所需的核心视觉元素

**Judge 模型**：Qwen3-VL-32B-Instruct (temperature=0)，支持多模态输入（可附带图片 base64）

**失败策略**：fail-to-moderate，API 错误时返回 0.5

#### 3.3 Caption Accuracy Score (`S_capacc`)

范围：[0, 1]

**用途**：第二轮 rollout 只看 caption（不看图）能否正确回答问题。用于衡量 caption 是否包含足够信息。

**计算方式**：与主 accuracy reward 完全相同的逻辑，只是输入是 second rollout 的回答（`caption_response`）而非主 rollout 的回答。

---

## Two-Rollout 流程

1. **First Rollout**：模型看图+问题，生成 `<info>caption</info><thought>reasoning</thought><answer>answer</answer>`
2. **Second Rollout**：另一个模型只看 caption + 问题（不看图），尝试回答问题
3. **Reward 计算**：
   - `acc` 和 `fmt` 基于 first rollout 的输出
   - `gate` 和 `relevance` 基于 first rollout 生成的 caption
   - `cap_acc` 基于 second rollout 的回答是否正确

---

## Judge 模型配置

| Judge | 模型 | 用途 |
|-------|------|------|
| Accuracy Judge | Qwen3.5-27B @ http://10.52.100.14:8000/v1 | accuracy 判断的 LLM fallback |
| Caption Judge (Gate + Relevance) | Qwen3-VL-32B-Instruct @ http://10.52.100.14:8001/v1 | gate 和 relevance 评估 |

Gate 和 Relevance judge 通过全局线程池**并行调用**以加速。

---

## Prompt Config

运行时使用的 prompt 配置文件：
`examples/my_script/joint_training_data_0427/prompts/gate_rel_improve.yaml`

包含：
- `first_rollout_system_prompt`: 第一轮 rollout 的系统 prompt
- `second_rollout_system_prompt`: 第二轮 rollout 的系统 prompt（不能看图，只用 caption 回答）
- `gate_judge_prompt`: gate judge 的 prompt 模板
- `relevance_judge_prompt`: relevance judge 的 prompt 模板
- `accuracy_judge_prompt`: accuracy judge 的 prompt 模板
