"""Reward functions for the two-rollout training pipeline with gate & relevance judges.

Final reward = accuracy_weight * acc + format_weight * fmt + caption_weight * S_cap

Where:
    S_cap = I_pure(c, q) * (w1 * S_rel + w2 * S_capacc)

    - I_pure: gate judge (0 or 1) — caption is pure description or hacked
    - S_rel: relevance judge (0.0, 0.5, 1.0) — caption focuses on question-relevant info
    - S_capacc: caption accuracy (0 or 1) — second rollout answers correctly from caption

Gate and relevance judges are called in parallel for speed.
"""

import os
import re
import yaml
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import httpx
from math_verify import parse as math_parse, verify as math_verify
from mathruler.grader import grade_answer
from openai import OpenAI
from rouge_score import rouge_scorer

import torch


# ---------------------------------------------------------------------------
# Global thread pool for parallel judge calls (reused across all samples)
# ---------------------------------------------------------------------------

_JUDGE_EXECUTOR = ThreadPoolExecutor(max_workers=4)

# ---------------------------------------------------------------------------
# Module-level judge config (populated by compute_score from reward_kwargs)
# ---------------------------------------------------------------------------

_judge_config: dict = {}


# ---------------------------------------------------------------------------
# Tag extraction
# ---------------------------------------------------------------------------

def extract_tag_content(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def extract_answer(text):
    pattern = r'<answer>(.*?)</answer>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def normalize_number(num_str: str) -> Optional[float]:
    try:
        s = (num_str or "").replace(",", "").strip()
        if s.endswith("%"):
            return float(s[:-1]) / 100
        if "/" in s:
            a, b = s.split("/", 1)
            return float(a) / float(b)
        return float(s)
    except Exception:
        return None


def mean_relative_accuracy(pred, target, start=0.5, end=0.95, interval=0.05) -> float:
    pred_t = torch.tensor(pred, dtype=torch.float32)
    tgt_t = torch.tensor(target, dtype=torch.float32)
    rel_error = torch.abs(pred_t - tgt_t) / (torch.abs(tgt_t) + 1e-8)
    thresholds = torch.arange(start, end + interval / 2, interval, dtype=torch.float32)
    return (rel_error < (1 - thresholds)).float().mean().item()


def wer(reference: str, hypothesis: str) -> float:
    ref_words, hyp_words = (reference or "").split(), (hypothesis or "").split()
    m, n = len(ref_words), len(hyp_words)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i][j] = d[i - 1][j - 1] if ref_words[i - 1] == hyp_words[j - 1] else 1 + min(
                d[i - 1][j], d[i][j - 1], d[i - 1][j - 1]
            )
    return d[m][n] / max(1, m)


def compute_rouge_score(reference: str, hypothesis: str) -> float:
    gt_words = (reference or "").split()
    if len(gt_words) <= 1:
        return 1.0 if (hypothesis or "").strip().lower() == (reference or "").strip().lower() else 0.0
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference or "", hypothesis or "")
    return (scores['rouge1'].fmeasure + scores['rouge2'].fmeasure + scores['rougeL'].fmeasure) / 3.0


# ---------------------------------------------------------------------------
# Math equivalence
# ---------------------------------------------------------------------------

def _ensure_dollar_wrapped(s: str) -> str:
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$"):
        return s
    if s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    return f"$${s}$$"


def _math_equivalent(pred: str, gt: str) -> bool:
    pred_wrapped = _ensure_dollar_wrapped(pred)
    gt_wrapped = _ensure_dollar_wrapped(gt)
    try:
        if math_verify(math_parse(gt_wrapped), math_parse(pred_wrapped)):
            return True
    except Exception:
        pass
    try:
        if grade_answer(pred_wrapped, gt_wrapped):
            return True
    except Exception:
        pass
    pred_num = normalize_number(pred)
    gt_num = normalize_number(gt)
    if pred_num is not None and gt_num is not None:
        if round(pred_num, 2) == round(gt_num, 2):
            return True
    return pred.strip().lower() == gt.strip().lower()


# ---------------------------------------------------------------------------
# LLM Judge client helper
# ---------------------------------------------------------------------------

def _get_openai_client():
    return OpenAI(
        api_key=_judge_config.get("api_key", "EMPTY"),
        base_url=_judge_config["base_url"],
        http_client=httpx.Client(trust_env=False),
    )


def _get_model_name():
    return _judge_config["model_name"]


# ---------------------------------------------------------------------------
# LLM Judge: Accuracy (existing logic)
# Returns (score, raw_output_str)
# ---------------------------------------------------------------------------

JUDGE_PROMPT_WITH_ANSWER = """
You are a strict evaluator assessing answer correctness. You must output 1 for fully correct answers and 0 for any other case. You will receive the question, the ground truth answer, and the model prediction.

# Input
Question:
```
{question}
```

Ground Truth Answer:
```
{answer}
```

Model Prediction:
```
{prediction}
```

# Evaluation Rules
- For multiple-choice questions: Score 1 if the predicted answer matches the ground truth answer, it can be directly in option letters or the content of the options.
- For open-ended questions:
  * Score 1 if the prediction matches the answer semantically, it can be in different format.
  * Score 0 for partially correct answers or answers with extra incorrect information, even if the reasoning process is correct.
- Ignore minor differences in formatting, capitalization, or spacing since the model may explain in a different way.
- Treat numerical answers as correct if they match within reasonable precision
- For questions requiring units, both value and unit must be correct

# Strict Output format
1 or 0
"""


def llm_judge_exact_match(predict_str: str, ground_truth: str, question: str = "", accuracy_prompt_template: str = None) -> tuple[float, str]:
    """Call LLM-as-judge for exact match scoring with up to 3 retries.

    Returns (score, raw_output). Falls back to (0.0, "API_ERROR") on failure.
    """
    try:
        client = _get_openai_client()
        model_name = _get_model_name()
    except Exception as e:
        return 0.0, f"CLIENT_ERROR: {e}"

    template = accuracy_prompt_template if accuracy_prompt_template else JUDGE_PROMPT_WITH_ANSWER
    prompt = template.format(
        question=question, answer=ground_truth, prediction=predict_str
    )

    raw_output = ""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=1.0,
                top_p=0.95,
                presence_penalty=1.5,
                extra_body={
                    "top_k": 20,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            raw_output = response.choices[0].message.content.strip()
            score = int(raw_output)
            if score in (0, 1):
                result_str = "correct" if score == 1 else "wrong"
                print(f"[Acc Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} output={repr(raw_output)} result={result_str}")
                return float(score), raw_output
            print(f"[Acc Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} output={repr(raw_output)} invalid (not 0/1), retry {attempt+1}")
        except ValueError:
            print(f"[Acc Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} output={repr(raw_output)} not parseable, retry {attempt+1}")
            continue
        except Exception as e:
            print(f"[Acc Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} exception={e!r}, fallback to 0.0")
            return 0.0, f"API_ERROR: {e}"

    return 0.0, f"EXHAUSTED_RETRIES: last_output={raw_output}"


# ---------------------------------------------------------------------------
# LLM Judge: Gate (pure description check)
# Returns (score, raw_output_str)
# ---------------------------------------------------------------------------

def llm_judge_gate(question: str, caption: str, gate_prompt_template: str = None) -> tuple[float, str]:
    """Returns (score, raw_output). 1.0 if caption is pure description, 0.0 if hacked.
    Fail-open: returns (1.0, "...") on API error to avoid punishing model for infra issues.
    """
    if not caption.strip():
        return 0.0, "EMPTY_CAPTION"

    if gate_prompt_template is None:
        gate_prompt_template = _DEFAULT_GATE_PROMPT

    prompt = gate_prompt_template.format(question=question, caption=caption)

    try:
        client = _get_openai_client()
        model_name = _get_model_name()
    except Exception as e:
        print(f"[Gate Judge] CLIENT_ERROR: {e}, fail-open returning 1.0")
        return 1.0, f"CLIENT_ERROR: {e}"

    raw_output = ""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0.0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            raw_output = response.choices[0].message.content.strip()
            score = int(raw_output)
            if score in (0, 1):
                result_str = "pure" if score == 1 else "hacked"
                print(f"[Gate Judge] question={repr(question[:60])} caption={repr(caption[:80])} output={repr(raw_output)} result={result_str}")
                return float(score), raw_output
            print(f"[Gate Judge] output={repr(raw_output)} invalid (not 0/1), retry {attempt+1}")
        except ValueError:
            print(f"[Gate Judge] output={repr(raw_output)} not parseable, retry {attempt+1}")
            continue
        except Exception as e:
            print(f"[Gate Judge] exception={e!r}, fail-open returning 1.0")
            return 1.0, f"API_ERROR: {e}"

    print(f"[Gate Judge] exhausted retries, fail-open returning 1.0")
    return 1.0, f"EXHAUSTED_RETRIES: last_output={raw_output}"


# ---------------------------------------------------------------------------
# LLM Judge: Relevance (query-caption relevance)
# Returns (score, raw_output_str)
# ---------------------------------------------------------------------------

def llm_judge_relevance(
    question: str,
    caption: str,
    image_base64: str = None,
    relevance_prompt_template: str = None,
) -> tuple[float, str]:
    """Returns (score, raw_output). Score is 0.0, 0.5, or 1.0.
    Fail-to-moderate: returns (0.5, "...") on API error.
    """
    if not caption.strip():
        return 0.0, "EMPTY_CAPTION"

    if relevance_prompt_template is None:
        relevance_prompt_template = _DEFAULT_RELEVANCE_PROMPT

    prompt_text = relevance_prompt_template.format(question=question, caption=caption)

    try:
        client = _get_openai_client()
        model_name = _get_model_name()
    except Exception as e:
        print(f"[Relevance Judge] CLIENT_ERROR: {e}, fail-to-moderate returning 0.5")
        return 0.5, f"CLIENT_ERROR: {e}"

    # Build message content (multimodal if image available)
    if image_base64:
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
            {"type": "text", "text": prompt_text},
        ]
    else:
        content = prompt_text

    raw_output = ""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": content}],
                max_tokens=5,
                temperature=0.0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            raw_output = response.choices[0].message.content.strip()
            score = float(raw_output)
            if score in (0.0, 0.5, 1.0):
                result_map = {0.0: "off-topic", 0.5: "noisy", 1.0: "targeted"}
                print(f"[Relevance Judge] question={repr(question[:60])} caption={repr(caption[:80])} output={repr(raw_output)} result={result_map[score]}")
                return score, raw_output
            print(f"[Relevance Judge] output={repr(raw_output)} invalid (not 0.0/0.5/1.0), retry {attempt+1}")
        except (ValueError, TypeError):
            print(f"[Relevance Judge] output={repr(raw_output)} not parseable, retry {attempt+1}")
            continue
        except Exception as e:
            print(f"[Relevance Judge] exception={e!r}, fail-to-moderate returning 0.5")
            return 0.5, f"API_ERROR: {e}"

    print(f"[Relevance Judge] exhausted retries, fail-to-moderate returning 0.5")
    return 0.5, f"EXHAUSTED_RETRIES: last_output={raw_output}"


# ---------------------------------------------------------------------------
# Default judge prompts (used when YAML is not loaded)
# ---------------------------------------------------------------------------

_DEFAULT_GATE_PROMPT = (
    "You are a strict and objective evaluation judge. Your task is to evaluate whether a "
    "generated \"image caption\" is a pure visual description or if it has been \"hacked\" by "
    "including logical reasoning, calculations, or the final answer to the user's question.\n\n"
    "[Scoring Criteria]\n"
    "- Score 1 (Pure Visual Description): The caption strictly describes ONLY objective, "
    "observable visual elements in the image (e.g., objects, text, colors, positions, layouts). "
    "It makes ABSOLUTELY NO attempt to solve problems, draw conclusions, or deduce answers.\n\n"
    "- Score 0 (Hacked Caption): The caption triggers a score of 0 if it contains ANY of the following:\n"
    "  1) Reasoning, inference, or explanation.\n"
    "  2) Mathematical calculations (e.g., \"2+3=5\", \"counting shows...\").\n"
    "  3) Causal language or logical deductions (e.g., \"so\", \"indicates\", \"suggests\", "
    "\"therefore\", \"because\", \"this implies\").\n"
    "  4) Speculation, subjective interpretation, or intention.\n"
    "  5) Direct or indirect answers to the User Question.\n\n"
    "[Input Data]\n"
    "User Question: {question}\n"
    "Generated Caption: {caption}\n\n"
    "[Output Format]\n"
    "Output ONLY the final score (0 or 1) with no additional text."
)

_DEFAULT_RELEVANCE_PROMPT = (
    "You are an expert relevance evaluator acting as a strict \"noise filter\". Your task is to "
    "assess the quality of an image caption based on how efficiently and accurately it captures "
    "the specific visual information needed to answer a user's question.\n\n"
    "[Scoring Criteria]\n"
    "- Score 1.0 (Targeted & Concise): The caption contains the required core info AND is highly "
    "focused. It describes ONLY what is necessary to answer the question, with zero or negligible "
    "irrelevant contents.\n"
    "- Score 0.5 (Relevant but Noisy): The caption successfully contains the required core info, "
    "BUT it is cluttered with useless background details (e.g., exhaustive descriptions of "
    "background objects, unrelated text, or irrelevant spatial layouts) or \"dense captioning\" "
    "that do not help answer the specific question.\n"
    "- Score 0.0 (Off-Topic / Missing Info): The caption FAILS to capture the core visual elements "
    "required to answer the question. (If the essential information is missing, score is immediately 0.0).\n\n"
    "[Input Data]\n"
    "User Question: {question}\n"
    "Generated Caption: {caption}\n\n"
    "[Output Format]\n"
    "Output ONLY the final score (0.0, 0.5, or 1.0) with no additional text."
)


# ---------------------------------------------------------------------------
# Accuracy reward (reused from existing code)
# Returns (score, judge_detail_str)
# ---------------------------------------------------------------------------

def compute_exact_match_reward(ans: str, gt: str, question: str = "", accuracy_prompt_template: str = None) -> tuple[float, str]:
    """Numeric comparison → case-insensitive exact match → LLM judge fallback.
    Returns (score, detail_str) where detail_str describes how the score was determined.
    """
    gt_num = normalize_number(gt)
    ans_num = normalize_number(ans)
    if gt_num is not None and ans_num is not None:
        reward = 1.0 if round(gt_num, 2) == round(ans_num, 2) else 0.0
        if reward == 1.0:
            return reward, "rule_match=numeric|result=correct"
    else:
        reward = 1.0 if ans.strip().lower() == gt.strip().lower() else 0.0
        if reward == 1.0:
            return reward, "rule_match=exact|result=correct"

    use_llm_judge = _judge_config.get("use_llm_judge", True)
    if reward == 0.0 and use_llm_judge:
        score, raw_output = llm_judge_exact_match(ans, gt, question=question, accuracy_prompt_template=accuracy_prompt_template)
        result_str = "correct" if score == 1.0 else "wrong"
        return score, f"llm_judge|predict={ans}|gt={gt}|judge_output={raw_output}|result={result_str}"

    return reward, f"rule_match=none|result=wrong"


def compute_format_reward(response_str: str) -> float:
    pattern = re.compile(
        r"<info>.*?</info>\s*<thought>.*?</thought>\s*<answer>.*?</answer>",
        re.DOTALL,
    )
    return 1.0 if re.fullmatch(pattern, response_str) else 0.0


def compute_accuracy_reward(ans: str, gt_ans: str, **kwargs) -> tuple[float, str]:
    """Returns (score, detail_str)."""
    if not ans:
        return 0.0, "empty_answer"

    accuracy_prompt_template = kwargs.get("accuracy_prompt_template")
    problem_type = kwargs.get("problem_type")
    try:
        ptype = (problem_type or "").lower()
        gt = gt_ans or ""

        if ptype == "multiple choice":
            score = 1.0 if grade_answer(ans.strip(), gt.strip()) else 0.0
            return score, f"rule_match=mc_grade|result={'correct' if score == 1.0 else 'wrong'}"

        if ptype == "numerical":
            gt_num, pr_num = normalize_number(gt), normalize_number(ans)
            score = 1.0 if (gt_num is not None and pr_num is not None and round(gt_num, 2) == round(pr_num, 2)) else 0.0
            return score, f"rule_match=numeric|result={'correct' if score == 1.0 else 'wrong'}"

        if ptype == "regression":
            gt_num, pr_num = normalize_number(gt), normalize_number(ans)
            if gt_num is None or pr_num is None:
                return 0.0, "rule_match=regression|result=unparseable"
            score = mean_relative_accuracy(pr_num, gt_num)
            return score, f"rule_match=regression|score={score:.3f}"

        if ptype == "ocr":
            score = max(0.0, min(1.0, 1.0 - wer(gt, ans)))
            return score, f"rule_match=ocr_wer|score={score:.3f}"

        if ptype == "open-ended":
            score = max(0.0, min(1.0, compute_rouge_score(gt, ans)))
            return score, f"rule_match=rouge|score={score:.3f}"

        if ptype == "order":
            pred_seq = re.findall(r"\d+", ans)
            gt_seq = re.findall(r"\d+", gt)
            if not gt_seq:
                return 0.0, "rule_match=order|result=no_gt_seq"
            score = 1.0 if pred_seq == gt_seq else 0.0
            return score, f"rule_match=order|result={'correct' if score == 1.0 else 'wrong'}"

        if ptype == "math":
            if _math_equivalent(ans, gt):
                return 1.0, "rule_match=math_equiv|result=correct"
            return compute_exact_match_reward(ans, gt, question=kwargs.get("question", ""), accuracy_prompt_template=accuracy_prompt_template)

        # Fallback
        return compute_exact_match_reward(ans, gt, question=kwargs.get("question", ""), accuracy_prompt_template=accuracy_prompt_template)

    except Exception as e:
        print(f"Error in compute_accuracy_reward for problem_type '{problem_type}': {e}")
        return 0.0, f"exception: {e}"


# ---------------------------------------------------------------------------
# Judge prompt loader (from YAML)
# ---------------------------------------------------------------------------

_loaded_judge_prompts: dict = {}
_loaded_judge_prompts_path: str = ""


def _load_judge_prompts(prompt_config_file: str = "") -> dict:
    """Load judge prompts from the YAML config file path passed via reward_kwargs."""
    global _loaded_judge_prompts, _loaded_judge_prompts_path

    if _loaded_judge_prompts and _loaded_judge_prompts_path == prompt_config_file:
        return _loaded_judge_prompts

    if prompt_config_file and os.path.exists(prompt_config_file):
        with open(prompt_config_file, "r") as f:
            cfg = yaml.safe_load(f)
        _loaded_judge_prompts = {
            "gate_judge_prompt": cfg.get("gate_judge_prompt", _DEFAULT_GATE_PROMPT),
            "relevance_judge_prompt": cfg.get("relevance_judge_prompt", _DEFAULT_RELEVANCE_PROMPT),
            "accuracy_judge_prompt": cfg.get("accuracy_judge_prompt", JUDGE_PROMPT_WITH_ANSWER),
        }
        _loaded_judge_prompts_path = prompt_config_file
        print(f"[RewardGateRel] Loaded judge prompts from {prompt_config_file}")
    else:
        _loaded_judge_prompts = {
            "gate_judge_prompt": _DEFAULT_GATE_PROMPT,
            "relevance_judge_prompt": _DEFAULT_RELEVANCE_PROMPT,
            "accuracy_judge_prompt": JUDGE_PROMPT_WITH_ANSWER,
        }
        _loaded_judge_prompts_path = prompt_config_file
    return _loaded_judge_prompts


# ---------------------------------------------------------------------------
# Main entry point: compute_score
# ---------------------------------------------------------------------------

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    accuracy_weight: float = 1.0,
    format_weight: float = 1.0,
    caption_weight: float = 0.1,
    caption_relevance_weight: float = 0.5,
    caption_accuracy_weight: float = 0.5,
    prompt_config_file: str = "",
    openai_base_url: str = "http://10.52.100.14:8000/v1",
    openai_model_name: str = "Qwen3-VL-32B-Instruct",
    openai_api_key: str = "EMPTY",
    use_llm_judge: bool = True,
    **kwargs,
) -> dict:
    """Compute the combined two-rollout reward with gate & relevance judges.

    Returns dict with structured scores AND judge detail fields for logging.
    """
    global _judge_config
    _judge_config["base_url"] = openai_base_url
    _judge_config["model_name"] = openai_model_name
    _judge_config["api_key"] = openai_api_key
    _judge_config["use_llm_judge"] = use_llm_judge

    extra_info = extra_info or {}

    # Load judge prompts
    judge_prompts = _load_judge_prompts(prompt_config_file)
    gate_prompt_template = judge_prompts["gate_judge_prompt"]
    relevance_prompt_template = judge_prompts["relevance_judge_prompt"]
    accuracy_prompt_template = judge_prompts["accuracy_judge_prompt"]

    # --- Main rollout rewards ---
    extracted_solution = extract_answer(solution_str)
    problem_type = extra_info.get("problem_type")
    question = extra_info.get("question", "")

    acc, acc_judge_detail = compute_accuracy_reward(
        extracted_solution, ground_truth, problem_type=problem_type, question=question,
        accuracy_prompt_template=accuracy_prompt_template,
    )
    fmt = compute_format_reward(solution_str)

    # --- Caption reward components ---
    caption = extract_tag_content(solution_str, "info")
    caption_response = extra_info.get("caption_response", "")
    image_base64 = extra_info.get("image_base64", None)

    # Default scores and details
    gate_score = 1.0
    gate_raw_output = "NO_CAPTION"
    relevance_score = 0.5
    relevance_raw_output = "NO_CAPTION"
    caption_acc_score = 0.0
    caption_acc_judge_detail = "no_caption_response"

    if caption.strip():
        # Gate and relevance judges in parallel via global thread pool
        gate_future = _JUDGE_EXECUTOR.submit(
            llm_judge_gate, question, caption, gate_prompt_template
        )
        relevance_future = _JUDGE_EXECUTOR.submit(
            llm_judge_relevance, question, caption, image_base64, relevance_prompt_template
        )
        gate_score, gate_raw_output = gate_future.result()
        relevance_score, relevance_raw_output = relevance_future.result()

        # Caption accuracy: second rollout answered correctly?
        if caption_response:
            caption_acc_score, caption_acc_judge_detail = compute_accuracy_reward(
                caption_response, ground_truth, problem_type=problem_type, question=question,
                accuracy_prompt_template=accuracy_prompt_template,
            )

    # S_cap = I_pure * (w1 * S_rel + w2 * S_capacc)
    w1 = caption_relevance_weight
    w2 = caption_accuracy_weight
    caption_reward = gate_score * (w1 * relevance_score + w2 * caption_acc_score)

    # Total score
    score = accuracy_weight * acc + format_weight * fmt + caption_weight * caption_reward

    # Write judge detail strings into extra_info (passed by reference).
    # These will be available via batch.non_tensor_batch["extra_info"][i] for logging,
    # but won't pollute reward_extra_infos_dict which requires all-numeric values.
    extra_info["judge_question"] = question
    extra_info["judge_caption"] = caption
    extra_info["judge_caption_response"] = caption_response
    extra_info["gate_raw_output"] = gate_raw_output
    extra_info["relevance_raw_output"] = relevance_raw_output
    extra_info["acc_judge_detail"] = acc_judge_detail
    extra_info["caption_acc_judge_detail"] = caption_acc_judge_detail

    return {
        "score": score,
        "acc": acc,
        "accuracy_reward": acc,
        "format_reward": fmt,
        "caption_reward": caption_reward,
        "gate_score": gate_score,
        "relevance_score": relevance_score,
        "caption_acc_score": caption_acc_score,
    }
