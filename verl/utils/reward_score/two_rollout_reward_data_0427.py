"""Reward functions for the two-rollout training pipeline.

The pipeline generates two rollouts per sample:
  1. Main rollout  – the model produces a response with <info>/<thought>/<answer> tags.
  2. Caption rollout – a second pass that answers a question derived from <info>.

Final reward = accuracy_weight * acc + format_weight * fmt + caption_weight * cap

The ``compute_score`` function is the custom_reward_function entry point consumed
by ``NaiveRewardManager``.  It expects ``extra_info["caption_response"]`` to be
the decoded text of the second rollout response, injected by the training loop
(before balance_batch) after the second generation completes.
``compute_caption_reward`` is called here so that all scoring logic lives in
this file rather than in the trainer.
"""

import re
import os
from datetime import datetime
from typing import Optional
from rouge_score import rouge_scorer
import Levenshtein
from math_verify import parse as math_parse, verify as math_verify
from mathruler.grader import grade_answer
import torch
from openai import OpenAI
def extract_tag_content(text: str, tag: str) -> str:
    """Return the text inside the first occurrence of <tag>…</tag>, or ''."""
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""

def extract_answer(text):
    pattern = r'<answer>(.*?)</answer>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

def is_number(num_str):
    try:
        float(num_str)
        return True
    except Exception as e:
        return False

def extract_numbers(answer):
    pattern = r"[-+]?\d*\.?\d+"
    match = re.search(pattern, answer)
    if match:
        number_str = match.group()
        if answer.strip().endswith('%'):
            number = float(number_str) / 100
        else:
            number = float(number_str)
        return number
    else:
        return None




# USE_LLM_JUDGE is read dynamically at call time so Ray workers pick up the env var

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


def llm_judge_exact_match(predict_str: str, ground_truth: str, question: str = "") -> float:
    """Call LLM-as-judge for exact match scoring with up to 3 retries on invalid output.

    Returns 1.0 / 0.0. Falls back to 0.0 on API errors or exhausted retries.
    """
    try:
        import httpx
        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
            base_url=os.getenv("OPENAI_BASE_URL", "http://10.52.100.14:8000/v1"),
            http_client=httpx.Client(trust_env=False),
        )
        model_name = os.getenv("OPENAI_MODEL_NAME", "Qwen3.5-27B")
    except Exception:
        return 0.0

    prompt = JUDGE_PROMPT_WITH_ANSWER.format(
        question=question,
        answer=ground_truth,
        prediction=predict_str,
    )

    for _ in range(3):
        try:
            print("=====================start llm judge=====================")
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
            content = response.choices[0].message.content.strip()
            score = int(content)
            if score in (0, 1):
                print(f"[LLM Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} output={repr(content)} result={'correct' if score == 1 else 'wrong'}")
                return float(score)
            # parsed but not 0/1 → retry
            print(f"[LLM Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} output={repr(content)} invalid (not 0/1), retrying")
        except ValueError:
            # response not parseable as int → retry
            print(f"[LLM Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} output={repr(content)} not parseable as int, retrying")
            continue
        except Exception as e:
            # network / API error → immediate fallback
            print(f"[LLM Judge] predict={repr(predict_str[:80])} gt={repr(ground_truth[:80])} exception={e!r}, fallback to 0.0")
            return 0.0

    # all 3 retries gave non-0/1 output
    return 0.0


def compute_exact_match_reward(ans: str, gt: str, question: str = "") -> float:
    """Numeric comparison → case-insensitive exact match → LLM judge fallback."""
    gt_num = normalize_number(gt)
    ans_num = normalize_number(ans)
    if gt_num is not None and ans_num is not None:
        reward = 1.0 if round(gt_num, 2) == round(ans_num, 2) else 0.0
    else:
        reward = 1.0 if ans.strip().lower() == gt.strip().lower() else 0.0

    use_llm_judge = os.getenv("USE_LLM_JUDGE", "True")

    if reward == 0.0 and use_llm_judge == "True":
        reward = llm_judge_exact_match(ans, gt, question=question)
    return reward


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def compute_format_reward(response_str: str) -> float:
    """Return 1.0 if the response strictly follows <info>…<thought>…<answer>… format."""
    pattern = re.compile(
        r"<info>.*?</info>\s*<thought>.*?</thought>\s*<answer>.*?</answer>",
        re.DOTALL,
    )
    return 1.0 if re.fullmatch(pattern, response_str) else 0.0


# def compute_accuracy_reward(response_str: str, ground_truth: str) -> float:
#     """Extract <answer> content and compare to ground_truth with mathruler."""
#     try:
#         from mathruler.grader import grade_answer
#     except ImportError:
#         return 0.0
#     answer = extract_tag_content(response_str, "answer")
#     if not answer:
#         return 0.0
#     return 1.0 if grade_answer(answer, ground_truth) else 0.0

def wer(reference: str, hypothesis: str) -> float:
    ref_words, hyp_words = (reference or "").split(), (hypothesis or "").split()
    m, n = len(ref_words), len(hyp_words)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): d[i][0] = i
    for j in range(n + 1): d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i][j] = d[i - 1][j - 1] if ref_words[i - 1] == hyp_words[j - 1] else 1 + min(
                d[i - 1][j], d[i][j - 1], d[i - 1][j - 1]
            )
    return d[m][n] / max(1, m)


def normalize_number(num_str: str) -> Optional[float]:
    """
    Normalize a numeric string into a float.

    Supported formats:
    - Plain numbers: "3.5", "10"
    - Numbers with thousands separators: "3,567"
    - Fractions: "1/3"
    - Percentages: "3.5%" (converted to 0.035)

    Args:
        num_str: Input numeric string.

    Returns:
        A float if parsing succeeds, otherwise None.
    """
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
    tgt_t  = torch.tensor(target, dtype=torch.float32)
    rel_error = torch.abs(pred_t - tgt_t) / (torch.abs(tgt_t) + 1e-8)
    thresholds = torch.arange(start, end + interval/2, interval, dtype=torch.float32)
    return (rel_error < (1 - thresholds)).float().mean().item()

def compute_rouge_score(reference: str, hypothesis: str) -> float:
    gt_words = (reference or "").split()
    if len(gt_words) <= 1:
        return 1.0 if (hypothesis or "").strip().lower() == (reference or "").strip().lower() else 0.0
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference or "", hypothesis or "")
    return (scores['rouge1'].fmeasure + scores['rouge2'].fmeasure + scores['rougeL'].fmeasure) / 3.0

def _ensure_dollar_wrapped(s: str) -> str:
    """Ensure the string is wrapped with $$...$$."""
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$"):
        return s
    # Strip single $ if present before re-wrapping with $$
    if s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    return f"$${s}$$"


def _math_equivalent(pred: str, gt: str) -> bool:
    """
    Three-level math equivalence check:
    1. math_verify (symbolic)  – with $$ wrapping
    2. grade_answer            – with $$ wrapping
    3. numeric comparison or exact match as fallback
    """
    pred_wrapped = _ensure_dollar_wrapped(pred)
    gt_wrapped = _ensure_dollar_wrapped(gt)

    # Level 1: math_verify
    try:
        if math_verify(math_parse(gt_wrapped), math_parse(pred_wrapped)):
            return True
    except Exception:
        pass

    # Level 2: grade_answer
    try:
        if grade_answer(pred_wrapped, gt_wrapped):
            return True
    except Exception:
        pass

    # Level 3: numeric comparison or exact match
    pred_num = normalize_number(pred)
    gt_num = normalize_number(gt)
    if pred_num is not None and gt_num is not None:
        if round(pred_num, 2) == round(gt_num, 2):
            return True

    return pred.strip().lower() == gt.strip().lower()


def compute_accuracy_reward(ans: str, gt_ans: str, **kwargs) -> float:
    if ans == "Hacking Sample" or ans == "Non-discriptive":
        return 0.0

    problem_type = kwargs.get("problem_type")
    try:
        ptype = (problem_type or "").lower()
        gt = gt_ans or ""

        if ptype == "multiple choice":
            return 1.0 if grade_answer(ans.strip(), gt.strip()) else 0.0

        if ptype == "numerical":
            gt_num, pr_num = normalize_number(gt), normalize_number(ans)
            return 1.0 if (gt_num is not None and pr_num is not None and round(gt_num, 2) == round(pr_num, 2)) else 0.0

        if ptype == "regression":
            gt_num, pr_num = normalize_number(gt), normalize_number(ans)
            if gt_num is None or pr_num is None:
                return 0.0
            return mean_relative_accuracy(pr_num, gt_num)

        if ptype == "ocr":
            return max(0.0, min(1.0, 1.0 - wer(gt, ans)))

        if ptype == "open-ended":
            return max(0.0, min(1.0, compute_rouge_score(gt, ans)))

        if ptype == "order":
            pred_seq = re.findall(r"\d+", ans)
            gt_seq = re.findall(r"\d+", gt)
            if not gt_seq:
                return 0.0
            return 1.0 if pred_seq == gt_seq else 0.0

        if ptype == "math":
            if _math_equivalent(ans, gt):
                return 1.0
            return compute_exact_match_reward(ans, gt, question=kwargs.get("question", ""))

        # Fallback: numeric comparison or exact match
        return compute_exact_match_reward(ans, gt, question=kwargs.get("question", ""))

    except Exception as e:
        print(f"Error in reward_fn for problem_type '{problem_type}': {e}")
        return 0.0

# def compute_caption_reward(response_str: str, ground_truth: str) -> float:
#     """Check whether the second-rollout response correctly answers the question."""
#     try:
#         from mathruler.grader import grade_answer
#     except ImportError:
#         return 0.0
#     resp = response_str.strip()
#     if resp == "Hacking Sample":
#         return 0.0
#     return 1.0 if grade_answer(resp, ground_truth) else 0.0

# ---------------------------------------------------------------------------
# custom_reward_function entry point
# ---------------------------------------------------------------------------

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    accuracy_weight: float = 1.0,
    format_weight: float = 1.0,
    caption_weight: float = 0.1,
    **kwargs,
) -> dict:
    """Compute the combined two-rollout reward for a single sample.

    Args:
        data_source: Dataset identifier (unused here, kept for interface compat).
        solution_str: Decoded response string from the main rollout, may contain format.
        ground_truth: Ground-truth answer string without format<answer></answer>.
        extra_info: Per-sample side-channel dict.  Must contain
            ``"caption_response"`` (str) – the decoded text of the second
            rollout response, injected by the training loop before balance_batch.
            Samples with no valid ``<info>`` tag will have an empty string,
            which yields caption_reward = 0.0.
        accuracy_weight: Weight for the accuracy component.
        format_weight: Weight for the format component.
        caption_weight: Weight for the caption component.

    Returns:
        dict with keys ``score``, ``accuracy_reward``, ``format_reward``,
        ``caption_reward``.
    """

    extracted_solution = extract_answer(solution_str)
    extracted_gt = ground_truth
    problem_type = (extra_info or {}).get("problem_type")
    question = (extra_info or {}).get("question", "")
    acc = compute_accuracy_reward(extracted_solution, extracted_gt, problem_type=problem_type, question=question, **kwargs)
    fmt = compute_format_reward(solution_str)

    caption_response = (extra_info or {}).get("caption_response", "")
    cap = compute_accuracy_reward(caption_response, extracted_gt, problem_type=problem_type, question=question, **kwargs) if caption_response else 0.0

    score = accuracy_weight * acc + format_weight * fmt + caption_weight * cap

    return {
        "score": score,
        "acc": acc,
        "accuracy_reward": acc,
        "format_reward": fmt,
        "caption_reward": cap,
    }

if __name__ == "__main__":
    
    compute_accuracy_reward("surplus", "surplus", problem_type="open-ended")