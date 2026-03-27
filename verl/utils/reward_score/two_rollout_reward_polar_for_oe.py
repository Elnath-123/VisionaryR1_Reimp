"""Reward functions for the two-rollout training pipeline.

The pipeline generates two rollouts per sample:
  1. Main rollout  – the model produces a response with <info>/<think>/<answer> tags.
  2. Caption rollout – a second pass that answers a question derived from <info>.

Final reward = accuracy_weight * acc + format_weight * fmt + caption_weight * cap

The ``compute_score`` function is the custom_reward_function entry point consumed
by ``NaiveRewardManager``.  It expects ``extra_info["caption_response"]`` to be
the decoded text of the second rollout response, injected by the training loop
(before balance_batch) after the second generation completes.
``compute_caption_reward`` is called here so that all scoring logic lives in
this file rather than in the trainer.
"""

import math
import os
import re
from datetime import datetime
from typing import Optional
import Levenshtein
from verl.utils.reward_score.polar_client import get_reward_client
from math_verify import parse as math_parse, verify as math_verify
from mathruler.grader import grade_answer
import torch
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




# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def compute_format_reward(response_str: str) -> float:
    """Return 1.0 if the response strictly follows <info>…<think>…<answer>… format."""
    pattern = re.compile(
        r"<info>.*?</info>\s*<think>.*?</think>\s*<answer>.*?</answer>",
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

def compute_polar_reward(
    prompt: str,
    reference: str,
    output: str,
    sigmoid_bias: float = -6.28,
    sigmoid_t: float = 1.0,
    server_address: str = None,
    server_type: str = None,
    model_path: str = None,
) -> float:
    """Call POLAR-7B and map the raw score to [0, 1] via shifted sigmoid.

    sigmoid(x) = 1 / (1 + exp(-(x - bias) / T))
    """
    try:
        client_kwargs = {k: v for k, v in {
            "server_address": server_address,
            "server_type": server_type,
            "model_path": model_path,
        }.items() if v is not None}
        client = get_reward_client(**client_kwargs)
        scores = client([{"prompt": prompt, "reference": reference, "output": output}])
        if scores is None:
            raise ValueError("reward client returned None")
        raw = scores[0]
        return 1.0 / (1.0 + math.exp(-(raw - sigmoid_bias) / sigmoid_t))
    except Exception as e:
        print(f"[POLAR] reward request failed: {e}")
        return 0.0

def _math_equivalent(gt: str, pred: str) -> bool:
    """
    Use math_verify to perform symbolic equivalence checking; if it fails (exceptions, etc.),
    fall back to grade_answer.
    """
    try:
        return bool(math_verify(math_parse(gt), math_parse(pred)))
    except Exception:
        return grade_answer(pred, gt)


def compute_accuracy_reward(ans: str, gt_ans: str, **kwargs) -> float:
    # logic for compute caption-based accuracy reward
    if ans == "Hacking Sample" or ans == "Non-discriptive":
        return 0.0

    problem_type = kwargs.get("problem_type")
    try:
        ptype = (problem_type or "").lower()
        # dtype = (data_type or "").lower()
        gt = gt_ans or ""

        # ------ Pure QA type ------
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
            polar_prompt = kwargs.get("polar_prompt", "")
            return compute_polar_reward(
                polar_prompt, gt, ans,
                sigmoid_bias=kwargs.get("polar_sigmoid_bias", -6.28),
                sigmoid_t=kwargs.get("polar_sigmoid_t", 1.0),
                server_address=kwargs.get("polar_server_address"),
                server_type=kwargs.get("polar_server_type"),
                model_path=kwargs.get("polar_model_path"),
            )

        if ptype == "math":
            return 1.0 if _math_equivalent(gt, ans) else 0.0
        else:
            if is_number(gt):
                ans = extract_numbers(ans)
                reward = 1.0 if ans == float(
                    gt) else 0.0
            else:
                reward = 1.0 if ans.lower() == gt.lower() else 0.0
    except Exception as e:
        print(
            f"Error in reward_fn for problem_type '{problem_type}': {e}")
        reward = 0.0

    return reward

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

    # Extract and clean question for POLAR (strip leading <image> tag if present)
    question = (extra_info or {}).get("question", "")
    question = question.replace("<image>", "").strip()

    acc = compute_accuracy_reward(extracted_solution, extracted_gt, problem_type=problem_type, polar_prompt=question, **kwargs)
    fmt = compute_format_reward(solution_str)

    caption_response = (extra_info or {}).get("caption_response", "")
    cap = compute_accuracy_reward(caption_response, extracted_gt, problem_type=problem_type, polar_prompt=question, **kwargs) if caption_response else 0.0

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