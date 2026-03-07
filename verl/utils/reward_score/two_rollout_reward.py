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

import re
from datetime import datetime
from math_verify import parse, verify
from rouge_score import rouge_scorer
import Levenshtein

def extract_answer(text):
    pattern = r'<answer>(.*?)</answer>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

def extract_option(text):
    pattern = r'<option>(.*?)</option>'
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

def anls(reference, hypothesis):
    distance = Levenshtein.distance(reference, hypothesis)
    max_length = max(len(reference), len(hypothesis))
    similarity = 1 - (distance / max_length)

    return similarity

def compute_rouge_score(reference, hypothesis, use_stemmer=True):
    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], use_stemmer=use_stemmer)
    scores = scorer.score(reference, hypothesis)
    average_fmeasure = (
        scores['rouge1'].fmeasure + scores['rouge2'].fmeasure + scores['rougeL'].fmeasure) / 3
    return average_fmeasure


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def extract_tag_content(text: str, tag: str) -> str:
    """Return the text inside the first occurrence of <tag>…</tag>, or ''."""
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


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


def compute_accuracy_reward(output_ans: str, gt_ans: str, **kwargs) -> float:
    question_type = "numerical"
    try:
        # gt_ans = extract_answer(solution)
        if question_type == "OCR":
            if is_number(gt_ans):
                output_ans = extract_numbers(output_ans)
                reward = 1.0 if output_ans == float(
                    gt_ans) else 0.0
            else:
                reward = anls(gt_ans.lower(),
                                output_ans.lower())
                reward = max(0.0, min(1.0, reward))
        elif question_type == "free-form":
            score = compute_rouge_score(gt_ans, output_ans)
            reward = max(0.0, min(1.0, score))
        else:
            if is_number(gt_ans):
                output_ans = extract_numbers(output_ans)
                reward = 1.0 if output_ans == float(
                    gt_ans) else 0.0
            else:
                reward = 1.0 if output_ans.lower() == gt_ans.lower() else 0.0
    except Exception as e:
        print(
            f"Error in reward_fn for question_type '{question_type}': {e}")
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
    acc = compute_accuracy_reward(extracted_solution, extracted_gt)
    fmt = compute_format_reward(solution_str)

    caption_response = (extra_info or {}).get("caption_response", "")
    cap = compute_accuracy_reward(caption_response, extracted_gt) if caption_response else 0.0

    score = accuracy_weight * acc + format_weight * fmt + caption_weight * cap

    return {
        "score": score,
        "acc": acc,
        "accuracy_reward": acc,
        "format_reward": fmt,
        "caption_reward": cap,
    }
