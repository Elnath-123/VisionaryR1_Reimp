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


def compute_accuracy_reward(response_str: str, ground_truth: str) -> float:
    """Extract <answer> content and compare to ground_truth with mathruler."""
    try:
        from mathruler.grader import grade_answer
    except ImportError:
        return 0.0
    answer = extract_tag_content(response_str, "answer")
    if not answer:
        return 0.0
    return 1.0 if grade_answer(answer, ground_truth) else 0.0


def compute_caption_reward(response_str: str, ground_truth: str) -> float:
    """Check whether the second-rollout response correctly answers the question."""
    try:
        from mathruler.grader import grade_answer
    except ImportError:
        return 0.0
    resp = response_str.strip()
    if resp == "Hacking Sample":
        return 0.0
    return 1.0 if grade_answer(resp, ground_truth) else 0.0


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
        solution_str: Decoded response string from the main rollout.
        ground_truth: Ground-truth answer string.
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
    acc = compute_accuracy_reward(solution_str, ground_truth)
    fmt = compute_format_reward(solution_str)

    caption_response = (extra_info or {}).get("caption_response", "")
    cap = compute_caption_reward(caption_response, ground_truth) if caption_response else 0.0

    score = accuracy_weight * acc + format_weight * fmt + caption_weight * cap

    return {
        "score": score,
        "accuracy_reward": acc,
        "format_reward": fmt,
        "caption_reward": cap,
    }
