"""Tests for order / ocr / math branches in compute_accuracy_reward.

Usage:
    /root/miniconda3/envs/my_env/bin/python -m pytest tests/rqli_test/test_reward_order_ocr_math.py -v
    # or run directly:
    /root/miniconda3/envs/my_env/bin/python tests/rqli_test/test_reward_order_ocr_math.py
"""

import importlib.util
import os
import random
import re

import pytest

# ---------------------------------------------------------------------------
# Load the reward module without triggering verl.__init__ (avoids ray dep)
# ---------------------------------------------------------------------------
_MODULE_PATH = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir,
    "verl", "utils", "reward_score", "two_rollout_reward.py",
)
_spec = importlib.util.spec_from_file_location("two_rollout_reward", _MODULE_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
compute_accuracy_reward = _mod.compute_accuracy_reward


# ===================================================================
# ORDER tests (50)
# ===================================================================

ORDER_EXACT = [
    # (answer, ground_truth, expected_reward, description)
    # --- exact match ---
    ("0-2-3-1", "0-2-3-1", 1.0, "exact 4-elem"),
    ("3-1-2", "3-1-2", 1.0, "exact 3-elem"),
    ("2-0", "2-0", 1.0, "exact 2-elem"),
    ("1-0-3-2", "1-0-3-2", 1.0, "exact 4-elem #2"),
    ("0-1", "0-1", 1.0, "exact 2-elem #2"),
    ("2-1-3-0", "2-1-3-0", 1.0, "exact 4-elem #3"),
    ("1-2-0", "1-2-0", 1.0, "exact 3-elem #2"),
    ("3-0-1-2", "3-0-1-2", 1.0, "exact 4-elem #4"),
    # --- alternative separators ---
    ("0, 2, 3, 1", "0-2-3-1", 1.0, "comma+space"),
    ("0 2 3 1", "0-2-3-1", 1.0, "space sep"),
    ("0,2,3,1", "0-2-3-1", 1.0, "comma no space"),
    ("0;2;3;1", "0-2-3-1", 1.0, "semicolon"),
    ("0->2->3->1", "0-2-3-1", 1.0, "arrow sep"),
    ("  0 - 2 - 3 - 1  ", "0-2-3-1", 1.0, "spaces around dashes"),
    ("1, 0", "1-0", 1.0, "comma 2-elem"),
    ("3 1 2", "3-1-2", 1.0, "space 3-elem"),
    # --- extra surrounding text ---
    ("The order is 0-2-3-1.", "0-2-3-1", 1.0, "prefix text"),
    ("Answer: 3-1-2-0", "3-1-2-0", 1.0, "Answer: prefix"),
    ("I think it's 2-0-1", "2-0-1", 1.0, "sentence wrap"),
    # --- wrong order ---
    ("0-3-2-1", "0-2-3-1", 0.0, "swapped 4-elem"),
    ("2-1-3", "3-1-2", 0.0, "swapped 3-elem"),
    ("1-0-2-3", "0-1-2-3", 0.0, "swap first two"),
    ("3-2-0-1", "3-0-2-1", 0.0, "swap mid"),
    ("0-1", "1-0", 0.0, "reversed 2-elem"),
    ("2-0-1", "0-2-1", 0.0, "rotated 3-elem"),
    ("1-3-0-2", "2-3-0-1", 0.0, "all diff"),
    ("3-2-1-0", "0-1-2-3", 0.0, "fully reversed 4-elem"),
    # --- missing / extra elements ---
    ("0-2-3", "0-2-3-1", 0.0, "missing last"),
    ("2-3-1", "0-2-3-1", 0.0, "missing first"),
    ("0-2", "0-2-3", 0.0, "missing 3-elem"),
    ("0-2-3-1-5", "0-2-3-1", 0.0, "extra element"),
    ("0-2-3-1-0", "0-2-3-1", 0.0, "dup element"),
    ("1", "1-0", 0.0, "only one digit"),
    # --- degenerate inputs ---
    ("", "0-2-3-1", 0.0, "empty"),
    ("abc", "3-1-2", 0.0, "no digits"),
    ("I dont know", "2-0-1", 0.0, "refusal"),
    ("None", "1-0", 0.0, "None string"),
    ("N/A", "0-1-2", 0.0, "N/A"),
]


def _gen_random_order_tests(n, seed=42):
    """Generate additional random order test cases."""
    rng = random.Random(seed)
    tests = []
    while len(tests) < n:
        k = rng.choice([2, 3, 4])
        seq = list(range(k))
        rng.shuffle(seq)
        gt = "-".join(map(str, seq))
        if rng.random() < 0.5:
            tests.append((gt, gt, 1.0, f"rand correct {gt}"))
        else:
            wrong = list(seq)
            i, j = rng.sample(range(k), 2)
            wrong[i], wrong[j] = wrong[j], wrong[i]
            if wrong == seq:
                wrong[0], wrong[1] = wrong[1], wrong[0]
            tests.append(("-".join(map(str, wrong)), gt, 0.0, f"rand wrong vs {gt}"))
    return tests


ORDER_CASES = ORDER_EXACT + _gen_random_order_tests(50 - len(ORDER_EXACT))
assert len(ORDER_CASES) >= 50


@pytest.mark.parametrize("ans,gt,expected,desc", ORDER_CASES[:50], ids=[c[3] for c in ORDER_CASES[:50]])
def test_order(ans, gt, expected, desc):
    result = compute_accuracy_reward(ans, gt, problem_type="order")
    assert result == expected, f"[{desc}] ans={ans!r}, gt={gt!r}: expected {expected}, got {result}"


# ===================================================================
# OCR tests (50)
# ===================================================================

OCR_CASES_EXACT = [
    # (answer, ground_truth, expected_reward_or_None, description)
    # None means: just check result is in [0, 1] (partial match)
    # --- exact matches ---
    ("Performance", "Performance", 1.0, "exact single"),
    ("GTOR", "GTOR", 1.0, "exact short"),
    ("Hello World", "Hello World", 1.0, "exact 2-word"),
    ("123 Main Street", "123 Main Street", 1.0, "exact addr"),
    ("cafe", "cafe", 1.0, "exact lowercase"),
    ("apple", "apple", 1.0, "single exact 1"),
    ("STOP", "STOP", 1.0, "single exact 2"),
    ("EXIT", "EXIT", 1.0, "single exact 3"),
    ("2024", "2024", 1.0, "single exact 4"),
    ("OK", "OK", 1.0, "single exact 5"),
    ("and that they will begin recording", "and that they will begin recording", 1.0, "multi exact"),
    # --- special chars exact ---
    ("...period.", "...period.", 1.0, "punctuation"),
    ("100%", "100%", 1.0, "percent"),
    ("49.99", "49.99", 1.0, "price"),
    ("Dr. Smith", "Dr. Smith", 1.0, "title"),
    ("C++", "C++", 1.0, "plus plus"),
    ("info@test.com", "info@test.com", 1.0, "email"),
    ("2024-01-15", "2024-01-15", 1.0, "date"),
    ("(555) 123-4567", "(555) 123-4567", 1.0, "phone"),
    # --- long exact ---
    (
        "and that they will begin recording their next album in August 2016 On January 1",
        "and that they will begin recording their next album in August 2016 On January 1",
        1.0,
        "long exact",
    ),
    # --- empty / completely wrong ---
    ("", "Hello World", 0.0, "empty"),
    ("xyz abc", "Hello World", 0.0, "all wrong 2w"),
    ("aaa bbb ccc", "xxx yyy zzz", 0.0, "all wrong 3w"),
    # --- single word wrong ---
    ("Performanc", "Performance", 0.0, "single typo"),
    ("apple", "orange", 0.0, "single diff"),
    # --- partial matches (check [0,1]) ---
    ("Hello", "Hello World", None, "partial miss"),
    ("Hello World Extra", "Hello World", None, "extra word"),
    ("hello world", "Hello World", None, "case diff"),
    ("the quick brown fox jump", "the quick brown fox jumps", None, "near perfect"),
    (
        "and that they will begin recording their next album in August 2016 On January 2",
        "and that they will begin recording their next album in August 2016 On January 1",
        None,
        "long 1 diff",
    ),
]


def _gen_random_ocr_tests(n, seed=42):
    rng = random.Random(seed)
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "red", "blue"]
    tests = []
    while len(tests) < n:
        k = rng.randint(2, 6)
        gt_w = rng.sample(words, k)
        gt = " ".join(gt_w)
        if rng.random() < 0.4:
            tests.append((gt, gt, 1.0, f"rand {k}w exact"))
        else:
            aw = list(gt_w)
            aw[rng.randint(0, len(aw) - 1)] = "WRONG"
            tests.append((" ".join(aw), gt, None, f"rand {k}w 1wrong"))
    return tests


OCR_CASES = OCR_CASES_EXACT + _gen_random_ocr_tests(50 - len(OCR_CASES_EXACT))
assert len(OCR_CASES) >= 50


@pytest.mark.parametrize("ans,gt,expected,desc", OCR_CASES[:50], ids=[c[3] for c in OCR_CASES[:50]])
def test_ocr(ans, gt, expected, desc):
    result = compute_accuracy_reward(ans, gt, problem_type="ocr")
    if expected is None:
        assert 0.0 <= result <= 1.0, f"[{desc}] result={result} not in [0,1]"
    else:
        assert abs(result - expected) < 0.05, f"[{desc}] expected {expected}, got {result:.4f}"


# ===================================================================
# MATH tests (50)
# ===================================================================

MATH_CASES_EXACT = [
    # --- simple integers ---
    ("7", "$$7$$", 1.0, "int 7"),
    ("42", "$$42$$", 1.0, "int 42"),
    ("0", "$$0$$", 1.0, "zero"),
    ("-3", "$$-3$$", 1.0, "negative"),
    ("3.14", "$$3.14$$", 1.0, "decimal"),
    ("100", "$$100$$", 1.0, "hundred"),
    # --- fractions ---
    (r"\frac{75}{16}", r"$$\dfrac{75}{16}$$", 1.0, "dfrac vs frac"),
    (r"\frac{1}{2}", r"$$\frac{1}{2}$$", 1.0, "simple frac"),
    ("0.5", r"$$\frac{1}{2}$$", 1.0, "decimal eq frac"),
    # --- multiple choice (Wemath style) ---
    ("C", "$$C$$", 1.0, "MC C"),
    ("A", "$$A$$", 1.0, "MC A"),
    ("B", "$$B$$", 1.0, "MC B"),
    ("D", "$$D$$", 1.0, "MC D"),
    # --- wrapped answers ---
    ("$$7$$", "$$7$$", 1.0, "both wrapped"),
    ("$7$", "$$7$$", 1.0, "single dollar"),
    # --- wrong ---
    ("8", "$$7$$", 0.0, "wrong int"),
    ("A", "$$B$$", 0.0, "wrong MC"),
    ("3.15", "$$3.14$$", 0.0, "wrong decimal"),
    ("", "$$7$$", 0.0, "empty"),
    # --- latex expressions ---
    (r"2\sqrt{3}", r"$$2\sqrt{3}$$", 1.0, "sqrt"),
    (r"x^2", r"$$x^2$$", 1.0, "power"),
    (r"\pi", r"$$\pi$$", 1.0, "pi"),
    # --- numeric equivalence ---
    ("0.25", r"$$\frac{1}{4}$$", 1.0, "decimal eq 1/4"),
    ("3567", "$$3567$$", 1.0, "plain number"),
    ("37 20", "$$37 20$$", 1.0, "MMK12 space style"),
    # --- blocked inputs ---
    ("Hacking Sample", "$$7$$", 0.0, "hacking blocked"),
    ("Non-discriptive", "$$7$$", 0.0, "nondesc blocked"),
    # --- near misses ---
    ("6.99", "$$7$$", 0.0, "close not equal"),
    ("71", "$$7$$", 0.0, "digit append"),
]


def _gen_random_math_tests(n, seed=42):
    rng = random.Random(seed)
    tests = []
    while len(tests) < n:
        num = rng.randint(1, 999)
        gt = f"$${num}$$"
        if rng.random() < 0.5:
            tests.append((str(num), gt, 1.0, f"correct {num}"))
        else:
            wrong = num + rng.choice([1, -1, 10, -10])
            tests.append((str(wrong), gt, 0.0, f"wrong {num} vs {wrong}"))
    return tests


MATH_CASES = MATH_CASES_EXACT + _gen_random_math_tests(50 - len(MATH_CASES_EXACT))
assert len(MATH_CASES) >= 50


@pytest.mark.parametrize("ans,gt,expected,desc", MATH_CASES[:50], ids=[c[3] for c in MATH_CASES[:50]])
def test_math(ans, gt, expected, desc):
    result = compute_accuracy_reward(ans, gt, problem_type="math")
    assert abs(result - expected) < 0.01, f"[{desc}] ans={ans!r}, gt={gt!r}: expected {expected}, got {result:.4f}"


# ===================================================================
# Run standalone
# ===================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("ORDER TESTS")
    print("=" * 70)
    order_pass = 0
    for i, (ans, gt, expected, desc) in enumerate(ORDER_CASES[:50]):
        result = compute_accuracy_reward(ans, gt, problem_type="order")
        ok = result == expected
        order_pass += ok
        if not ok:
            print(f"  FAIL #{i+1} [{desc}]: ans={ans!r}, gt={gt!r}, expected={expected}, got={result}")
    print(f"ORDER: {order_pass}/50 passed\n")

    print("=" * 70)
    print("OCR TESTS")
    print("=" * 70)
    ocr_pass = 0
    for i, (ans, gt, expected, desc) in enumerate(OCR_CASES[:50]):
        result = compute_accuracy_reward(ans, gt, problem_type="ocr")
        if expected is None:
            ok = 0.0 <= result <= 1.0
        else:
            ok = abs(result - expected) < 0.05
        ocr_pass += ok
        if not ok:
            print(f"  FAIL #{i+1} [{desc}]: ans={ans!r}, gt={gt!r}, expected={expected}, got={result:.4f}")
    print(f"OCR: {ocr_pass}/50 passed\n")

    print("=" * 70)
    print("MATH TESTS")
    print("=" * 70)
    math_pass = 0
    for i, (ans, gt, expected, desc) in enumerate(MATH_CASES[:50]):
        result = compute_accuracy_reward(ans, gt, problem_type="math")
        ok = abs(result - expected) < 0.01
        math_pass += ok
        if not ok:
            print(f"  FAIL #{i+1} [{desc}]: ans={ans!r}, gt={gt!r}, expected={expected}, got={result:.4f}")
    print(f"MATH: {math_pass}/50 passed\n")

    print("=" * 70)
    print(f"SUMMARY: ORDER {order_pass}/50, OCR {ocr_pass}/50, MATH {math_pass}/50")
    print("=" * 70)