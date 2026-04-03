"""Tests for FixedRatioSampler."""

import sys
import os
import numpy as np
import torch
from collections import Counter
from omegaconf import OmegaConf

# Ensure verl is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import datasets as hf_datasets
from verl.utils.dataset.fixed_ratio_sampler import FixedRatioSampler


class FakeDataset:
    """Mimics RLHFDataset with a .dataframe that has a 'data_source' column."""

    def __init__(self, sources: list[str]):
        self.dataframe = hf_datasets.Dataset.from_dict({"data_source": sources})

    def __len__(self):
        return len(self.dataframe)


def make_config(ratios: dict, batch_size: int = 32, seed: int = 42) -> OmegaConf:
    return OmegaConf.create({
        "train_batch_size": batch_size,
        "seed": seed,
        "sampler": {
            "class_path": None,
            "class_name": None,
            "ratios": ratios,
        },
    })


def test_basic_ratio():
    """Each batch should contain exactly the configured ratio of each source."""
    # Create dataset: 500 A, 300 B, 200 C = 1000 total
    sources = ["A"] * 500 + ["B"] * 300 + ["C"] * 200
    dataset = FakeDataset(sources)
    config = make_config({"A": 0.5, "B": 0.3, "C": 0.2}, batch_size=100)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)

    # Draw 10 batches
    it = iter(sampler)
    for batch_idx in range(10):
        batch_indices = [next(it) for _ in range(100)]
        batch_sources = [sources[i] for i in batch_indices]
        counts = Counter(batch_sources)
        assert counts["A"] == 50, f"Batch {batch_idx}: A count={counts['A']}, expected 50"
        assert counts["B"] == 30, f"Batch {batch_idx}: B count={counts['B']}, expected 30"
        assert counts["C"] == 20, f"Batch {batch_idx}: C count={counts['C']}, expected 20"

    print("PASSED: test_basic_ratio")


def test_reshuffle_on_exhaustion():
    """When a source's sub_pool is exhausted, it should reshuffle and continue."""
    # Small source: only 10 items, but we take 5 per batch → exhausted every 2 batches
    sources = ["A"] * 10 + ["B"] * 100
    dataset = FakeDataset(sources)
    config = make_config({"A": 0.5, "B": 0.5}, batch_size=10)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)

    it = iter(sampler)
    all_a_indices = []
    for batch_idx in range(6):  # 6 batches = 30 A-samples, but only 10 unique A items
        batch_indices = [next(it) for _ in range(10)]
        a_indices = [i for i in batch_indices if sources[i] == "A"]
        all_a_indices.extend(a_indices)
        assert len(a_indices) == 5, f"Batch {batch_idx}: A count={len(a_indices)}, expected 5"

    # We drew 30 A-indices from only 10 unique A items → must have repeats
    unique_a = set(all_a_indices)
    assert len(unique_a) <= 10, f"Expected ≤10 unique A indices, got {len(unique_a)}"
    # But they should not all be in the same order (reshuffled at least once)
    # Check that we used all 10 A items (with 30 draws, very likely)
    assert len(unique_a) == 10, f"Expected all 10 unique A indices used, got {len(unique_a)}"

    print("PASSED: test_reshuffle_on_exhaustion")


def test_all_indices_valid():
    """All yielded indices should be valid indices into the dataset."""
    sources = ["X"] * 50 + ["Y"] * 50
    dataset = FakeDataset(sources)
    config = make_config({"X": 0.6, "Y": 0.4}, batch_size=20)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)

    it = iter(sampler)
    for _ in range(50):
        batch_indices = [next(it) for _ in range(20)]
        for idx in batch_indices:
            assert 0 <= idx < len(dataset), f"Index {idx} out of range [0, {len(dataset)})"

    print("PASSED: test_all_indices_valid")


def test_indices_map_to_correct_source():
    """Indices drawn for source A must actually point to rows where data_source=='A'."""
    sources = ["A"] * 200 + ["B"] * 300
    dataset = FakeDataset(sources)
    config = make_config({"A": 0.4, "B": 0.6}, batch_size=50)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)

    it = iter(sampler)
    for batch_idx in range(20):
        batch_indices = [next(it) for _ in range(50)]
        batch_sources = [sources[i] for i in batch_indices]
        counts = Counter(batch_sources)
        assert counts["A"] == 20, f"Batch {batch_idx}: A={counts['A']}, expected 20"
        assert counts["B"] == 30, f"Batch {batch_idx}: B={counts['B']}, expected 30"

    print("PASSED: test_indices_map_to_correct_source")


def test_largest_remainder_rounding():
    """When ratios don't divide evenly, largest-remainder should handle it."""
    sources = ["A"] * 100 + ["B"] * 100 + ["C"] * 100
    dataset = FakeDataset(sources)
    # 0.33 * 10 = 3.3 each → floor=3 each = 9, deficit=1 → one gets 4
    config = make_config({"A": 0.33, "B": 0.33, "C": 0.34}, batch_size=10)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)
    total = sum(sampler.counts_per_batch.values())
    assert total == 10, f"Counts per batch sum to {total}, expected 10"

    # Verify actual batches
    it = iter(sampler)
    for batch_idx in range(5):
        batch_indices = [next(it) for _ in range(10)]
        batch_sources = [sources[i] for i in batch_indices]
        counts = Counter(batch_sources)
        assert sum(counts.values()) == 10

    print("PASSED: test_largest_remainder_rounding")


def test_ratio_normalization():
    """Ratios that don't sum to 1 should be auto-normalized."""
    sources = ["A"] * 100 + ["B"] * 100
    dataset = FakeDataset(sources)
    config = make_config({"A": 3, "B": 7}, batch_size=20)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)
    assert sampler.counts_per_batch["A"] == 6  # 3/10 * 20 = 6
    assert sampler.counts_per_batch["B"] == 14  # 7/10 * 20 = 14

    print("PASSED: test_ratio_normalization")


def test_missing_source_in_ratios_is_excluded():
    """Sources not in ratios should simply not be sampled."""
    sources = ["A"] * 100 + ["B"] * 100 + ["C"] * 100
    dataset = FakeDataset(sources)
    # Only configure A and B, ignore C
    config = make_config({"A": 0.5, "B": 0.5}, batch_size=20)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)

    it = iter(sampler)
    for batch_idx in range(10):
        batch_indices = [next(it) for _ in range(20)]
        batch_sources = [sources[i] for i in batch_indices]
        counts = Counter(batch_sources)
        assert "C" not in counts, f"Batch {batch_idx}: C should not appear, got {counts.get('C', 0)}"
        assert counts["A"] == 10
        assert counts["B"] == 10

    print("PASSED: test_missing_source_in_ratios_is_excluded")


def test_invalid_ratio_key_raises():
    """A ratio key not found in the dataset should raise ValueError."""
    sources = ["A"] * 100
    dataset = FakeDataset(sources)
    config = make_config({"A": 0.5, "NONEXISTENT": 0.5}, batch_size=10)

    try:
        FixedRatioSampler(data_source=dataset, data_config=config)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "NONEXISTENT" in str(e)

    print("PASSED: test_invalid_ratio_key_raises")


def test_state_dict_exact_resume():
    """After save/load state_dict, the sampler should produce the exact same sequence."""
    sources = ["A"] * 200 + ["B"] * 300
    dataset = FakeDataset(sources)
    config = make_config({"A": 0.4, "B": 0.6}, batch_size=50, seed=123)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)
    it = iter(sampler)

    # Draw 5 batches (250 indices)
    pre_checkpoint = [next(it) for _ in range(250)]

    # Save state
    saved_state = sampler.state_dict()

    # Draw 3 more batches (150 indices) — these are the "ground truth" post-checkpoint
    post_checkpoint_expected = [next(it) for _ in range(150)]

    # Create a fresh sampler and restore state
    sampler2 = FixedRatioSampler(data_source=dataset, data_config=config)
    sampler2.load_state_dict(saved_state)
    it2 = iter(sampler2)

    # Draw 3 batches — should match exactly
    post_checkpoint_actual = [next(it2) for _ in range(150)]

    assert post_checkpoint_actual == post_checkpoint_expected, (
        "Resumed sampler did not produce the same index sequence"
    )

    print("PASSED: test_state_dict_exact_resume")


def test_state_dict_ratios_preserved():
    """After resume, batch composition ratios must still be correct."""
    sources = ["X"] * 100 + ["Y"] * 100 + ["Z"] * 100
    dataset = FakeDataset(sources)
    config = make_config({"X": 0.5, "Y": 0.3, "Z": 0.2}, batch_size=20, seed=99)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)
    it = iter(sampler)

    # Draw 7 batches then checkpoint
    for _ in range(140):
        next(it)
    saved_state = sampler.state_dict()

    # Restore
    sampler2 = FixedRatioSampler(data_source=dataset, data_config=config)
    sampler2.load_state_dict(saved_state)
    it2 = iter(sampler2)

    # Verify next 10 batches have correct ratios
    for batch_idx in range(10):
        batch_indices = [next(it2) for _ in range(20)]
        batch_sources = [sources[i] for i in batch_indices]
        counts = Counter(batch_sources)
        assert counts["X"] == 10, f"Batch {batch_idx}: X={counts['X']}, expected 10"
        assert counts["Y"] == 6, f"Batch {batch_idx}: Y={counts['Y']}, expected 6"
        assert counts["Z"] == 4, f"Batch {batch_idx}: Z={counts['Z']}, expected 4"

    print("PASSED: test_state_dict_ratios_preserved")


def test_state_dict_serializable():
    """state_dict should be torch.save/load compatible (same as verl checkpoint)."""
    import tempfile
    sources = ["A"] * 50 + ["B"] * 50
    dataset = FakeDataset(sources)
    config = make_config({"A": 0.5, "B": 0.5}, batch_size=10)

    sampler = FixedRatioSampler(data_source=dataset, data_config=config)
    it = iter(sampler)
    for _ in range(30):
        next(it)

    state = sampler.state_dict()

    # Save and reload via torch
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save(state, f.name)
        loaded_state = torch.load(f.name, weights_only=False)

    # Restore from loaded state
    sampler2 = FixedRatioSampler(data_source=dataset, data_config=config)
    sampler2.load_state_dict(loaded_state)

    # Should not crash, and should produce valid batches
    it2 = iter(sampler2)
    batch = [next(it2) for _ in range(10)]
    assert len(batch) == 10
    for idx in batch:
        assert 0 <= idx < 100

    print("PASSED: test_state_dict_serializable")


if __name__ == "__main__":
    test_basic_ratio()
    test_reshuffle_on_exhaustion()
    test_all_indices_valid()
    test_indices_map_to_correct_source()
    test_largest_remainder_rounding()
    test_ratio_normalization()
    test_missing_source_in_ratios_is_excluded()
    test_invalid_ratio_key_raises()
    test_state_dict_exact_resume()
    test_state_dict_ratios_preserved()
    test_state_dict_serializable()
    print("\n=== ALL TESTS PASSED ===")
