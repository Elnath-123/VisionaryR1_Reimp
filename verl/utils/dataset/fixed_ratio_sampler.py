import logging
from collections.abc import Sized
from typing import Any, Dict

import numpy as np
from omegaconf import DictConfig
from torchdata.stateful_dataloader import Stateful

from verl.experimental.dataset.sampler import AbstractSampler

logger = logging.getLogger(__name__)


class FixedRatioSampler(AbstractSampler, Stateful):
    """A sampler that draws fixed-ratio samples from each data source per batch.

    For each data source, it maintains a shuffled sub_pool of indices. When the
    sub_pool is exhausted, it reshuffles and starts over, cycling indefinitely.
    Each batch contains exactly ``round(ratio_i * batch_size)`` samples from
    source *i*, guaranteeing a deterministic composition per step.

    Config (read from ``data_config.sampler``):
        ratios (dict[str, float]): Mapping from data_source name to its
            proportion in each batch. Values must sum to 1.

    The total number of training steps should be controlled via
    ``trainer.total_training_steps`` in the training config.
    """

    def __init__(self, data_source: Sized, data_config: DictConfig):
        self.dataset = data_source
        self.data_config = data_config

        batch_size = data_config.train_batch_size
        ratios: dict = dict(data_config.sampler.ratios)
        seed = data_config.get("seed", None)

        # --- group dataset indices by data_source column ---
        all_sources = np.array(self.dataset.dataframe["data_source"])
        self.source_indices: dict[str, np.ndarray] = {}
        for name in sorted(set(all_sources)):
            self.source_indices[name] = np.where(all_sources == name)[0]

        # --- validate ratios ---
        for name in ratios:
            if name not in self.source_indices:
                raise ValueError(
                    f"Ratio key '{name}' not found in dataset. "
                    f"Available data_source values: {sorted(self.source_indices.keys())}"
                )

        ratio_sum = sum(ratios.values())
        if abs(ratio_sum - 1.0) > 1e-6:
            logger.warning(
                "Ratios sum to %.6f, normalizing to 1.0", ratio_sum
            )
            ratios = {k: v / ratio_sum for k, v in ratios.items()}

        # --- compute per-source sample count per batch ---
        # Use largest-remainder method to ensure counts sum to exactly batch_size.
        self.source_names = sorted(ratios.keys())
        raw_counts = {name: ratios[name] * batch_size for name in self.source_names}
        floor_counts = {name: int(np.floor(c)) for name, c in raw_counts.items()}
        remainders = {name: raw_counts[name] - floor_counts[name] for name in self.source_names}
        deficit = batch_size - sum(floor_counts.values())
        # give extra 1 to the sources with largest remainders
        top_names = sorted(remainders, key=lambda n: remainders[n], reverse=True)[:deficit]
        self.counts_per_batch: dict[str, int] = {
            name: floor_counts[name] + (1 if name in top_names else 0)
            for name in self.source_names
        }
        assert sum(self.counts_per_batch.values()) == batch_size, (
            f"Bug: counts {self.counts_per_batch} do not sum to {batch_size}"
        )

        self.batch_size = batch_size

        # --- log summary ---
        logger.info("FixedRatioSampler initialized:")
        for name in self.source_names:
            logger.info(
                "  %s: ratio=%.4f, count_per_batch=%d, pool_size=%d",
                name, ratios[name], self.counts_per_batch[name],
                len(self.source_indices[name]),
            )

        # --- per-source RNG and state ---
        base_seed = seed if seed is not None else 42
        self._rngs: dict[str, np.random.Generator] = {}
        self._pools: dict[str, np.ndarray] = {}
        self._pointers: dict[str, int] = {}
        for i, name in enumerate(self.source_names):
            rng = np.random.default_rng(base_seed + i)
            self._rngs[name] = rng
            self._pools[name] = rng.permutation(self.source_indices[name])
            self._pointers[name] = 0

        self._restored = False

        # RNG for shuffling indices within each batch
        self._batch_rng = np.random.default_rng(base_seed + len(self.source_names))

    def _draw(self, name: str, count: int) -> list[int]:
        """Draw *count* indices from *name*'s pool, reshuffling if needed."""
        result = []
        remaining = count
        while remaining > 0:
            pool = self._pools[name]
            ptr = self._pointers[name]
            available = len(pool) - ptr
            take = min(remaining, available)
            result.extend(pool[ptr: ptr + take].tolist())
            self._pointers[name] = ptr + take
            remaining -= take
            if self._pointers[name] >= len(pool):
                # reshuffle and reset pointer
                self._pools[name] = self._rngs[name].permutation(self.source_indices[name])
                self._pointers[name] = 0
        return result

    def __iter__(self):
        # Skip reshuffle if we just restored from checkpoint
        if self._restored:
            self._restored = False
        else:
            for name in self.source_names:
                self._pools[name] = self._rngs[name].permutation(self.source_indices[name])
                self._pointers[name] = 0

        total_samples = len(self)
        yielded = 0
        while yielded < total_samples:
            batch_indices = []
            for name in self.source_names:
                batch_indices.extend(self._draw(name, self.counts_per_batch[name]))
            # shuffle within the batch so sources are interleaved
            self._batch_rng.shuffle(batch_indices)
            for idx in batch_indices:
                yield idx
                yielded += 1
                if yielded >= total_samples:
                    break

    def state_dict(self) -> Dict[str, Any]:
        return {
            "rng_states": {
                name: self._rngs[name].bit_generator.state
                for name in self.source_names
            },
            "batch_rng_state": self._batch_rng.bit_generator.state,
            "pools": {
                name: self._pools[name].tolist()
                for name in self.source_names
            },
            "pointers": dict(self._pointers),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        for name in self.source_names:
            self._rngs[name].bit_generator.state = state_dict["rng_states"][name]
            self._pools[name] = np.array(state_dict["pools"][name])
            self._pointers[name] = state_dict["pointers"][name]
        self._batch_rng.bit_generator.state = state_dict["batch_rng_state"]
        self._restored = True

    def __len__(self) -> int:
        return self.batch_size * 1_000_000
