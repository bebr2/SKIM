from __future__ import annotations

import random


def pick_ks_for_case(k_values: list[int], strategy: str) -> list[int]:
    if not k_values:
        raise ValueError("k_values is empty")

    sorted_k = sorted({int(k) for k in k_values})

    if strategy == "multi_k_per_case":
        return sorted_k

    if strategy in {"random_k", "random"}:
        return [random.choice(sorted_k)]

    raise ValueError(f"Unknown k strategy: {strategy}")
