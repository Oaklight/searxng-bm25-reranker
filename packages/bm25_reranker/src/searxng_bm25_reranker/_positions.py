"""SearXNG position rewriting shared by the rerankers.

Only ``positions`` and ``priority`` survive ``ResultContainer.close()``;
``score`` is recalculated.  Positions must be positive integers and the list
length must stay intact because SearXNG multiplies by ``len(positions)``.
"""

from __future__ import annotations

import typing as t


def rewrite_positions(results: list[t.Any], order: list[int]) -> None:
    """Give every result a fresh, contiguous position.

    Results absent from ``order`` keep their relative order below the ranked
    ones. ``len(positions)`` is preserved because SearXNG multiplies weight by
    it, which is how a result found by several engines keeps its boost.
    """
    new_positions = {idx: pos for pos, idx in enumerate(order, start=1)}
    next_position = len(new_positions) + 1

    for i, r in enumerate(results):
        old = r["positions"] or []
        count = max(len(old), 1)
        if i in new_positions:
            r["positions"] = [new_positions[i]] * count
        else:
            r["positions"] = [next_position] * count
            next_position += 1
