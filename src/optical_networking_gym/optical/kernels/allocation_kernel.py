from __future__ import annotations

import numpy as np


def candidate_starts_array(
    available_slots: np.ndarray, required_slots: int, segment_ends: np.ndarray | None = None
) -> np.ndarray:
    """Start slots at which ``required_slots`` free slots and a guard slot fit, in
    increasing order. A block that reaches the end of the grid needs no guard slot.

    ``segment_ends`` holds the increasing ends (exclusive) of the parts of the grid that
    a block cannot leave, such as the cores of a fibre; the last one is the end of the
    grid. Each of them counts as the end of a grid. ``None``: one part.
    """
    if required_slots <= 0:
        raise ValueError("required_slots must be positive")
    free_slots = np.asarray(available_slots, dtype=np.bool_)
    if free_slots.ndim != 1:
        raise ValueError("available_slots must be a 1D array")

    total_slots = free_slots.size
    ends = [total_slots]
    if segment_ends is not None:
        ends = np.asarray(segment_ends, dtype=np.int32).tolist()
        if not ends or ends[-1] != total_slots:
            raise ValueError("the last segment must end at the end of the grid")
    candidates: list[int] = []
    segment_start = 0

    for segment_end in ends:
        run_start = -1
        for slot_index in range(segment_start, segment_end):
            if free_slots[slot_index]:
                if run_start < 0:
                    run_start = slot_index
                continue

            if run_start >= 0:
                block_end = slot_index
                block_length = block_end - run_start
                min_block_length = required_slots + 1
                if block_length >= min_block_length:
                    last_candidate = block_end - min_block_length
                    candidates.extend(range(run_start, last_candidate + 1))
                run_start = -1

        if run_start >= 0:
            block_end = segment_end
            block_length = block_end - run_start
            min_block_length = required_slots
            if block_length >= min_block_length:
                last_candidate = block_end - min_block_length
                candidates.extend(range(run_start, last_candidate + 1))
        segment_start = segment_end

    return np.asarray(candidates, dtype=np.int32)


def block_is_free(
    slot_allocation: np.ndarray,
    link_indices: np.ndarray,
    slot_start: int,
    slot_end_exclusive: int,
) -> bool:
    slots = np.asarray(slot_allocation, dtype=np.int32)
    indices = np.asarray(link_indices, dtype=np.intp)
    for link_index in indices:
        for slot_index in range(slot_start, slot_end_exclusive):
            if slots[link_index, slot_index] != -1:
                return False
    return True


def fill_range(
    slot_allocation: np.ndarray,
    link_indices: np.ndarray,
    slot_start: int,
    slot_end_exclusive: int,
    value: int,
) -> None:
    slots = np.asarray(slot_allocation, dtype=np.int32)
    indices = np.asarray(link_indices, dtype=np.intp)
    for link_index in indices:
        slots[link_index, slot_start:slot_end_exclusive] = value
