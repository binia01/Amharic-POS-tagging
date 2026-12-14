"""
Task 3: Viterbi decoding in log space, written from scratch (NumPy arrays only).

Finds   t_hat = argmax_t P(t | w) = argmax_t P(t, w)
(the two are equal because P(w) does not depend on t).

Indices here are 0-based: position 0 is the spec's i = 1.

1. Initialisation   delta_1(t) = log pi(t) + log B(t, w_1)
2. Recursion        delta_i(t) = max_t' [delta_{i-1}(t') + log A(t' -> t)] + log B(t, w_i)
                    psi_i(t)   = the t' that achieves the max (backpointer)
3. Termination      t_n* = argmax_t delta_n(t)
4. Backtracking     t_{i-1}* = psi_i(t_i*)   for i = n ... 2

Complexity: O(n * |T|^2) time (every position compares every pair of tags)
and O(n * |T|) memory (the delta and psi tables).

Why log space: a product of 40 probabilities around 1e-5 is about 1e-200,
close to the float64 underflow limit (about 1e-308); longer sentences reach
exactly 0.0. Sums of logs stay in a safe range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class ViterbiTrace:
    delta: np.ndarray          # (n, T) best log score of any path ending in tag t at position i
    psi: np.ndarray            # (n, T) backpointers; row 0 is unused
    path: List[int]            # best tag index at every position
    score: float               # log P(best tags, words) = max_t delta_n(t)


def initialise(log_pi: np.ndarray, log_B_first: np.ndarray) -> np.ndarray:
    """Step 1: delta_1(t) = log pi(t) + log B(t, w_1)."""
    return log_pi + log_B_first


def recursion_step(delta_prev: np.ndarray, log_A: np.ndarray,
                   log_B_col: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Step 2 for one position: returns (delta_i, psi_i).

    scores[t', t] = delta_{i-1}(t') + log A(t' -> t); the best t' for each t
    is the backpointer, and the emission of the current word is added after
    the max because it does not depend on t'.
    """
    scores = delta_prev[:, None] + log_A
    psi = scores.argmax(axis=0)
    delta = scores[psi, np.arange(log_A.shape[1])] + log_B_col
    return delta, psi


def terminate(delta_last: np.ndarray) -> Tuple[int, float]:
    """Step 3: the best final tag and the log probability of the best path."""
    best = int(delta_last.argmax())
    return best, float(delta_last[best])


def backtrack(psi: np.ndarray, last_tag: int) -> List[int]:
    """Step 4: follow the backpointers from the last position to the first."""
    path = [last_tag]
    for i in range(psi.shape[0] - 1, 0, -1):
        path.append(int(psi[i, path[-1]]))
    path.reverse()
    return path


def viterbi(observations: Sequence[int], log_pi: np.ndarray, log_A: np.ndarray,
            log_B: np.ndarray) -> ViterbiTrace:
    """Decode one sentence given as emission-column indices (unknown words -> <UNK> column)."""
    n, T = len(observations), len(log_pi)
    delta = np.empty((n, T))
    psi = np.zeros((n, T), dtype=int)

    delta[0] = initialise(log_pi, log_B[:, observations[0]])
    for i in range(1, n):
        delta[i], psi[i] = recursion_step(delta[i - 1], log_A, log_B[:, observations[i]])
    last, score = terminate(delta[n - 1])
    path = backtrack(psi, last)
    return ViterbiTrace(delta, psi, path, score)
