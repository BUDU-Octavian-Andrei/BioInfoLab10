"""
The log likelihood matrix (LLM).

Implementation of the method described in:
    Paul A. Gagniuc. Algorithms in Bioinformatics: Theory and Implementation.
    John Wiley & Sons, 2021.

Steps
-----
(a) "+" model: from sequence s0, build transition matrix p, where

        Tr+_ft = counts(D+_ft) / counts(N+_f)

    D_ft = number of times state f is followed by state t,
    N_f  = number of times state f is followed by any state.

(b) "-" model: the same computation on sequence s1 gives matrix b.

(c) The two models are combined element-wise:

        LLM_ft = log2(observed / expected) = log2(p_ft / b_ft)

Zero probabilities are handled by adding a tiny constant (eps, default 1e-18)
to the numerator and the denominator, so that 0/x gives a large negative
number, x/0 a large positive number and 0/0 gives exactly 0.

The order of the states (rows and columns) is the order in which the
symbols first appear in s0 followed by s1. That is why both example
sequences begin with "ACGT": it fixes the order A, C, G, T.
"""

from __future__ import annotations

import argparse
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Optional, Sequence

Matrix = List[List[float]]

DEFAULT_EPS = 1e-18


def state_order(*sequences: str) -> List[str]:
    """Return the unique symbols in order of first appearance."""
    order: List[str] = []
    seen = set()
    for seq in sequences:
        for ch in seq:
            if ch not in seen:
                seen.add(ch)
                order.append(ch)
    return order


def transition_counts(seq: str, states: Sequence[str]) -> Matrix:
    """counts(D_ft): how many times state f is followed by state t."""
    index = {s: i for i, s in enumerate(states)}
    n = len(states)
    counts = [[0.0] * n for _ in range(n)]
    for f, t in zip(seq, seq[1:]):
        counts[index[f]][index[t]] += 1
    return counts


def _round_half_up(x: float, decimals: int) -> float:
    """Round like the book does (0.125 -> 0.13), not banker's rounding."""
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def transition_matrix(
    seq: str,
    states: Sequence[str],
    decimals: Optional[int] = None,
) -> Matrix:
    """Tr_ft = counts(D_ft) / counts(N_f).

    A row whose state is never followed by another symbol is all zeros.
    If ``decimals`` is given, every probability is rounded to that many
    decimal places (as the matrices are displayed in the book).
    """
    counts = transition_counts(seq, states)
    matrix: Matrix = []
    for row in counts:
        n_f = sum(row)  # counts(N_f)
        probs = [c / n_f if n_f else 0.0 for c in row]
        if decimals is not None:
            probs = [_round_half_up(x, decimals) for x in probs]
        matrix.append(probs)
    return matrix


def log_likelihood_matrix(p: Matrix, b: Matrix, eps: float = DEFAULT_EPS) -> Matrix:
    """LLM_ft = log2(p_ft / b_ft), zero-safe through ``eps``."""
    if len(p) != len(b) or any(len(rp) != len(rb) for rp, rb in zip(p, b)):
        raise ValueError("matrices p and b must have the same shape")
    return [
        [math.log2((pv + eps) / (bv + eps)) for pv, bv in zip(rp, rb)]
        for rp, rb in zip(p, b)
    ]


def build_llm(
    s0: str,
    s1: str,
    eps: float = DEFAULT_EPS,
    decimals: Optional[int] = None,
    states: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Run the whole pipeline: s0 -> p ("+"), s1 -> b ("-"), then LLM."""
    if len(s0) < 2 or len(s1) < 2:
        raise ValueError("each sequence needs at least two symbols")
    states = list(states) if states is not None else state_order(s0, s1)
    p = transition_matrix(s0, states, decimals)
    b = transition_matrix(s1, states, decimals)
    llm = log_likelihood_matrix(p, b, eps)
    return {"states": states, "p": p, "b": b, "llm": llm}


def score(seq: str, llm: Matrix, states: Sequence[str]) -> float:
    """Log-odds score of a sequence: the sum of LLM values over its transitions.

    A positive score means the sequence looks more like the "+" model (s0),
    a negative score means it looks more like the "-" model (s1).
    """
    index = {s: i for i, s in enumerate(states)}
    return sum(llm[index[f]][index[t]] for f, t in zip(seq, seq[1:]))


def format_matrix(label: str, states: Sequence[str], m: Matrix, decimals: int = 2) -> str:
    """Render a matrix as a table like the ones in the figure."""
    width = max(8, decimals + 6)
    header = f"{label:<5}" + "".join(f"{s:>{width}}" for s in states)
    lines = [header]
    for s, row in zip(states, m):
        lines.append(f"{s:<5}" + "".join(f"{v:>{width}.{decimals}f}" for v in row))
    return "\n".join(lines)


EXAMPLE_S0 = "ACGTATCGATTCGATATCATACACGTAT"
EXAMPLE_S1 = "ACGTAATCCTATCTTACTATTCTACTCAGTCCC"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compute a log likelihood matrix (LLM).")
    parser.add_argument("--s0", default=EXAMPLE_S0, help='sequence for the "+" model (observed)')
    parser.add_argument("--s1", default=EXAMPLE_S1, help='sequence for the "-" model (expected)')
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS,
                        help="constant added to avoid log(0) and division by zero (default 1e-18)")
    parser.add_argument("--round", dest="decimals", type=int, default=None,
                        help="round transition probabilities before the log "
                             "(use 2 to reproduce the figure exactly)")
    parser.add_argument("--score", nargs="*", default=[],
                        help="sequences to score against the LLM")
    args = parser.parse_args(argv)

    r = build_llm(args.s0.upper(), args.s1.upper(), args.eps, args.decimals)
    states = r["states"]
    print(f"s0={args.s0}\ns1={args.s1}\n")
    print(format_matrix("(+)", states, r["p"]), end="\n\n")
    print(format_matrix("(-)", states, r["b"]), end="\n\n")
    print(format_matrix("(L)", states, r["llm"]))

    for seq in args.score:
        print(f"\nscore({seq}) = {score(seq.upper(), r['llm'], states):.4f}")


if __name__ == "__main__":
    main()
