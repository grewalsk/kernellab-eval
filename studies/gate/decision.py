"""Short-circuit a fixed binary exam. The scorer receives only one dispatched group at a time."""

from fractions import Fraction
from hashlib import sha256


def need(v, why):
    if not v:
        raise ValueError(why)


def rank(ids):
    need(len(ids) == len(set(ids)) > 0, "Invalid IDs")
    return sorted(
        range(len(ids)),
        key=lambda i: sha256(("kl-gate-v1/" + str(ids[i])).encode()).digest(),
    )


def schedule(order, width, history=(), regroup=False):
    n = len(order)
    need(
        type(width) is int and width > 0 and set(order) == set(range(n)) and n > 0,
        "Invalid order",
    )
    if history:
        need(
            all(
                len(h) == n and all(type(v) is int and v in (0, 1) for v in h)
                for h in history
            ),
            "Expected binary historical outcomes",
        )
        passes = [sum(v) for v in zip(*history, strict=True)]
        if regroup:
            order = sorted(order, key=passes.__getitem__)
    groups = [order[i : i + width] for i in range(0, n, width)]
    if history and not regroup:
        groups = sorted(
            groups, key=lambda g: Fraction(sum(passes[i] for i in g), len(g))
        )
    return groups


def compare(groups, incumbent_total, execute):
    """Returns the same strict comparison for every way of filling the unasked questions."""
    n = sum(map(len, groups))
    need(
        type(incumbent_total) is int and 0 <= incumbent_total <= n and n > 0,
        "Invalid incumbent",
    )
    need(
        all(groups) and {i for g in groups for i in g} == set(range(n)),
        "Incomplete exam",
    )
    total = 0
    used = []
    rounds = 0
    for g in groups:
        if total > incumbent_total or total + n - len(used) <= incumbent_total:
            break
        bits = list(execute(tuple(g)))
        need(
            len(bits) == len(g) and all(type(v) is int and v in (0, 1) for v in bits),
            "Invalid challenger",
        )
        total += sum(bits)
        rounds += 1
        used.extend(g)
    hi = total + n - len(used)
    need(total > incumbent_total or hi <= incumbent_total, "Undecided")
    return dict(
        beat=total > incumbent_total, used=used, rounds=rounds, low=total, high=hi
    )
