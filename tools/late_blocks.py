#!/usr/bin/env python3
"""Late blocks: how long does a chain wait after its hashrate drops, and what does a false block time earn? (simulation)

The target of a block comes from the time of its parent (spec/node.md section 6.2), so after most of the hashrate
leaves, the next block is still at the difficulty the miners that left had set. This script compares three rules on
the same model of the chain (60 s spacing, half-life 600 s, median of 11 times, times at most 120 s ahead):

    parent   the rule without late blocks: the target of the bits, whatever the time of the block
    own      the target is computed from the time of the block itself instead of the time of its parent
    late     the late rule of section 6.2: the target of the bits, doubled at 900 s after the newest of the last
             11 block times and once more every 120 s, at most 5 times; --after, --step and --window try
             other values

and three questions: the gaps between blocks at a steady hashrate, the wait for the next block after the hashrate is
divided, and the share of the blocks that a miner wins when it dates its attempts 120 s ahead of its clock ("ahead")
and also dates the blocks it finds as early as the median rule allows ("ahead, own blocks early"). A gain is the
share of the blocks won over the share of the hashrate, minus one; the noise is one standard deviation of that ratio.

Mining is a Poisson process: a miner with share s of the hashrate H finds a block at the rate s * H * target, with
the unit chosen so that the chain is on schedule at H = 1. The process is sampled exactly between the times at which
a rate changes; nothing is rounded to a time step. Standard library only.

    python tools/late_blocks.py                      # the three tables, a few minutes
    python tools/late_blocks.py --blocks 200000 --trials 2000
    python tools/late_blocks.py --after 600          # a late rule that starts at 600 s
    python tools/late_blocks.py --window 1           # a delay counted from the time of the parent alone
"""
import argparse
import math
import random

SPACING, HALF_LIFE, AHEAD, MAX_SHIFT = 60.0, 600.0, 120.0, 5
LN2 = math.log(2.0)


def run(rule, miners, blocks, seed, drop=None, stop_after=None, after=900.0, step=120.0, window=11):
    """Mines `blocks` blocks. `miners` is a list of (share, seconds its attempts are dated ahead, dates its own blocks
    early); `drop` is (time, divisor) for a hashrate divided at that time, and the run also ends at the first block
    found at or after `stop_after`. Returns the wins per miner and the list of (time a block was found, miner)."""
    rng = random.Random(seed)
    t, height, parent = 0.0, 0, 0.0
    stamps, wins, found = [0.0], [0] * len(miners), []
    while height < blocks:
        last = sorted(stamps[-11:])
        median, newest = last[len(last) // 2], max(stamps[-window:])
        while True:
            hashrate = 1.0 / drop[1] if drop and t >= drop[0] else 1.0
            change = drop[0] if drop and t < drop[0] else math.inf
            rates = []
            for share, ahead, _ in miners:
                if rule == "own":
                    # The rate grows with the time of the attempt: this is its value at the time t.
                    rates.append(share * hashrate / SPACING * 2.0 ** ((t + ahead - SPACING * (height + 1)) / HALF_LIFE))
                    continue
                shift = 0
                if rule == "late":
                    late = t + ahead - newest - after
                    shift = min(MAX_SHIFT, 1 + int(late // step)) if late >= 0 else 0
                    if shift < MAX_SHIFT:
                        change = min(change, newest + after + shift * step - ahead)
                rates.append(share * hashrate / SPACING * 2.0 ** ((parent - SPACING * height) / HALF_LIFE) * 2**shift)
            total, x = sum(rates), rng.expovariate(1.0)
            # Time to the next block at these rates: constant, or doubling every half-life for the rule "own".
            wait = HALF_LIFE * math.log2(1.0 + x * LN2 / (HALF_LIFE * total)) if rule == "own" else x / total
            if t + wait < change:
                t += wait
                break
            t = change + 1e-6
        pick, k = rng.random() * total, 0
        while pick > rates[k] and k < len(rates) - 1:
            pick -= rates[k]
            k += 1
        _, ahead, early = miners[k]
        # A block the late rule eased keeps the time that eased it; any other block may be dated early.
        eased = rule == "late" and t + ahead - newest >= after
        stamp = max(median + 1.0, median + 1.0 if early and not eased else t + ahead)
        height, parent = height + 1, stamp
        stamps.append(stamp)
        wins[k] += 1
        found.append((t, k))
        if stop_after is not None and t >= stop_after:
            break
    return wins, found


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def steady(args, rules):
    print(f"Steady hashrate, {args.blocks} blocks: gaps between blocks")
    print(f"{'rule':8s} {'mean':>7s} {'99%':>7s} {'max':>7s}  {'over 5 min':>10s}  {'over 15 min':>11s}")
    for name, kw in rules:
        _, found = run(name, [(1.0, 0.0, False)], args.blocks, 1, **kw)
        gaps = [b[0] - a[0] for a, b in zip([(0.0, 0)] + found, found)]
        over = lambda s: 100.0 * sum(g > s for g in gaps) / len(gaps)
        print(f"{name:8s} {sum(gaps) / len(gaps):6.1f}s {percentile(gaps, 0.99):6.0f}s {max(gaps):6.0f}s  "
              f"{over(300):9.2f}%  {over(900):10.4f}%")


def drops(args, rules):
    print(f"\nHashrate divided at once, {args.trials} runs: minutes to the next block")
    print(f"{'divided by':10s} {'rule':8s} {'mean':>7s} {'90%':>7s} {'99%':>7s} {'max':>7s}")
    for divisor in (5, 10, 100):
        for name, kw in rules:
            waits = []
            for seed in range(args.trials):
                # 100 blocks on schedule first, so that the drop falls at a random point of a round.
                _, found = run(name, [(1.0, 0.0, False)], 10**9, seed, drop=(6000.0, divisor), stop_after=6000.0, **kw)
                waits.append((found[-1][0] - 6000.0) / 60.0)
            print(f"{divisor:<10d} {name:8s} {sum(waits) / len(waits):7.1f} {percentile(waits, 0.9):7.1f} "
                  f"{percentile(waits, 0.99):7.1f} {max(waits):7.1f}")


def tricks(args, rules):
    print(f"\nA miner that dates blocks falsely, {args.blocks} blocks x {args.seeds} seeds: gain over its fair share")
    print(f"{'rule':8s} {'miner':>6s}  {'ahead':>8s}  {'ahead, own blocks early':>24s}  {'noise':>6s}")
    for name, kw in rules:
        for share in (0.1, 0.3):
            gains = []
            for early in (False, True):
                won = sum(run(name, [(1.0 - share, 0.0, False), (share, AHEAD, early)], args.blocks, seed, **kw)[0][1]
                          for seed in range(args.seeds))
                gains.append(100.0 * (won / (args.blocks * args.seeds) / share - 1.0))
            noise = 100.0 * math.sqrt((1.0 - share) / (share * args.blocks * args.seeds))
            print(f"{name:8s} {share:6.0%}  {gains[0]:+7.2f}%  {gains[1]:+23.2f}%  {noise:5.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--blocks", type=int, default=1_000_000, help="blocks of a steady run")
    parser.add_argument("--seeds", type=int, default=4, help="steady runs per row of the last table")
    parser.add_argument("--trials", type=int, default=5000, help="runs per row of the hashrate drop")
    parser.add_argument("--after", type=float, default=900.0, help="seconds after which a block is late")
    parser.add_argument("--step", type=float, default=120.0, help="seconds between two doublings of a late block")
    parser.add_argument("--window", type=int, default=11, help="block times the delay of a late block counts from")
    args = parser.parse_args()
    late = {"after": args.after, "step": args.step, "window": args.window}
    rules = [("parent", {}), ("own", {}), ("late", late)]
    steady(args, rules)
    drops(args, rules)
    tricks(args, rules)


if __name__ == "__main__":
    main()
