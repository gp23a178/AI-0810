"""Describe turn dips using frozen predictions; no training or model selection."""
from pathlib import Path
import csv
import json

import numpy as np


OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[2] / "tenhou_data/experiments/plain_river1000_20261222"
SEEDS = (2026121301, 2026121302, 2026121303)


def main():
    cache = SOURCE / "cache/final"
    y, game, events = [np.load(cache / f"{key}.npy") for key in ("y", "game", "events")]
    sizes = y.sum(-1).astype(int)
    turns = np.stack([
        np.where((events[:, :, 0] == seat) & (events[:, :, 1] == 3),
                 events[:, :, 5], 0).max(1)
        for seat in (1, 2, 3)
    ], 1)
    ng = len(np.unique(game))
    assert np.array_equal(np.unique(game), np.arange(ng))
    scores = {}
    for model in ("plain", "river"):
        seed_scores = []
        for seed in SEEDS:
            with np.load(SOURCE / "scores" / f"{model}_{seed}.npz") as z:
                hand = z["hands"].astype(int)
            assert np.array_equal(hand.sum(-1), sizes)
            seed_scores.append(np.minimum(hand, y).sum(-1))
        scores[model] = np.mean(seed_scores, axis=0)

    weights = np.random.default_rng(2026122301).multinomial(ng, [1 / ng] * ng, 10000)

    def summarize(mask, score, bootstrap=True):
        count = np.array([np.sum(mask & (game == g)[:, None]) for g in range(ng)])
        good = count > 0
        total = np.array([score[mask & (game == g)[:, None]].sum() for g in range(ng)])
        tiles = np.array([sizes[mask & (game == g)[:, None]].sum() for g in range(ng)])
        means = np.divide(total, count, out=np.zeros(ng), where=good)
        rates = np.divide(total, tiles, out=np.zeros(ng), where=good)
        mean_size = np.divide(tiles, count, out=np.zeros(ng), where=good)
        reduced = np.array([np.sum(mask & (game == g)[:, None] & (sizes < 13)) for g in range(ng)])
        boot_matches = boot_rates = None
        if bootstrap:
            boot_count = weights @ good.astype(float)
            boot_matches = (weights @ means) / np.maximum(boot_count, 1)
            boot_rates = (weights @ rates) / np.maximum(boot_count, 1)
        public = dict(games=int(good.sum()), hands=int(count.sum()),
                      matching_tiles=float(means[good].mean()),
                      match_fraction=float(rates[good].mean()),
                      mean_concealed_tiles=float(mean_size[good].mean()),
                      reduced_hand_fraction=float(np.mean(reduced[good] / count[good])),
                      size_rate_covariance=float(np.mean(
                          (mean_size[good] - mean_size[good].mean()) *
                          (rates[good] - rates[good].mean()))))
        return public, boot_matches, boot_rates

    rows, boots = {}, {}
    for model, score in scores.items():
        rows[model], boots[model] = {}, {}
        for turn in range(18):
            mask = turns == turn if turn < 17 else turns >= 17
            key = str(turn) if turn < 17 else "17+"
            stats, bm, br = summarize(mask, score)
            stats["by_concealed_size"] = {}
            for size in sorted(np.unique(sizes[mask])):
                stats["by_concealed_size"][str(size)] = summarize(mask & (sizes == size), score, False)[0]
            rows[model][key] = stats
            boots[model][key] = (bm, br)

    # Reproduce the user's exact chart before interpreting it.
    with (OUT / "matching_tiles_simple.csv").open(encoding="utf-8-sig", newline="") as f:
        for old in csv.DictReader(f):
            for model in scores:
                assert np.isclose(rows[model][old["turn"]]["matching_tiles"],
                                  float(old[f"{model}_matching_tiles"]))

    differences = {}
    for model in scores:
        differences[model] = {}
        for a, b in ((5, 6), (8, 9), (10, 11), (13, 14), (15, 16)):
            first, last = rows[model][str(a)], rows[model][str(b)]
            result = {}
            for i, metric in enumerate(("matching_tiles", "match_fraction")):
                delta = boots[model][str(b)][i] - boots[model][str(a)][i]
                result[metric] = dict(difference=last[metric] - first[metric],
                                      difference_ci95=np.percentile(delta, [2.5, 97.5]).tolist())
            n0, n1 = [v["mean_concealed_tiles"] for v in (first, last)]
            r0, r1 = [v["match_fraction"] for v in (first, last)]
            pieces = dict(mean_size_term=(n1 - n0) * (r0 + r1) / 2,
                          mean_rate_term=(r1 - r0) * (n0 + n1) / 2,
                          covariance_term=last["size_rate_covariance"] - first["size_rate_covariance"])
            assert np.isclose(sum(pieces.values()), result["matching_tiles"]["difference"])
            result["descriptive_algebraic_decomposition_not_causal"] = pieces
            differences[model][f"{a}_to_{b}"] = result

    report = dict(
        source=str(SOURCE.relative_to(OUT.parents[2])),
        method="Frozen 3-seed mean scores; within-game means, then equal-game mean; 10000 paired whole-game bootstrap draws across the same 200 games, retaining turn-specific valid games.",
        limitations=[
            "Exploratory post-hoc analysis; pointwise intervals, no multiplicity correction.",
            "Conditions on three already evaluated seeds; no new training or inference.",
            "Concealed size 13 excludes all kans too; it is not exactly the menzen category.",
            "Different turns contain different sampled positions, rounds and opponents; not a longitudinal causal comparison.",
            "Size/rate/covariance decomposition is an arithmetic identity, not a causal effect estimate."
        ], rows=rows, adjacent_differences=differences)
    (OUT / "turn_dip_diagnostics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"river_13_14": {str(t): rows["river"][str(t)] for t in (13, 14)},
                      "adjacent_differences": differences}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
