"""Extra experiment for Task 2: 4-gram model (n = 4, k = 0.01).

Changes only one model parameter (n = 4 instead of n = 3) while keeping
smoothing (k = 0.01), seed (2027), sample count (200), and all six decoding
settings identical to run_experiments.py.

Usage:
    python extra_experiment.py

Writes:
    results/extra/perplexity_n4.csv
    results/extra/generation_metrics_n4.csv
    results/extra/samples/<setting>.txt
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_experiments import DECODING, N_SAMPLES, SEED, read_lines  # noqa: E402
from tinygen.fact_check import check_announcement, load_facts  # noqa: E402
from tinygen.metrics import copy_rate, distinct_n  # noqa: E402
from tinygen.ngram import NGramModel, clean_corpus, generate, normalise_line  # noqa: E402

N_ORDER = 4
K_SMOOTH = 0.01


def main():
    out = ROOT / "results" / "extra"
    (out / "samples").mkdir(parents=True, exist_ok=True)

    train = clean_corpus(read_lines(ROOT / "data" / "announcements_train.txt"))
    heldout = [
        normalise_line(x)
        for x in read_lines(ROOT / "data" / "announcements_heldout.txt")
        if x.strip()
    ]
    facts = load_facts(ROOT / "data" / "timetable_facts.csv")
    train_set = set(train)

    model = NGramModel(n=N_ORDER, k=K_SMOOTH).fit(train)
    ppl = model.perplexity(heldout)

    with open(out / "perplexity_n4.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "k", "heldout_perplexity", "vocab_size"])
        w.writerow([N_ORDER, K_SMOOTH, round(ppl, 3), len(model.vocab)])
    print(f"n={N_ORDER} k={K_SMOOTH}: held-out perplexity {ppl:.3f} (vocab={len(model.vocab)})")

    with open(out / "generation_metrics_n4.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "setting",
            "samples",
            "distinct_2",
            "copy_rate",
            "valid",
            "impossible",
            "no_claim",
            "hallucination_rate",
        ])
        for name, kw in DECODING:
            rng = random.Random(SEED)
            lines = [generate(model, rng, **kw) for _ in range(N_SAMPLES)]
            (out / "samples" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            verdicts = [check_announcement(x, facts) for x in lines]
            v, i, nc = (verdicts.count(c) for c in ("valid", "impossible", "no_claim"))
            hall = i / (v + i) if (v + i) else 0.0
            d2 = distinct_n(lines, 2)
            cr = copy_rate(lines, train_set)
            w.writerow([name, N_SAMPLES, round(d2, 4), round(cr, 4), v, i, nc, round(hall, 4)])
            print(
                f"{name:12s} distinct-2 {d2:.3f}  copy {cr:.3f}  "
                f"valid {v}  impossible {i}  no_claim {nc}  hallucination {hall:.3f}"
            )
    print("Done. See the results/extra/ folder.")


if __name__ == "__main__":
    main()
