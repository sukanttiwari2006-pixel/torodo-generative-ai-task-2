"""Run every experiment for Task 2 and write the results folder.

Usage (from the repository folder, after all tests pass):
    python run_experiments.py

Writes:
    results/clean_stats.json          how many lines each cleaning rule removed
    results/perplexity.csv            held-out perplexity for 6 model settings
    results/generation_metrics.csv    diversity, copying and fact-check rates for 6 decoding settings
    results/samples/<setting>.txt     the 200 generated lines for each decoding setting
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tinygen.fact_check import check_announcement, load_facts  # noqa: E402
from tinygen.metrics import copy_rate, distinct_n  # noqa: E402
from tinygen.ngram import NGramModel, clean_corpus, generate, normalise_line  # noqa: E402

SEED = 2027
N_SAMPLES = 200
DECODING = [
    ("greedy", dict(strategy="greedy")),
    ("sample_t1.0", dict(strategy="sample", temperature=1.0)),
    ("sample_t0.5", dict(strategy="sample", temperature=0.5)),
    ("sample_t1.5", dict(strategy="sample", temperature=1.5)),
    ("top_k5", dict(strategy="sample", top_k=5)),
    ("top_p0.9", dict(strategy="sample", top_p=0.9)),
]


def read_lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def main():
    out = ROOT / "results"
    (out / "samples").mkdir(parents=True, exist_ok=True)
    raw = read_lines(ROOT / "data" / "announcements_train.txt")
    train = clean_corpus(raw)

    normalised = [normalise_line(x) for x in raw]
    empty = sum(1 for x in normalised if not x)
    cut = sum(1 for x in normalised if x and x[-1] not in ".!?")
    stats = {"raw_lines": len(raw), "removed_empty": empty, "removed_cut_off": cut,
             "removed_duplicates": len(raw) - empty - cut - len(train), "clean_lines": len(train)}
    (out / "clean_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("cleaning:", stats)

    heldout = [normalise_line(x) for x in read_lines(ROOT / "data" / "announcements_heldout.txt") if x.strip()]
    with open(out / "perplexity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "k", "heldout_perplexity", "vocab_size"])
        for n in (2, 3):
            for k in (1.0, 0.1, 0.01):
                m = NGramModel(n=n, k=k).fit(train)
                ppl = m.perplexity(heldout)
                w.writerow([n, k, round(ppl, 3), len(m.vocab)])
                print(f"n={n} k={k}: perplexity {ppl:.3f}")

    facts = load_facts(ROOT / "data" / "timetable_facts.csv")
    train_set = set(train)
    model = NGramModel(n=3, k=0.01).fit(train)
    with open(out / "generation_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "samples", "distinct_2", "copy_rate", "valid", "impossible", "no_claim",
                    "hallucination_rate"])
        for name, kw in DECODING:
            rng = random.Random(SEED)
            lines = [generate(model, rng, **kw) for _ in range(N_SAMPLES)]
            (out / "samples" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            verdicts = [check_announcement(x, facts) for x in lines]
            v, i, nc = (verdicts.count(c) for c in ("valid", "impossible", "no_claim"))
            hall = i / (v + i) if (v + i) else 0.0
            w.writerow([name, N_SAMPLES, round(distinct_n(lines, 2), 4), round(copy_rate(lines, train_set), 4),
                        v, i, nc, round(hall, 4)])
            print(f"{name:12s} distinct-2 {distinct_n(lines, 2):.3f}  copy {copy_rate(lines, train_set):.3f}  "
                  f"valid {v}  impossible {i}  no_claim {nc}  hallucination {hall:.3f}")
    print("Done. See the results/ folder.")


if __name__ == "__main__":
    main()
