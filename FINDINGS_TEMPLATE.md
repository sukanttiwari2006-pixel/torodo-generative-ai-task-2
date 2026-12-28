# Findings: tiny announcement generator

Copy this file to `FINDINGS.md` and fill in every section. Use the numbers from your own `results/` folder.

## 1. Bug log

One row per bug you fixed in `tinygen/` (the kit has six bugs that give wrong answers, plus TODOs).

| # | File and function | What was wrong | How you found it (test name) | Your fix |
| --- | --- | --- | --- | --- |
| 1 | | | | |

## 2. Cleaning

Copy the numbers from `results/clean_stats.json`.

| Raw lines | Removed: empty | Removed: cut off | Removed: duplicates | Clean lines |
| --- | --- | --- | --- | --- |
| | | | | |

## 3. Perplexity on the held-out lines

Copy `results/perplexity.csv` as a table.

| n | k | Perplexity |
| --- | --- | --- |

## 4. Generation (trigram, k = 0.01, 200 lines per setting)

Copy `results/generation_metrics.csv` as a table. Under the table, paste two lines from each sampling setting: one the fact checker called "valid" and one it called "impossible" (if there is one).

## 5. Questions

**Q1.** Which n and k gave the lowest held-out perplexity? Why is k = 1 so much worse than k = 0.01 for this corpus? (Hint: look at the vocabulary size.)

**Q2.** Greedy decoding gave the same line 200 times. Why does that happen? Is that line copied from the training data? How do you know?

**Q3.** Compare the hallucination rate for temperature 0.5, 1.0 and 1.5. Did a lower temperature make the generator more truthful? Use your numbers.

**Q4.** Pick one line from your samples that the fact checker marked "impossible". Explain, token by token, how a model that only sees the previous two tokens produced it.

**Q5.** Describe your extra experiment (see the README). What did you change, what were the hallucination rate and copy rate, and what trade-off do you see?

**Q6.** In 4 to 6 sentences: what does this tiny model teach you about why large language models can state false facts fluently? What would you check before a generated announcement is read out at a real ferry ghat?
