# Findings: tiny announcement generator

## 1. Bug log

The kit contained six bugs that ran without crashing (or crashed on edge cases) and produced wrong answers, plus missing TODO implementations (`normalise_time`, HTML-tag stripping and time normalisation calls in `normalise_line`, `top_k_filter`, `distinct_n`, `copy_rate`, `parse_announcement`, and `check_announcement`). Below are the six bugs fixed in `tinygen/`:

| # | File and function | What was wrong | How you found it (test name) | Your fix |
| --- | --- | --- | --- | --- |
| 1 | `tinygen/ngram.py` — `clean_corpus` | Checked `raw in seen` before calling `normalise_line(raw)`, so duplicates that differed only in casing, whitespace, HTML, or time format were kept. | `CleaningTests.test_clean_rules` and `CleaningTests.test_clean_corpus_size` | Normalise each line first, drop empty and cut-off lines, and then deduplicate using the normalised line. |
| 2 | `tinygen/ngram.py` — `tokenize` | Used `line.split()` instead of `TOKEN_RE`, leaving punctuation attached to adjacent words (for example `"1."` instead of `["1", "."]`). | `TokenTests.test_tokenize` | Changed `return line.split()` to `return TOKEN_RE.findall(line)`. |
| 3 | `tinygen/ngram.py` — `NGramModel.prob` | Denominator added `self.k` instead of `self.k * len(self.vocab)`, so probabilities over all vocabulary tokens summed to more than 1. | `ModelTests.test_probabilities_sum_to_one` | Changed denominator to `self.context_totals[ctx] + self.k * len(self.vocab)`. |
| 4 | `tinygen/ngram.py` — `NGramModel.perplexity` | Summed `math.log10(...)` while exponentiating with base $e$ (`math.exp`), giving a wrong perplexity value. | `ModelTests.test_perplexity_uses_natural_log` | Replaced `math.log10(...)` with natural logarithm `math.log(...)`. |
| 5 | `tinygen/ngram.py` — `apply_temperature` | Divided each probability by `temperature` (`p / temperature`), which cancels out completely when `_renormalise` divides by the sum. | `DecodingTests.test_temperature` | Raised each probability to the power `1.0 / temperature` (`p ** (1.0 / temperature)`) before renormalising. |
| 6 | `tinygen/ngram.py` — `top_p_filter` | Checked `if cum + prob >= p: break` *before* adding the token, dropping the token that reaches `p` (and returning `{}` when the top token alone is `>= p`). | `DecodingTests.test_top_p_keeps_the_token_that_reaches_p` | Added `kept[w] = prob` and `cum += prob` first, then broke when `cum >= p`. |

## 2. Cleaning

Numbers from `results/clean_stats.json`:

| Raw lines | Removed: empty | Removed: cut off | Removed: duplicates | Clean lines |
| --- | --- | --- | --- | --- |
| 3200 | 26 | 54 | 2062 | 1058 |

## 3. Perplexity on the held-out lines

Numbers from `results/perplexity.csv` (vocabulary size = 275 for all runs):

| n | k | Perplexity |
| --- | --- | --- |
| 2 | 1.0 | 12.694 |
| 2 | 0.1 | 6.732 |
| 2 | 0.01 | 5.164 |
| 3 | 1.0 | 17.34 |
| 3 | 0.1 | 6.154 |
| 3 | 0.01 | 3.535 |

## 4. Generation (trigram, k = 0.01, 200 lines per setting)

Numbers from `results/generation_metrics.csv`:

| setting | samples | distinct_2 | copy_rate | valid | impossible | no_claim | hallucination_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 200 | 0.005 | 0.0 | 200 | 0 | 0 | 0.0 |
| sample_t1.0 | 200 | 0.7227 | 0.01 | 18 | 38 | 144 | 0.6786 |
| sample_t0.5 | 200 | 0.1028 | 0.04 | 44 | 92 | 64 | 0.6765 |
| sample_t1.5 | 200 | 0.9393 | 0.0 | 3 | 5 | 192 | 0.625 |
| top_k5 | 200 | 0.0699 | 0.03 | 36 | 70 | 94 | 0.6604 |
| top_p0.9 | 200 | 0.5705 | 0.015 | 27 | 54 | 119 | 0.6667 |

Example generated lines from each setting (verbatim from `results/samples/`):

- **greedy**
  - *valid:* `the 18:30 ferry to rajhans ghat is delayed by 25 minutes due to heavy traffic on the river.`
  - *impossible:* *(none — all 200 lines are the identical valid line above)*
- **sample_t1.0**
  - *valid:* `the 06:45 ferry to teenmohana ghat is delayed by 10 minutes due to low water.`
  - *impossible:* `the 10:15 ferry to rajhans ghat will leave from jetty 1.`
- **sample_t0.5**
  - *valid:* `the 07:05 ferry to rajhans ghat is delayed by 25 minutes due to a late arrival.`
  - *impossible:* `the 18:30 ferry to shimulbari ghat is delayed by 5 minutes due to an engine check.`
- **sample_t1.5**
  - *valid:* `passengers for rajhans ghat for box 16:05 passengers shawl kokil delayed heavy doyel wear the yellow coming check school 25 luggage traffic heavy black 11:15 09:10, 15:10 departure 14:00 shed 5 17:00 today 13:50 shimulbari will 16:05 luggage was`
  - *impossible:* `the 19:10 ferry to rajhans ghat, please queue 19:30 09:10 tickets 19:50 yellow 06:40 gangway 11:40 leave, emergency in shalik cap do 15:00 monthly 10 a kripya 14:45 18:30 13:40 board 15:30 16:15 life 3 crew plastic 40`
- **top_k5**
  - *valid:* `the 18:00 ferry to kalachar ghat is delayed by 10 minutes due to fog.`
  - *impossible:* `the 18:30 ferry to phulpara ghat.`
- **top_p0.9**
  - *valid:* `the 10:00 ferry to kalachar ghat is delayed by 15 minutes due to low water.`
  - *impossible:* `the 13:30 ferry to teenmohana ghat is delayed by 40 minutes due to low water.`

## 5. Questions

**Q1.** The lowest held-out perplexity was achieved by **n = 3, k = 0.01**, with a perplexity of **3.535** (compared to 5.164 for n = 2, k = 0.01). With a vocabulary size of **V = 275**, add-k smoothing adds $k \cdot V$ pseudo-counts to every context's denominator. When `k = 1.0`, the denominator gains **275** artificial counts, whereas when `k = 0.01`, it gains only **2.75**. Because the cleaned training corpus has only 1,058 lines, most n-gram contexts (especially trigram contexts) occur only a handful of times; adding 275 pseudo-counts overwhelms the real counts and steals almost all probability mass away from the true next words, pushing perplexity up to 17.34 for n = 3 (even worse than n = 2 at 12.694, because trigram contexts are sparser).

**Q2.** Greedy decoding produced the exact same line (`the 18:30 ferry to rajhans ghat is delayed by 25 minutes due to heavy traffic on the river.`) 200 times because it is completely deterministic: starting from `("<s>", "<s>")`, it always chooses the single highest-probability next token (breaking ties alphabetically) and never uses the random number generator. That line is **not** copied verbatim from the training data — we know because `copy_rate` is **0.0** in `results/generation_metrics.csv` (meaning 0 of the 200 outputs exactly match any line in the cleaned training set). Instead, the trigram stitched together high-frequency overlapping phrases (an actual 18:30 departure to Rajhans Ghat combined with the most common delay phrasing).

**Q3.** Comparing the hallucination rates across temperatures in `results/generation_metrics.csv`:
- **temperature = 0.5 (`sample_t0.5`):** `hallucination_rate` = **0.6765** (44 valid, 92 impossible, 64 no_claim)
- **temperature = 1.0 (`sample_t1.0`):** `hallucination_rate` = **0.6786** (18 valid, 38 impossible, 144 no_claim)
- **temperature = 1.5 (`sample_t1.5`):** `hallucination_rate` = **0.625** (3 valid, 5 impossible, 192 no_claim)

Lowering temperature did **not** make the generator more truthful: `sample_t0.5` (67.65%) and `sample_t1.0` (67.86%) hallucinate at essentially the same rate whenever they make a timetable claim, and `sample_t0.5` actually produced more than twice as many impossible lines (92 vs 38) because sharper probabilities kept it inside fluent announcement templates rather than drifting into `no_claim` gibberish (192 `no_claim` lines at `t = 1.5`). Temperature only controls how concentrated or random the token choices are; it cannot add timetable knowledge that the trigram context has already forgotten.

**Q4.** Take this impossible line from `results/samples/sample_t1.0.txt`:
> `the 10:15 ferry to rajhans ghat will leave from jetty 1.`

In `data/timetable_facts.csv`, the only `10:15` departure goes to **Shimulbari Ghat** (not Rajhans Ghat). A trigram model only sees the previous two tokens at each step:
1. `("<s>", "<s>") -> "the"` (seen 500/1058 times, P = 0.4714): common announcement opener.
2. `("<s>", "the") -> "10:15"` (seen 5/500 times, P = 0.0100): a real departure time from the corpus.
3. `("the", "10:15") -> "ferry"` (5/5, P = 0.6465) and `("10:15", "ferry") -> "to"` (5/5, P = 0.6465): deterministic template continuation.
4. `("ferry", "to") -> "rajhans"` (175/511, P = 0.3407): **this is where the hallucination happens.** By the time the model must pick the destination, `"10:15"` has fallen out of the 2-token context window. Seeing only `("ferry", "to")`, the model picks `"rajhans"`, the single most frequent destination overall, even though no 10:15 ferry goes there.
5. `("to", "rajhans") -> "ghat"` (175/175) -> `("rajhans", "ghat") -> "will"` (46/343) -> `("ghat", "will") -> "leave"` (141/141) -> `("will", "leave") -> "from"` (141/141) -> `("leave", "from") -> "jetty"` (141/141) -> `("from", "jetty") -> "1"` (96/153) -> `("jetty", "1") -> "."` (185/255) -> `("1", ".") -> "</s>"` (101/185): every step is locally high-probability, producing a completely fluent yet factually impossible announcement.

**Q5.** In `extra_experiment.py` (outputs saved in `results/extra/`), I changed one model parameter — increasing the n-gram order from **n = 3** (trigram) to **n = 4** (4-gram) — while keeping smoothing (`k = 0.01`), seed (`2027`), sample count (`200`), and all six decoding settings identical to `run_experiments.py`. Held-out perplexity improved from **3.535** (`n = 3`) to **3.266** (`n = 4`). Comparing `results/extra/generation_metrics_n4.csv` against the trigram baseline:

| setting | n=3 hallucination | n=4 hallucination | n=3 copy_rate | n=4 copy_rate |
| --- | --- | --- | --- | --- |
| greedy | 0.0 | 0.0 | 0.0 | 0.0 |
| sample_t1.0 | 0.6786 | 0.5625 | 0.01 | 0.015 |
| sample_t0.5 | 0.6765 | 0.1046 | 0.04 | 0.17 |
| sample_t1.5 | 0.625 | 0.8 | 0.0 | 0.0 |
| top_k5 | 0.6604 | 0.3284 | 0.03 | 0.135 |
| top_p0.9 | 0.6667 | 0.3253 | 0.015 | 0.045 |

With `n = 4`, the 3-token context `("<time>", "ferry", "to")` still remembers the departure time when choosing the destination, cutting the hallucination rate dramatically (for example, from **0.6765** down to **0.1046** for `sample_t0.5`, and roughly in half for `top_k5` and `top_p0.9`). The clear trade-off is **memorisation and sparsity**: `copy_rate` more than quadruples on `sample_t0.5` (**0.04** to **0.17**) and `top_k5` (**0.03** to **0.135**) because longer contexts lock the generator onto exact training lines, while at high temperature (`sample_t1.5`) sparser 3-token contexts increase random drift (195 `no_claim` lines, leaving only 1 valid and 4 impossible claims).

**Q6.** This tiny n-gram generator shows that fluent text only requires choosing locally plausible next tokens, not checking whether the combined statement is true in the real world. Like this model, large language models predict likely continuations from statistical patterns learned during training rather than querying a live database, so they can seamlessly splice real entities (a valid time, a real ghat, and a real jetty) into a confident, natural-sounding falsehood. Even tuning decoding knobs like temperature or top-p changes style and randomness without guaranteeing factual accuracy. Before any generated announcement is read out at a real ferry ghat, an automated verification step should extract and validate every structured fact (departure time, destination ghat, jetty number, vessel name, and delay status) directly against the live operations timetable. Finally, safety-critical notices, cancellations, and emergency announcements should require explicit sign-off from a human operator or use deterministic templates filled directly from the timetable database.
