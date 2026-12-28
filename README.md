# Task 2: N-Gram Text Generator and Evaluation

> **For your certificate you only need the steps in START-HERE.md.** This file describes the full project. It is optional.

**Level:** Foundation · **Time:** about 13 hours · **Field:** Generative AI · **Hand in:** one public GitHub repository link

> Data notice: all data is synthetic and created for Torodo. Jalrekha River Ferries, its ghats, vessels and announcements are fictional.

## The situation

Jalrekha River Ferries (fictional) runs 6 ferry routes between 7 ghats on the fictional Sonjhora river. Staff read out announcements on the public-address system all day: departures, boarding calls, fog delays, safety reminders and lost-and-found items.

Someone in the office asked: "Can a computer write these announcements for us?" Before anyone tries a large language model, the operations lead wants the team to understand how text generators work and how they go wrong. Your job is to build the smallest possible generator, an n-gram model, from scratch in plain Python. Then you will measure how often it produces announcements that sound right but are false.

A previous intern started the code and left it buggy and half-finished. The tests describe what the code should do.

## What you will practise

- Cleaning a messy text corpus with clear, repeatable rules
- Tokenising text and building an n-gram language model with add-k smoothing
- Measuring a model with perplexity on held-out text
- Decoding: greedy, temperature, top-k and top-p sampling
- Measuring generated text: diversity, copying and factual errors (hallucinations)
- Reading failing tests to find bugs

## What is in the kit

| Path | What it is |
| --- | --- |
| `data/announcements_train.txt` | 3,200 raw announcement lines. Messy on purpose: mixed time formats, capital letters, HTML leftovers, extra spaces, cut-off lines, empty lines and many repeats. |
| `data/announcements_heldout.txt` | 320 cleaner lines kept aside for measuring perplexity. A few contain words the model has never seen. |
| `data/timetable_facts.csv` | The real timetable: 143 departures with route, from ghat, to ghat, departure time, jetty, vessel and days. Used to check generated announcements. |
| `tinygen/ngram.py` | Cleaning, tokenising, the n-gram model and decoding. Has bugs and TODOs. |
| `tinygen/metrics.py` | `distinct_n` and `copy_rate`. Both are TODO. |
| `tinygen/fact_check.py` | Checks a generated line against the timetable. `parse_announcement` and `check_announcement` are TODO. |
| `tests/` | 25 tests. Most fail at the start. Do not edit them. |
| `run_experiments.py` | Runs every experiment once your code passes the tests, and writes the `results/` folder. |
| `FINDINGS_TEMPLATE.md` | Headings and questions for your write-up. |
| `.github/workflows/tests.yml` | Runs the tests on GitHub every time you push. |
| `_build/generate.py` | The script that made the data. You do not need to run it. |

## What you need

Python 3.10 or newer, Git, a free GitHub account and any code editor. No extra packages, no internet connection and no AI model are needed.

## Steps

1. **Set up.** Create a public GitHub repository and push the kit files. Run `python -m unittest -v` in the repository folder. Note how many tests fail.
2. **Clean the corpus.** Finish `normalise_time` and the HTML-tag rule in `normalise_line`. Fix `clean_corpus` so it follows its rules in the stated order. `test_clean_corpus_size` tells you when your cleaning matches the rules exactly.
3. **Fix the model.** Fix `tokenize` and the bugs in `NGramModel` until the cleaning, token and model tests pass. Write each bug in your bug log as you go.
4. **Fix decoding.** Fix `apply_temperature` and `top_p_filter`, and write `top_k_filter`.
5. **Write the measures.** Finish `distinct_n`, `copy_rate`, `parse_announcement` and `check_announcement`. All 25 tests should now pass, on your laptop and in GitHub Actions.
6. **Run the experiments.** Run `python run_experiments.py`. Commit the whole `results/` folder. Open a few sample files and read them.
7. **Do one extra experiment.** Change one thing about the model, not the decoding. For example, try n = 4 or n = 5, or a smaller k. Write a short script `extra_experiment.py`, save its output in `results/extra/`, and report the hallucination rate and copy rate.
8. **Write your findings.** Copy `FINDINGS_TEMPLATE.md` to `FINDINGS.md` and fill in every section. Then push and submit.

## Deliverables

One public GitHub repository with:

- your fixed `tinygen/` code, with the kit tests unchanged and all passing in GitHub Actions;
- the `results/` folder made by `run_experiments.py` (including `results/samples/`);
- `extra_experiment.py` and its output in `results/extra/`;
- `FINDINGS.md`.

## Also part of this project: Do people agree with your measures?

Take 20 generated lines from each of the six settings, mix them, and hide the setting. Rate each of the 120 lines for "reads well" (1 to 5) and "invents something" (yes or no). Ask a second person to rate 40 of them without talking to you. Calculate how often you two agree, and compare the order of the six settings by people with the order by your automatic measures.

- **Hand in:** results/human_ratings.csv (line, setting, rater, reads_well, invents) and a half-page section "People and measures" in FINDINGS.md
- **Your reviewer checks:** The ratings were made without seeing the setting, the agreement between the two people is calculated, and FINDINGS.md names one case where the people and a measure disagree.

## How to submit

Paste your repository link (for example `https://github.com/your-name/tiny-announcement-generator`) in the Task 2 box on your Torodo dashboard. The repository must be public. Do not change it after you submit until your review is complete. A person reviews every submission within 24 hours.

## Acceptance criteria

The reviewer will check:

1. The repository is public and the latest GitHub Actions run is green, with "Ran 25 tests" (or more) and "OK" in the log.
2. `results/clean_stats.json` shows 1,058 clean lines, and `results/perplexity.csv` and `results/generation_metrics.csv` each have 6 data rows.
3. `results/samples/` has 6 files of 200 lines each.
4. The bug log in `FINDINGS.md` lists the six bugs that gave wrong answers, each with the test that exposed it.
5. `FINDINGS.md` answers Q1 to Q6 with numbers that match your CSV files. Q4 quotes a real "impossible" line from your samples.
6. `extra_experiment.py` and `results/extra/` exist, and Q5 reports the hallucination rate and copy rate from them.

## Self-check before you submit

- Do all 25 tests pass in GitHub Actions, without any change to the files in `tests/`?
- Can you explain in one sentence why `k * V` must be in the smoothing formula?
- Can you explain why temperature changes how varied the text is, but not whether it is true?
- Does every number in `FINDINGS.md` match a file in `results/`?
- Did you write the answers yourself, in your own words?

## Rules

- Use only the kit data. Do not paste the corpus into an online AI tool to generate your results.
- You may use an AI assistant to help you learn, but you must understand and be able to explain every line you submit.
