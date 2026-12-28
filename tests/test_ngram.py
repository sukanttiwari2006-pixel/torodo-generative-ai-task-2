"""Tests for tinygen/ngram.py. Do not change these tests; fix the code instead."""
import math
import random
import unittest
from pathlib import Path

from tinygen.ngram import (EOS, UNK, NGramModel, apply_temperature, clean_corpus, detokenize, generate,
                           normalise_line, normalise_time, tokenize, top_k_filter, top_p_filter)

DATA = Path(__file__).resolve().parent.parent / "data"
EXPECTED_CLEAN_LINES = 1058  # number of training lines after following the cleaning rules exactly


def load_train():
    return clean_corpus((DATA / "announcements_train.txt").read_text(encoding="utf-8").splitlines())


class CleaningTests(unittest.TestCase):
    def test_entities_tags_and_spaces(self):
        self.assertEqual(normalise_line("Tea &amp; snacks<br>  near  Jetty 1. \t"), "tea & snacks near jetty 1.")
        self.assertEqual(normalise_line("<b>Please board.</b>"), "please board.")

    def test_times(self):
        cases = {"7:40 am": "07:40", "7:40 pm": "19:40", "12:15 pm": "12:15", "12:10 am": "00:10",
                 "7.40": "07:40", "07:40 hrs": "07:40", "19:05": "19:05"}
        for given, want in cases.items():
            self.assertEqual(normalise_time(given), want, given)
        self.assertEqual(normalise_time("from jetty 2. departure at 7:40 am."), "from jetty 2. departure at 07:40.")

    def test_full_line_with_time(self):
        self.assertEqual(normalise_line("The 7:40 PM ferry to SHIMULBARI GHAT  will leave from Jetty 1."),
                         "the 19:40 ferry to shimulbari ghat will leave from jetty 1.")

    def test_clean_rules(self):
        raw = ["Hello.", "HELLO.", "", "   ", "this line was cut", "Bye!", "hello. "]
        self.assertEqual(clean_corpus(raw), ["hello.", "bye!"])

    def test_clean_corpus_size(self):
        self.assertEqual(len(load_train()), EXPECTED_CLEAN_LINES)


class TokenTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("the 07:40 ferry to shimulbari ghat will leave from jetty 1."),
                         ["the", "07:40", "ferry", "to", "shimulbari", "ghat", "will", "leave", "from", "jetty", "1", "."])
        self.assertEqual(tokenize("two-wheelers for rajhans ghat, please queue."),
                         ["two-wheelers", "for", "rajhans", "ghat", ",", "please", "queue", "."])
        self.assertIn("adult's", tokenize("children must hold an adult's hand."))
        self.assertEqual(tokenize("tea & snacks."), ["tea", "&", "snacks", "."])

    def test_round_trip_on_corpus(self):
        for line in load_train()[:300]:
            self.assertEqual(detokenize(tokenize(line)), line)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.lines = ["the 07:40 ferry to shimulbari ghat.", "the 08:15 ferry to kalachar ghat.",
                      "please board."]

    def test_probabilities_sum_to_one(self):
        for n in (1, 2, 3):
            for k in (1.0, 0.1):
                m = NGramModel(n=n, k=k).fit(self.lines)
                for history in ([], ["the"], ["the", "07:40"], ["never", "seen"]):
                    total = sum(m.next_distribution(history).values())
                    self.assertAlmostEqual(total, 1.0, places=9, msg=f"n={n} k={k} history={history}")

    def test_unknown_word_is_unk(self):
        m = NGramModel(n=2, k=0.5).fit(self.lines)
        self.assertGreater(m.prob(["the"], "zebra"), 0)
        self.assertEqual(m.prob(["the"], "zebra"), m.prob(["the"], UNK))

    def test_trigram_start_uses_two_padding_tokens(self):
        m = NGramModel(n=3, k=0.0).fit(["a b .", "a c ."])
        self.assertEqual(m.prob([], "a"), 1.0)
        self.assertEqual(m.prob(["a"], "b"), 0.5)

    def test_perplexity_uses_natural_log(self):
        m = NGramModel(n=2, k=0.0).fit(["a .", "b ."])
        self.assertAlmostEqual(m.perplexity(["a ."]), 2 ** (1 / 3), places=6)


class DecodingTests(unittest.TestCase):
    DIST = {"a": 0.6, "b": 0.3, "c": 0.1}

    def test_temperature(self):
        cold = apply_temperature(self.DIST, 0.5)
        hot = apply_temperature(self.DIST, 2.0)
        self.assertAlmostEqual(cold["a"], 0.36 / 0.46, places=6)
        self.assertLess(hot["a"], 0.6)
        self.assertAlmostEqual(sum(hot.values()), 1.0)
        self.assertAlmostEqual(apply_temperature(self.DIST, 1.0)["b"], 0.3)

    def test_top_k(self):
        out = top_k_filter(self.DIST, 2)
        self.assertEqual(set(out), {"a", "b"})
        self.assertAlmostEqual(out["a"], 0.6 / 0.9)
        self.assertEqual(set(top_k_filter({"x": 0.5, "y": 0.25, "z": 0.25}, 2)), {"x", "y"})

    def test_top_p_keeps_the_token_that_reaches_p(self):
        self.assertEqual(top_p_filter({"a": 0.95, "b": 0.05}, 0.9), {"a": 1.0})
        self.assertEqual(set(top_p_filter(self.DIST, 0.7)), {"a", "b"})
        self.assertEqual(set(top_p_filter(self.DIST, 0.6)), {"a"})

    def test_generation_is_reproducible(self):
        m = NGramModel(n=3, k=0.01).fit(load_train()[:400])
        first = [generate(m, random.Random(7)) for _ in range(3)]
        again = [generate(m, random.Random(7)) for _ in range(3)]
        self.assertEqual(first, again)
        g1 = generate(m, random.Random(1), strategy="greedy")
        g2 = generate(m, random.Random(99), strategy="greedy")
        self.assertEqual(g1, g2)
        self.assertNotIn(UNK, g1)
        self.assertNotIn(EOS, g1)


if __name__ == "__main__":
    unittest.main()
