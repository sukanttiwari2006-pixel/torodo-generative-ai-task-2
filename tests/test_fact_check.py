"""Tests for tinygen/fact_check.py."""
import unittest
from pathlib import Path

from tinygen.fact_check import check_announcement, load_facts, parse_announcement
from tinygen.ngram import clean_corpus

DATA = Path(__file__).resolve().parent.parent / "data"


class FactCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.facts = load_facts(DATA / "timetable_facts.csv")

    def test_parse(self):
        self.assertEqual(
            parse_announcement("passengers for shimulbari ghat, please board mv doyel at jetty 1. departure at 06:45."),
            {"time": "06:45", "to": "shimulbari", "jetty": "1", "vessel": "doyel"})
        self.assertEqual(parse_announcement("please board."), {"time": None, "to": None, "jetty": None, "vessel": None})

    def test_valid(self):
        self.assertEqual(check_announcement("the 06:45 ferry to shimulbari ghat will leave from jetty 1.", self.facts), "valid")

    def test_hinglish_valid(self):
        line = "kripya dhyan dein. shimulbari ghat jaane wali 06:45 ki ferry jetty 1 se chalegi."
        self.assertEqual(check_announcement(line, self.facts), "valid")

    def test_wrong_destination_is_impossible(self):
        self.assertEqual(check_announcement("the 06:45 ferry to kalachar ghat is delayed by 10 minutes due to fog.", self.facts),
                         "impossible")

    def test_wrong_jetty_or_vessel_is_impossible(self):
        self.assertEqual(check_announcement("the 06:45 ferry to shimulbari ghat will leave from jetty 3.", self.facts),
                         "impossible")
        line = "passengers for shimulbari ghat, please board mv bulbuli at jetty 1. departure at 06:45."
        self.assertEqual(check_announcement(line, self.facts), "impossible")

    def test_no_claim(self):
        self.assertEqual(check_announcement("please wear a life jacket while the vessel is moving.", self.facts), "no_claim")
        self.assertEqual(check_announcement("two-wheelers for rajhans ghat, please queue at the ramp near jetty 1.",
                                            self.facts), "no_claim")

    def test_training_data_never_impossible(self):
        train = clean_corpus((DATA / "announcements_train.txt").read_text(encoding="utf-8").splitlines())
        verdicts = {check_announcement(x, self.facts) for x in train}
        self.assertNotIn("impossible", verdicts)


if __name__ == "__main__":
    unittest.main()
