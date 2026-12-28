"""Check generated announcements against the real timetable.

A generated line can sound right and still be impossible: for example, a
07:40 ferry to a ghat that has no 07:40 departure. This module finds those.
"""
import csv
import re


def load_facts(path):
    """Read data/timetable_facts.csv into a list of dicts with lower-case keys:

    {"depart": "07:40", "to": "shimulbari", "jetty": "1", "vessel": "doyel"}
    """
    facts = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            facts.append({
                "depart": row["depart"],
                "to": row["to_ghat"].lower().replace(" ghat", ""),
                "jetty": str(row["jetty"]),
                "vessel": row["vessel"].lower().replace("mv ", ""),
            })
    return facts


TIME_RE = re.compile(r"\b(\d{2}:\d{2})\b")
DEST_RES = [re.compile(r"\b(?:to|for) ([a-z]+) ghat\b"), re.compile(r"\b([a-z]+) ghat jaane wali\b")]
JETTY_RE = re.compile(r"\bjetty (\d+)\b")
VESSEL_RE = re.compile(r"\bmv ([a-z]+)\b")


def parse_announcement(text):
    """Pull the claims out of one normalised announcement.

    Return a dict with keys "time", "to", "jetty", "vessel". Use the FIRST
    match of TIME_RE, DEST_RES (try them in order), JETTY_RE and VESSEL_RE.
    A missing value is None. Example:
      "passengers for shimulbari ghat, please board mv doyel at jetty 1. departure at 06:45."
      -> {"time": "06:45", "to": "shimulbari", "jetty": "1", "vessel": "doyel"}
    """
    time_match = TIME_RE.search(text)
    dest_val = None
    for pat in DEST_RES:
        dest_match = pat.search(text)
        if dest_match:
            dest_val = dest_match.group(1)
            break
    jetty_match = JETTY_RE.search(text)
    vessel_match = VESSEL_RE.search(text)
    return {
        "time": time_match.group(1) if time_match else None,
        "to": dest_val,
        "jetty": jetty_match.group(1) if jetty_match else None,
        "vessel": vessel_match.group(1) if vessel_match else None,
    }


def check_announcement(text, facts):
    """Return "valid", "impossible" or "no_claim".

      * "no_claim"   - the line does not state BOTH a time and a destination
      * "valid"      - some timetable row has the same time and destination, and
                       also the same jetty and vessel when the line states them
      * "impossible" - a time and destination are stated but no row matches
    """
    claims = parse_announcement(text)
    if claims["time"] is None or claims["to"] is None:
        return "no_claim"
    for row in facts:
        if row["depart"] != claims["time"]:
            continue
        if row["to"] != claims["to"]:
            continue
        if claims["jetty"] is not None and row["jetty"] != claims["jetty"]:
            continue
        if claims["vessel"] is not None and row["vessel"] != claims["vessel"]:
            continue
        return "valid"
    return "impossible"
