"""Example 2: Local 1:1 firm-to-patent crosswalk with explicit non-matches (`link`).

Runs 100% locally (safe for restricted-use / Census RDC / DUA records that cannot leave
your machine). Uses Choo-Siow 1:1 equilibrium matching to enforce zero double-matches,
leave genuine non-matches unmatched, and refine borderline rows in 1 line.
"""

import os
from weave import Weave

MODEL = os.environ.get("WEAVE_MODEL", "eltokh7/weave-8b-v0.1")

compustat = [
    {"gvkey": "G01", "conm": "International Business Machines Corp.", "state": "NY"},
    {"gvkey": "G02", "conm": "Alphabet Inc.", "state": "CA"},
    {"gvkey": "G03", "conm": "Acme Precision Robotics Inc.", "state": "MA"},
    {"gvkey": "G04", "conm": "Caterpillar Inc.", "state": "TX"},
    {"gvkey": "G05", "conm": "Deere & Company", "state": "IL"},
    {"gvkey": "G06", "conm": "3M Company", "state": "MN"},
    {"gvkey": "G07", "conm": "Eli Lilly and Company", "state": "IN"},
    {"gvkey": "G08", "conm": "Northstar Semiconductor Corp.", "state": "AZ"},
    {"gvkey": "G09", "conm": "Pacific Coastal Logistics Inc.", "state": "WA"},
    {"gvkey": "G10", "conm": "Johnson & Johnson", "state": "NJ"},
    {"gvkey": "G11", "conm": "Honeywell International Inc.", "state": "NC"},
    {"gvkey": "G12", "conm": "Delta Air Lines Inc.", "state": "GA"},
]

patents = [
    {"pid": "P01", "assignee": "IBM Corporation", "state": "NY"},
    {"pid": "P02", "assignee": "Waymo LLC (subsidiary of Alphabet)", "state": "CA"},
    {"pid": "P03", "assignee": "Acme Precision Robotics LLC", "state": "MA"},
    {"pid": "P04", "assignee": "Caterpillar Paving Products Inc.", "state": "MN"},
    {"pid": "P05", "assignee": "John Deere & Co.", "state": "IL"},
    {"pid": "P06", "assignee": "Minnesota Mining and Manufacturing Co.", "state": "MN"},
    {"pid": "P07", "assignee": "Eli Lilly & Co", "state": "IN"},
    {"pid": "P08", "assignee": "Northstar Semiconductor LLC", "state": "AZ"},
    {"pid": "P09", "assignee": "Honeywell Intl Inc", "state": "NC"},
    {"pid": "P10", "assignee": "Janssen Pharmaceutica NV", "state": "NJ"},
    {"pid": "P11", "assignee": "Redwood Biofuels Labs Inc.", "state": "OR"},
    {"pid": "P12", "assignee": "Apex Maritime Systems Corp.", "state": "VA"},
]

RULE = (
    "Same legal corporate entity. A parent company and its subsidiary are different firms. "
    "A firm that changed legal form (Inc. to LLC) or uses a standard abbreviation is the same firm."
)


def run(w: Weave) -> None:
    res = w.link(
        compustat,
        patents,
        left_on=["conm", "state"],
        right_on=["assignee", "state"],
        left_id="gvkey",
        right_id="pid",
        criterion=RULE,
        cardinality="1:1",
        precision=0.95,
    )
    print(res)
    print("\n1:1 Matches:")
    for m in res.matches:
        print(f"  {m['a']} <-> {m['b']} (p={m['p']:.3f})")
    print("Unmatched Compustat:", res.unmatched_left)
    print("Unmatched Patents:  ", res.unmatched_right)
    print(f"Review queue size:   {len(res.review)}")

    refined = res.refine([{"a": "G01", "b": "P01", "label": "yes"}, {"a": "G02", "b": "P02", "label": "no"}])
    joined_left = refined.to_records(kind="joined", how="left")
    print(f"After .refine(): {len(refined.matches)} matches | left-joined rows: {len(joined_left)}")


if __name__ == "__main__":
    run(Weave.from_pretrained(MODEL))
