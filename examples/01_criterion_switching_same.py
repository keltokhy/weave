"""Example 1: Criterion switching on the exact same set of texts (`same`).

Runs two single forward passes over the same 18 relocation answers under two orthogonal
plain-English rules — producing completely different clusterings, something static
embeddings cannot do. Also demonstrates calibrated precision cutoffs and `.review`.
"""

import os
from weave import Weave

MODEL = os.environ.get("WEAVE_MODEL", "eltokh7/weave-8b-v0.1")

answers = [
    {"id": "R01", "text": "Half the rent for twice the space. Easily the best move I ever made."},
    {"id": "R02", "text": "Priced out by rent hikes. I still miss my old neighborhood every day."},
    {"id": "R03", "text": "Cheaper apartment here, though the street is a little too quiet for me."},
    {"id": "R04", "text": "Took a new engineering job here and could not be happier with the change."},
    {"id": "R05", "text": "Transferred for work last fall and honestly wish I had stayed put."},
    {"id": "R06", "text": "Great career step, though being far from old friends takes getting used to."},
    {"id": "R07", "text": "Moved closer to my parents and seeing them every week has been wonderful."},
    {"id": "R08", "text": "Relocated to help family out, but I regret leaving my own life behind."},
    {"id": "R09", "text": "Came back for my dad. Some weeks feel right, other days are tough."},
    {"id": "R10", "text": "Followed my partner here three years ago and we are still thriving."},
    {"id": "R11", "text": "Moved across the country for a relationship and it was a huge mistake."},
    {"id": "R12", "text": "Relocated for my wife's residency — still deciding if I like this city."},
    {"id": "R13", "text": "Moved for the public school district and our kids are flourishing."},
    {"id": "R14", "text": "Good schools on paper, but the rest of the family has been miserable here."},
    {"id": "R15", "text": "Strong teachers for the kids, though my daily commute is brutal."},
    {"id": "R16", "text": "No more shoveling snow in February. I am delighted with the warm climate."},
    {"id": "R17", "text": "Came for the sunshine, yet the humid summers make me regret leaving."},
    {"id": "R18", "text": "Love the mild winters, not sure it feels like home yet."},
]


def run(w: Weave) -> None:
    by_reason = w.same(
        answers,
        on="text",
        id="id",
        criterion="Both people moved for the same primary reason (rent, work, family, relationship, schools, or weather).",
        precision=0.90,
    )
    by_feeling = w.same(
        answers,
        on="text",
        id="id",
        criterion="Both people express the same overall sentiment about having moved (glad, regretful, or mixed).",
        precision=0.90,
    )

    print("1) Grouped by REASON:", by_reason)
    for cid, members in enumerate(by_reason.clusters[:6]):
        print(f"   cluster {cid}: {members}")
    print(f"   borderline review pairs: {len(by_reason.review)}")

    print("\n2) Same 18 texts grouped by FEELING:", by_feeling)
    for cid, members in enumerate(by_feeling.clusters[:6]):
        print(f"   cluster {cid}: {members}")
    print(f"   borderline review pairs: {len(by_feeling.review)}")


if __name__ == "__main__":
    run(Weave.from_pretrained(MODEL))
