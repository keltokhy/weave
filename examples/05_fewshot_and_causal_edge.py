"""Example 5: Few-shot ordering from examples (no written rule) & directed dependency graphs (`edge`).

Part A: Ranks 14 apartment listings purely from 5 labeled preference pairs — zero written
criterion — demonstrating rule induction on strictly untouched pairs + `.refine()`.
Part B: Builds a directed contract/policy dependency graph (`A -> B`) comparing Fast (1-pass)
vs Deep (2-pass) modes.
"""

import os
from weave import Weave

MODEL = os.environ.get("WEAVE_MODEL", "eltokh7/weave-8b-v0.2")

listings = [
    {"id": "A01", "text": "Corner 2BR with balcony, 3 min to express subway, quiet tree-lined street, dishwasher, $2,850/mo."},
    {"id": "A02", "text": "Sunlit 1BR walk-up, 4 min to subway, quiet residential block, in-building laundry, $2,600/mo."},
    {"id": "A03", "text": "Renovated 1BR with south-facing windows, 5 min to train, quiet block, $2,700/mo."},
    {"id": "A04", "text": "Bright studio, 6 min to express stop, courtyard-facing, updated kitchen, $2,450/mo."},
    {"id": "A05", "text": "Spacious 1BR, 8 min walk to subway, tree-lined avenue, good natural light, $2,750/mo."},
    {"id": "A06", "text": "Modest 1BR on third floor, 9 min to train, decent light, older appliances, $2,550/mo."},
    {"id": "A07", "text": "Compact studio, 10 min to local stop, faces busy avenue, average light, $2,350/mo."},
    {"id": "A08", "text": "Older 1BR, 12 min to subway, street noise during rush hour, small kitchen, $2,500/mo."},
    {"id": "A09", "text": "Interior-facing 1BR, 14 min to train, dim light, above a busy laundromat, $2,400/mo."},
    {"id": "A10", "text": "Small studio above a late-night bar, 15 min to subway, thin windows, $2,650/mo."},
    {"id": "A11", "text": "Ground-floor 1BR facing bus depot, 18 min to train, no dishwasher, $2,550/mo."},
    {"id": "A12", "text": "Basement studio next to highway on-ramp, 22 min walk to train, tiny window, $2,450/mo."},
    {"id": "A13", "text": "Windowless converted alcove near freight rail, 24 min to subway, noisy pipes, $2,300/mo."},
    {"id": "A14", "text": "Top-floor sunlit 2BR, 4 min to express train, quiet cul-de-sac, central air, $2,900/mo."},
]

clauses = [
    {"id": "C01", "text": "Section 1: Effective January 1, all municipal fleets must file annual emissions inventories."},
    {"id": "C02", "text": "Section 2: Any fleet exceeding the Section 1 baseline by more than 10% incurs a quarterly fee."},
    {"id": "C03", "text": "Section 3: Quarterly fees collected under Section 2 are deposited into the Clean Transit Reserve."},
    {"id": "C04", "text": "Section 4: The Transit Board may issue electric-bus grants strictly from the Section 3 Reserve."},
    {"id": "C05", "text": "Section 5: Emergency ambulances are exempt from the Section 2 quarterly fee."},
    {"id": "C06", "text": "Section 6: To claim the Section 5 exemption, operators must submit certified dispatch logs."},
    {"id": "C07", "text": "Section 7: Failure to file Section 1 inventories within 30 days triggers an administrative audit."},
    {"id": "C08", "text": "Section 8: An administrative audit under Section 7 pauses eligibility for Section 4 bus grants."},
    {"id": "C09", "text": "Section 9: Amendment A reduces the Section 2 threshold from 10% to 5% starting in Year 3."},
    {"id": "C10", "text": "Section 10: Public parks department mowers are excluded from Section 1 reporting requirements."},
]


def run(w: Weave) -> None:
    ranked = w.order(
        listings,
        on="text",
        id="id",
        examples=[
            ("A01", "A12", "yes"),
            ("A02", "A10", "yes"),
            ("A03", "A09", "yes"),
            ("A04", "A11", "yes"),
            ("A05", "A13", "yes"),
        ],
    )
    print("Part A — Few-shot order (0 written rubric, 5 examples -> 14 items):")
    for row in ranked.ranking[:5]:
        print(f"  #{row['rank']:2d} [{row['id']}] score={row['score']:+.3f} | {row['text'][:66]}")

    refined = ranked.refine([{"a": "A14", "b": "A01", "label": "yes"}, {"a": "A02", "b": "A05", "label": ""}])
    print(f"  After .refine(): top item = {refined.ranking[0]['id']}")

    print("\nPart B — Directed clause dependency graph (`edge`):")
    for mode in ("fast", "deep"):
        dag = w.edge(
            clauses,
            on="text",
            id="id",
            criterion="Clause A directly references, modifies, exempts, or depends on Clause B",
            mode=mode,
        )
        print(f"  [{mode.upper()}] {dag}")
        for e in dag.edges[:5]:
            print(f"    {e['a']} -> {e['b']} (p={e['p']:.3f})")


if __name__ == "__main__":
    run(Weave.from_pretrained(MODEL))
