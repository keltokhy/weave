"""Example 3: FOMC hawkishness ranking, Hodge scale check, and live statement onboarding (`order`).

Inspired by Joe Weisenthal's Fedlock and `jsort`: scores all 120 pairs of 16 public-domain
Federal Reserve policy sentences in one local forward pass with exact zero position bias,
contrasts a clean 1D hawkishness scale (low `curl_ratio`) against a contradictory rubric,
and uses `w.index().add()` to place a newly released statement without re-running everything.
"""

import os
from weave import Weave

MODEL = os.environ.get("WEAVE_MODEL", "eltokh7/weave-8b-v0.2")

fomc_sentences = [
    {"id": "H1", "text": "Inflation is much too high, and we are strongly committed to restoring price stability even if tighter policy slows growth."},
    {"id": "H2", "text": "The Committee decided to raise the target range for the federal funds rate by 75 basis points and anticipates ongoing increases will be appropriate."},
    {"id": "H3", "text": "Without price stability, the economy does not work for anyone; we will keep at it until inflation is decisively back to 2 percent."},
    {"id": "H4", "text": "Upside risks to inflation remain elevated, and reducing policy restraint too soon could undo recent progress."},
    {"id": "H5", "text": "The Committee raised the federal funds rate by 25 basis points and will continue reducing its holdings of Treasury securities and agency MBS."},
    {"id": "H6", "text": "Core services inflation excluding housing has shown little sign of disinflation so far, warranting a restrictive stance for some time."},
    {"id": "N1", "text": "The Committee decided to maintain the target range for the federal funds rate while carefully assessing incoming data and the balance of risks."},
    {"id": "N2", "text": "Risks to achieving the Committee's employment and inflation goals have moved into better balance over the past year."},
    {"id": "N3", "text": "In determining the extent of any additional policy firming, the Committee will take into account cumulative tightening and policy lags."},
    {"id": "N4", "text": "Economic activity has been expanding at a solid pace, job gains have moderated, and inflation has eased somewhat but remains elevated."},
    {"id": "D1", "text": "The Committee has gained greater confidence that inflation is moving sustainably toward 2 percent and decided to lower the target range by 25 basis points."},
    {"id": "D02", "text": "Downside risks to employment have increased, and the Committee does not seek or welcome further cooling in labor market conditions."},
    {"id": "D3", "text": "In light of the progress on inflation and the balance of risks, the Committee decided to lower the target range by 50 basis points."},
    {"id": "D4", "text": "The Committee expects to maintain an accommodative stance of monetary policy until inflation averages 2 percent over time and maximum employment is reached."},
    {"id": "D5", "text": "The Federal Reserve is committed to using its full range of tools to support the U.S. economy in this challenging time."},
    {"id": "D6", "text": "The Committee lowered the target range for the federal funds rate to 0 to 1/4 percent and will purchase Treasury securities in the amounts needed to support smooth market functioning."},
]

NEW_RELEASE = {
    "id": "NEW",
    "text": "Recent readings show inflation re-accelerating across core goods and services; the Committee stands ready to tighten policy further if needed.",
}


def run(w: Weave) -> None:
    hawk = w.order(
        fomc_sentences,
        on="text",
        id="id",
        criterion="More hawkish about fighting inflation and tightening monetary policy",
    )
    print(f"Hawkishness scale: {hawk}")
    print(f"Hodge curl_ratio = {hawk.curl_ratio:.4f} (near 0 = clean 1D scale)")
    print("Top 4 (most hawkish):")
    for row in hawk.ranking[:4]:
        print(f"  #{row['rank']:2d} [{row['id']}] score={row['score']:+.3f} | {row['text'][:72]}")
    print("Bottom 4 (most dovish):")
    for row in hawk.ranking[-4:]:
        print(f"  #{row['rank']:2d} [{row['id']}] score={row['score']:+.3f} | {row['text'][:72]}")

    contradictory = w.order(
        fomc_sentences[:8],
        on="text",
        id="id",
        criterion="More aggressive about raising interest rates AND more supportive of cutting rates immediately",
    )
    print(f"\nContradictory rubric curl_ratio = {contradictory.curl_ratio:.4f}")

    idx = w.index(
        fomc_sentences,
        "More hawkish about fighting inflation and tightening monetary policy",
        verb="order",
        on="text",
        id="id",
    )
    updated = idx.add([NEW_RELEASE])
    new_row = [r for r in updated.ranking if r["id"] == "NEW"][0]
    print(f"\nOnboarded new FOMC release via w.index().add(): rank #{new_row['rank']} / {len(updated.ranking)} (score={new_row['score']:+.3f})")


if __name__ == "__main__":
    run(Weave.from_pretrained(MODEL))
