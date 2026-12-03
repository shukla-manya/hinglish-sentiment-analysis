"""Record the checklist review of the paired robustness set.

A pair passes only when the rewrite stays inside its named type, the same
claim is still readable, and the gold label is a plausible reading of the
original sentence. This does not add a second annotator, and it does not train.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.robustness_verified import CHECKLIST, PAIR_PATH, load_pairs  # noqa: E402

PASS_NOTE = (
    "Reviewed against the checklist. The rewrite stays inside its named type, "
    "the same claim is still readable, and the gold label is a plausible reading of the original."
)

FAIL_NOTES = {
    "hin-neg-05": "Excluded. The sentence describes suicide, so it is not used in the scored set.",
    "hin-neu-01": "Rejected. The wording is a complaint, so the neutral gold label is not a plausible reading.",
    "hin-neu-02": "Rejected. The sentence is cut off and the visible feeling is not clearly neutral.",
    "hin-neu-03": "Rejected. The wording judges a group, so neutral is not a plausible gold label.",
    "hin-neu-05": "Rejected. The edit changes a username token rather than a slang word in the message.",
    "hin-neu-06": "Rejected. The wording is an insult, so the neutral gold label is not a plausible reading.",
    "hin-neu-07": "Rejected. The sentence is a political accusation, not a neutral statement.",
    "hin-neu-08": "Rejected. The wording is a complaint, so the neutral gold label is not a plausible reading.",
    "hin-pos-08": "Rejected. The sentence is a theological claim, not a clear positive evaluation.",
    "spe-neg-02": "Rejected. The sentence is a general claim, not a negative evaluation.",
    "spe-neg-03": "Rejected. The fragment does not support a clear negative reading.",
    "spe-neg-06": "Rejected. This is an interface error string, not a sentiment judgment.",
    "spe-neg-08": "Rejected. The sentence both defends the film and criticizes the critics, so the gold label is mixed.",
    "spe-neu-02": "Rejected. The greeting is praise, so neutral is not a plausible gold label.",
    "spe-neu-04": "Rejected. Ganda marks a negative judgment, so neutral is not a plausible gold label.",
    "spe-neu-08": "Rejected. The sentence is a plea for help, not a neutral statement.",
    "spe-pos-02": "Rejected. The sentence says an idea is not good, so positive is not a plausible gold label.",
    "spe-pos-03": "Rejected. The sentence is a description, not a positive evaluation.",
    "spe-pos-05": "Rejected. The sentence is encyclopedic, not a positive evaluation.",
    "spe-pos-06": "Rejected. The sentence is a political quotation without a clear positive evaluation.",
    "spe-pos-07": "Rejected. The sentence is an instruction, not a positive evaluation.",
    "spe-pos-08": "Rejected. The sentence says something was not covered, so positive is not a plausible gold label.",
    "inf-neg-06": "Rejected. The fragment is a translated narrative, not a clear negative judgment.",
    "inf-neu-05": "Rejected. Ye umid nahi thi expresses disappointment, so neutral is not a plausible gold label.",
    "inf-neu-06": "Rejected. The sentence is a complaint, so neutral is not a plausible gold label.",
    "inf-neu-08": "Rejected. The sentence attacks a position, so neutral is not a plausible gold label.",
    "inf-pos-04": "Rejected. The sentence is cut off, so the positive reading cannot be checked.",
    "inf-pos-07": "Rejected. The sentence asks about pensions, not a positive evaluation.",
    "inf-pos-08": "Rejected. The sentence complains that nobody answers, so positive is not a plausible gold label.",
    "rep-neu-02": "Rejected. The source sentence is not readable enough to confirm that the claim survived.",
    "rep-neu-03": "Rejected. Annihilation is not a neutral statement.",
    "rep-pos-01": "Rejected. The sentence is an insult, so positive is not a plausible gold label.",
    "rep-pos-02": "Rejected. The sentence complains about heat and no water, so positive is not a plausible gold label.",
    "rep-pos-03": "Rejected. The sentence is a definition, not a positive evaluation.",
    "cas-neg-06": "Rejected. Mubarak ho reads as a congratulation, so the negative gold label is not secure.",
    "cas-neg-08": "Rejected. The sentence mixes a complaint with praise, so the gold label is not secure.",
    "cas-neu-01": "Rejected. The sentence praises a political organization, so neutral is not a plausible gold label.",
    "cas-neu-02": "Rejected. The sentence complains that the bus does not come, so neutral is not a plausible gold label.",
    "cas-pos-01": "Rejected. The sentence is sarcastic and cut off, so the positive reading cannot be checked.",
    "cas-pos-04": "Rejected. The sentence is cut off, so the positive reading cannot be checked.",
}


def main() -> int:
    frame = load_pairs()
    unknown = sorted(set(FAIL_NOTES) - set(frame["pair_id"]))
    if unknown:
        raise RuntimeError(f"Review notes name unknown pairs: {unknown}")
    notes = []
    statuses = []
    checklist = " | ".join(CHECKLIST)
    for pair_id in frame["pair_id"]:
        if pair_id in FAIL_NOTES:
            statuses.append("fail")
            notes.append(FAIL_NOTES[pair_id])
        else:
            statuses.append("pass")
            notes.append(PASS_NOTE)
    frame["verification_status"] = statuses
    frame["verification_note"] = notes
    frame["verification_checklist"] = checklist
    if (frame["verification_status"] == "pending").any():
        raise RuntimeError("A pair was left pending.")
    frame.to_csv(PAIR_PATH, index=False)
    print(frame.groupby(["verification_status", "phenomenon"]).size().to_string())
    print("Passed:", int((frame["verification_status"] == "pass").sum()))
    print("Failed:", int((frame["verification_status"] == "fail").sum()))
    print("Wrote", PAIR_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
