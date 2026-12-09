"""Leakage audit of a split manifest (Supplementary Table S4).

The manifest is a CSV with the columns of data/splits/split_manifest_template.csv.
For every identity dimension the script reports whether any value occurs in
more than one independent split. The RTC-degraded test set is derived from
the clean test set and is therefore compared with the other splits only.

    python scripts/leakage_audit.py data/splits/split_manifest.csv
"""
import csv
import sys
from collections import defaultdict

DIMENSIONS = {
    "human_participant_overlap": "participant_id",
    "agent_persona_overlap": "agent_persona_id",
    "voice_generator_overlap": "voice_generator",
    "avatar_generator_overlap": "avatar_generator",
    "llm_persona_overlap": "llm_persona",
    "underlying_conversation_overlap": "conversation_id",
}
SPLITS = ["train", "validation", "clean_test", "rtc_test", "unseen_agent_test"]
DERIVED = {"rtc_test": "clean_test"}


def main(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows:
        sys.exit("manifest is empty")
    ok_all = True
    print("dimension," + ",".join(SPLITS) + ",audit")
    for name, col in DIMENSIONS.items():
        values = defaultdict(set)
        for r in rows:
            v = (r.get(col) or "").strip()
            if v:
                values[r["split"]].add(v)
        flags = []
        for s in SPLITS:
            others = set()
            for t in SPLITS:
                if t != s and DERIVED.get(s) != t and DERIVED.get(t) != s:
                    others |= values[t]
            flags.append("yes" if values[s] & others else "no")
        ok = all(f == "no" for f in flags)
        ok_all &= ok
        print(name + "," + ",".join(flags) + "," + ("pass" if ok else "FAIL"))
    counts = defaultdict(lambda: [0, 0])
    for r in rows:
        counts[r["split"]][int(r["label"])] += 1
    print("\nsplit,human_calls,agent_calls")
    for s in SPLITS:
        print(f"{s},{counts[s][0]},{counts[s][1]}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/splits/split_manifest.csv")
