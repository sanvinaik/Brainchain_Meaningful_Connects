import csv
import json
import random
import re
from pathlib import Path

DATA = Path("bench/data")
STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def tok(s: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    }


def main() -> None:
    users = {
        u["user_id"]: u
        for u in (json.loads(l) for l in (DATA / "nih_users.jsonl").open(encoding="utf-8") if l.strip())
    }
    projects = [
        json.loads(l) for l in (DATA / "nih_projects.jsonl").open(encoding="utf-8") if l.strip()
    ]

    flagged, unflagged = [], []
    for p in projects:
        a = p["anchor_user_id"]
        targets = [c for c in p["collaborator_user_ids"] if c in users and c != a]
        if a not in users or not targets:
            continue

        qt = tok(p.get("title", ""))
        if not qt:
            best_c, best_ov, shared = targets[0], 0.0, []
        else:
            scored = []
            for c in targets:
                ct = tok(users[c].get("domain_text", ""))
                sh = sorted(qt & ct)
                scored.append((len(sh) / len(qt), c, sh))
            best_ov, best_c, shared = max(scored, key=lambda x: x[0])

        row = {
            "overlap": round(best_ov, 3),
            "project_id": p["project_id"],
            "test_title": p.get("title", ""),
            "co_pi_id": best_c,
            "co_pi_name": users[best_c].get("name", ""),
            "co_pi_past_domain": users[best_c].get("domain_text", ""),
            "shared_words": ", ".join(shared),
            "label": "",  # true_renewal | prior_collab | topical_only | ambiguous
        }
        if best_ov >= 0.50:
            flagged.append(row)
        else:
            unflagged.append(row)

    flagged.sort(key=lambda r: r["overlap"], reverse=True)

    out_csv = DATA / "nih_lineage_audit_74.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flagged[0].keys()))
        w.writeheader()
        w.writerows(flagged)

    print(
        f"Total valid grants: {len(flagged) + len(unflagged)} | "
        f"Flagged (>=0.50): {len(flagged)} | Unflagged (<0.50): {len(unflagged)}"
    )
    print(f"Saved full audit CSV to: {out_csv}\n")

    print("=== TOP 10 FLAGGED GRANTS (overlap >= 0.50) ===")
    for i, r in enumerate(flagged[:10], 1):
        print(f"{i:2d}. [{r['project_id']}] overlap={r['overlap']:.2f} | shared=[{r['shared_words']}]")
        print(f"    TEST TITLE: {r['test_title']}")
        print(f"    CO-PI PAST: {r['co_pi_past_domain'][:220]}\n")

    print("=== 5 RANDOM UNFLAGGED GRANTS (overlap < 0.50) ===")
    rng = random.Random(42)
    for i, r in enumerate(rng.sample(unflagged, min(5, len(unflagged))), 1):
        print(f"{i:2d}. [{r['project_id']}] overlap={r['overlap']:.2f} | shared=[{r['shared_words']}]")
        print(f"    TEST TITLE: {r['test_title']}")
        print(f"    CO-PI PAST: {r['co_pi_past_domain'][:220]}\n")


if __name__ == "__main__":
    main()
