import csv
import json
import re
from pathlib import Path

DATA = Path("bench/data")
STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def tok(s: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def main() -> None:
    users = [json.loads(l) for l in (DATA / "nih_v2_users.jsonl").open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in (DATA / "nih_v2_projects.jsonl").open(encoding="utf-8") if l.strip()]
    u_idx = {u["user_id"]: i for i, u in enumerate(users)}

    rows = []
    for p in projects:
        a_id = p["anchor_user_id"]
        a_prior_copis = set(users[u_idx[a_id]].get("prior_co_pi_ids", []))
        targets = [c for c in p["collaborator_user_ids"] if c in u_idx and c != a_id]
        id_match = any(c in a_prior_copis for c in targets)

        qt = set(tok(p.get("title", "")))
        if not qt:
            ov = 0.0
        else:
            ov = max(len(qt & set(tok(users[u_idx[c]].get("domain_text", "")))) / len(qt) for c in targets)

        rows.append({
            "project_id": p["project_id"],
            "core_project_num": p["core_project_num"],
            "fiscal_year": p["fiscal_year"],
            "title": p["title"],
            "title_overlap": round(ov, 4),
            "flagged_high_ov": ov >= 0.50,
            "ground_truth_prior_copi": id_match,
        })

    # Full-corpus precision/recall of title_overlap >= 0.50 against ID-level prior co-PI
    tp = sum(1 for r in rows if r["flagged_high_ov"] and r["ground_truth_prior_copi"])
    fp = sum(1 for r in rows if r["flagged_high_ov"] and not r["ground_truth_prior_copi"])
    fn = sum(1 for r in rows if not r["flagged_high_ov"] and r["ground_truth_prior_copi"])
    tn = sum(1 for r in rows if not r["flagged_high_ov"] and not r["ground_truth_prior_copi"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    print(f"=== TITLE OVERLAP (>= 0.50) vs GROUND-TRUTH PRIOR CO-PI ID (n={len(rows)}) ===")
    print(f"  TP={tp} | FP={fp} | FN={fn} | TN={tn}")
    print(f"  Precision = {prec:.3f} ({tp}/{tp+fp}) | Recall = {rec:.3f} ({tp}/{tp+fn})")

    # Export 20 high-overlap + 20 low-overlap sample CSV
    high = sorted([r for r in rows if r["flagged_high_ov"]], key=lambda x: -x["title_overlap"])[:20]
    low = sorted([r for r in rows if not r["flagged_high_ov"]], key=lambda x: x["title_overlap"])[:20]
    out_csv = DATA / "nih_v2_audit_40.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(high + low)
    print(f"[done] Exported {len(high)} flagged + {len(low)} unflagged -> {out_csv}")


if __name__ == "__main__":
    main()
