import json
import time
from pathlib import Path
from typing import Any

import urllib.parse
import urllib.request


OUT_DIR = Path("bench/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
USERS_OUT = OUT_DIR / "openalex_users.jsonl"
PROJECTS_OUT = OUT_DIR / "openalex_projects.jsonl"

BASE_URL = "https://api.openalex.org/works"
MAILTO = "brainchain-research@example.com"


def get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": f"BrainChainBench/1.0 (mailto:{MAILTO})"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def reconstruct_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    if not inv_idx:
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inv_idx.items():
        for p in positions:
            pos_to_word[p] = word
    return " ".join(pos_to_word[i] for i in sorted(pos_to_word))


def fetch_author_prior_profile(author_id: str, before_year: int) -> dict[str, Any] | None:
    aid_short = author_id.split("/")[-1]
    filt = f"author.id:{aid_short},publication_year:<{before_year}"
    url = f"{BASE_URL}?filter={urllib.parse.quote(filt)}&sort=cited_by_count:desc&per-page=10&mailto={MAILTO}"
    try:
        data = get_json(url)
    except Exception:
        return None

    works = data.get("results") or []
    if len(works) < 2:
        return None

    fields: list[str] = []
    domains: list[str] = []
    subfields: list[str] = []
    for w in works:
        pt = w.get("primary_topic") or {}
        if pt.get("field", {}).get("display_name"):
            fields.append(pt["field"]["display_name"])
        if pt.get("domain", {}).get("display_name"):
            domains.append(pt["domain"]["display_name"])
        if pt.get("subfield", {}).get("display_name"):
            subfields.append(pt["subfield"]["display_name"])

    if not fields:
        return None

    primary_field = max(set(fields), key=fields.count)
    unique_subfields = list(dict.fromkeys(subfields))[:12]
    unique_domains = list(dict.fromkeys(domains))[:4]

    return {
        "user_id": aid_short,
        "primary_field": primary_field,
        "domain_text": f"{primary_field} | " + ", ".join(unique_domains),
        "skills_text": ", ".join(unique_subfields) if unique_subfields else primary_field,
        "raw_skill_tags": unique_subfields,
        "prior_paper_count": len(works),
    }


def main(target_pairs: int = 120, per_page: int = 50) -> None:
    queries = [
        "machine learning clinical diagnosis oncology",
        "computer vision precision agriculture robotics",
        "deep learning protein folding drug discovery",
        "natural language processing legal contract",
        "reinforcement learning energy grid optimization",
        "physics informed neural network climate modeling",
    ]

    users_by_id: dict[str, dict[str, Any]] = {}
    projects: list[dict[str, Any]] = []
    seen_work_ids: set[str] = set()

    for q in queries:
        if len(projects) >= target_pairs:
            break
        filt = "publication_year:2018-2024,cited_by_count:>80,authors_count:2-6"
        url = (
            f"{BASE_URL}?search={urllib.parse.quote(q)}"
            f"&filter={urllib.parse.quote(filt)}"
            f"&sort=cited_by_count:desc&per-page={per_page}&mailto={MAILTO}"
        )
        print(f"[query] '{q}' ...")
        try:
            data = get_json(url)
        except Exception as e:
            print(f"  [warn] failed: {e}")
            continue

        for work in data.get("results") or []:
            if len(projects) >= target_pairs:
                break
            wid = work.get("id", "").split("/")[-1]
            if not wid or wid in seen_work_ids:
                continue
            seen_work_ids.add(wid)

            pub_year = work.get("publication_year")
            authorships = work.get("authorships") or []
            if not pub_year or len(authorships) < 2:
                continue

            candidate_aids = []
            for a in (authorships[0], authorships[-1]):
                aid = (a.get("author") or {}).get("id")
                if aid and aid not in candidate_aids:
                    candidate_aids.append(aid)

            if len(candidate_aids) < 2:
                continue

            profiles = []
            for aid in candidate_aids:
                aid_short = aid.split("/")[-1]
                if aid_short in users_by_id:
                    prof = users_by_id[aid_short]
                else:
                    prof = fetch_author_prior_profile(aid, before_year=pub_year)
                    time.sleep(0.08)
                if prof:
                    profiles.append(prof)

            if len(profiles) < 2:
                continue

            p_alpha, p_beta = profiles[0], profiles[1]
            if p_alpha["primary_field"] == p_beta["primary_field"]:
                continue

            users_by_id[p_alpha["user_id"]] = p_alpha
            users_by_id[p_beta["user_id"]] = p_beta

            title = work.get("title") or "interdisciplinary breakthrough"
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            desc = f"{title}. {abstract}"[:500].strip()

            split = "train" if len(projects) % 10 < 7 else "test"
            projects.append({
                "project_id": wid,
                "split": split,
                "anchor_user_id": p_alpha["user_id"],
                "teammate_user_ids": [p_beta["user_id"]],
                "anchor_field": p_alpha["primary_field"],
                "teammate_field": p_beta["primary_field"],
                "cited_by_count": work.get("cited_by_count", 0),
                "year": pub_year,
                "sanitized_desc": desc,
            })
            print(
                f"  [+] {len(projects):3d}/{target_pairs} | {p_alpha['primary_field']}  <-->  "
                f"{p_beta['primary_field']}  (cites={work.get('cited_by_count', 0)}, {pub_year})"
            )

    with USERS_OUT.open("w", encoding="utf-8") as fu:
        for u in users_by_id.values():
            fu.write(json.dumps(u) + "\n")
    with PROJECTS_OUT.open("w", encoding="utf-8") as fp:
        for p in projects:
            fp.write(json.dumps(p) + "\n")

    print(f"\n[done] Saved {len(users_by_id)} verified authors to {USERS_OUT}")
    print(f"[done] Saved {len(projects)} cross-disciplinary breakthrough pairs to {PROJECTS_OUT}")


if __name__ == "__main__":
    main()
