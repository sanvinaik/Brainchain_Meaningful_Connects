import json
import re
import time
from collections import defaultdict
from pathlib import Path

import requests

API_URL = "https://api.reporter.nih.gov/v2/projects/search"
OUT_DIR = Path("bench/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED_QUERIES = [
    ["virtual reality", "rehabilitation"],
    ["machine learning", "oncology", "clinical"],
    ["robotics", "surgery", "sensor"],
    ["wearable", "neurology", "signal processing"],
    ["bioengineering", "drug delivery", "imaging"],
    ["artificial intelligence", "radiology", "workflow"],
    ["telemedicine", "mental health", "mobile"],
    ["deep learning", "pathology", "biomarker"],
    ["natural language processing", "electronic health record"],
    ["brain computer interface", "decoding"],
    ["genomics", "single cell", "machine learning"],
    ["biomechanics", "exoskeleton", "stroke"],
    ["ultrasound", "image reconstruction", "neural network"],
    ["cardiology", "wearable", "arrhythmia"],
    ["ophthalmology", "optical coherence tomography", "deep learning"],
    ["federated learning", "healthcare", "privacy"],
    ["surgical simulation", "haptics", "training"],
    ["digital twin", "precision medicine", "modeling"],
]


def core_num(pid: str) -> str:
    s = (pid or "").strip()
    s = re.sub(r"^[0-9]", "", s)
    s = re.sub(r"-\d{2}[A-Z0-9]*$", "", s)
    return s


def search_projects(advanced_text: list[str], limit: int = 100) -> list[dict]:
    payload = {
        "criteria": {
            "advanced_text_search": {
                "operator": "and",
                "search_field": "all",
                "search_text": " ".join(advanced_text),
            },
            "fiscal_years": [2020, 2021, 2022, 2023, 2024, 2025],
        },
        "include_fields": [
            "ProjectNum", "CoreProjectNum", "ProjectTitle", "AbstractText",
            "FiscalYear", "PrincipalInvestigators", "Terms",
        ],
        "offset": 0,
        "limit": limit,
        "sort_field": "project_start_date",
        "sort_order": "desc",
    }
    resp = requests.post(API_URL, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json().get("results", [])


def fetch_pi_history(profile_id: int, limit: int = 50) -> list[dict]:
    payload = {
        "criteria": {"pi_profile_ids": [profile_id]},
        "include_fields": [
            "ProjectNum", "CoreProjectNum", "ProjectTitle",
            "FiscalYear", "PrincipalInvestigators", "Terms",
        ],
        "offset": 0,
        "limit": limit,
        "sort_field": "fiscal_year",
        "sort_order": "desc",
    }
    resp = requests.post(API_URL, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json().get("results", [])


def main() -> None:
    seen_core = {}
    for terms in SEED_QUERIES:
        print(f"[fetch] Querying: {terms}")
        try:
            results = search_projects(terms, limit=100)
        except Exception as e:
            print(f"  [warn] failed: {e}")
            continue
        for r in results:
            pis = r.get("principal_investigators") or []
            if len(pis) < 2:
                continue
            pnum = r.get("project_num") or ""
            cnum = r.get("core_project_num") or core_num(pnum)
            if not cnum or cnum in seen_core:
                continue
            if not (r.get("project_title") and r.get("abstract_text")):
                continue
            seen_core[cnum] = r
        time.sleep(0.25)

    print(f"[dedup] Found {len(seen_core)} unique multi-PI core projects")

    # Collect unique PI profile IDs
    pi_ids = set()
    for r in seen_core.values():
        for pi in r.get("principal_investigators") or []:
            pid = pi.get("profile_id")
            if pid:
                pi_ids.add(int(pid))

    print(f"[history] Fetching prior histories for {len(pi_ids)} unique investigators...")
    pi_hist_cache: dict[int, list[dict]] = {}
    for idx, pid in enumerate(sorted(pi_ids), 1):
        try:
            pi_hist_cache[pid] = fetch_pi_history(pid, limit=50)
        except Exception as e:
            pi_hist_cache[pid] = []
        if idx % 50 == 0 or idx == len(pi_ids):
            print(f"  fetched {idx}/{len(pi_ids)}")
        time.sleep(0.08)

    # Build strict v2 projects & users (ID-level lineage retained)
    users_out = {}
    projects_out = []

    for cnum, r in seen_core.items():
        fy = int(r.get("fiscal_year") or 9999)
        pis = [pi for pi in (r.get("principal_investigators") or []) if pi.get("profile_id")]
        if len(pis) < 2:
            continue
        pi_profile_ids = [int(pi["profile_id"]) for pi in pis]
        anchor_id = str(pi_profile_ids[0])
        collab_ids = [str(x) for x in pi_profile_ids[1:]]

        # Ensure every PI has at least 1 prior grant from a different core project and strictly earlier FY
        valid_pis = True
        for pid in pi_profile_ids:
            uid = str(pid)
            prior = [
                h for h in pi_hist_cache.get(pid, [])
                if (h.get("core_project_num") or core_num(h.get("project_num") or "")) != cnum
                and int(h.get("fiscal_year") or 9999) < fy
            ]
            if not prior:
                valid_pis = False
                break
            if uid not in users_out:
                titles = " | ".join(dict.fromkeys(h.get("project_title", "").strip() for h in prior if h.get("project_title")))
                skills = " ".join(dict.fromkeys(h.get("terms", "").strip() for h in prior if h.get("terms")))
                prior_cores = sorted({
                    (h.get("core_project_num") or core_num(h.get("project_num") or ""))
                    for h in prior
                })
                prior_copis = sorted({
                    str(p.get("profile_id"))
                    for h in prior
                    for p in (h.get("principal_investigators") or [])
                    if p.get("profile_id") and int(p.get("profile_id")) != pid
                })
                users_out[uid] = {
                    "user_id": uid,
                    "domain_text": titles,
                    "skills_text": skills[:4000],
                    "prior_core_project_nums": prior_cores,
                    "prior_co_pi_ids": prior_copis,
                }
        if not valid_pis:
            continue

        projects_out.append({
            "project_id": f"nih_{r.get('project_num')}",
            "core_project_num": cnum,
            "fiscal_year": fy,
            "title": r.get("project_title", "").strip(),
            "sanitized_desc": (r.get("abstract_text") or "").strip()[:2500],
            "anchor_user_id": anchor_id,
            "collaborator_user_ids": collab_ids,
        })

    # Keep only users that appear in valid projects
    used_uids = set()
    for p in projects_out:
        used_uids.add(p["anchor_user_id"])
        used_uids.update(p["collaborator_user_ids"])
    users_final = [u for uid, u in users_out.items() if uid in used_uids]

    u_path = OUT_DIR / "nih_v2_users.jsonl"
    p_path = OUT_DIR / "nih_v2_projects.jsonl"
    with u_path.open("w", encoding="utf-8") as f:
        for u in users_final:
            f.write(json.dumps(u) + "\n")
    with p_path.open("w", encoding="utf-8") as f:
        for p in projects_out:
            f.write(json.dumps(p) + "\n")

    print(f"[done] Saved {len(users_final)} investigators -> {u_path}")
    print(f"[done] Saved {len(projects_out)} unique deduplicated core projects -> {p_path}")


if __name__ == "__main__":
    main()
