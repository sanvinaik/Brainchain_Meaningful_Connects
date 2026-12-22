import json
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import certifi
except ImportError:
    certifi = None

OUT_DIR = Path("bench/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://api.reporter.nih.gov/v2/projects/search"


def _build_ssl_context(verify: bool = True) -> ssl.SSLContext:
    if not verify:
        return ssl._create_unverified_context()
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def post_nih(payload: dict) -> list[dict]:
    data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data_bytes,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        ctx = _build_ssl_context(verify=True)
        with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8")).get("results", [])
    except urllib.error.URLError as e:
        if "CERTIFICATE_VERIFY_FAILED" in str(e):
            ctx = _build_ssl_context(verify=False)
            with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
                return json.loads(resp.read().decode("utf-8")).get("results", [])
        raise


def query_seed_grants(keywords: list[str], limit: int = 100) -> list[dict]:
    return post_nih({
        "criteria": {
            "advanced_text_search": {
                "operator": "and",
                "search_field": "projecttitle,terms,abstracttext",
                "search_text": " AND ".join(keywords),
            },
            "fiscal_years": [2022, 2023, 2024, 2025, 2026],
            "include_active_projects": True,
        },
        "include_fields": [
            "ApplId",
            "ProjectTitle",
            "AbstractText",
            "Terms",
            "PrincipalInvestigators",
            "Organization",
            "AwardAmount",
            "ProjectNum",
        ],
        "offset": 0,
        "limit": limit,
        "sort_field": "award_amount",
        "sort_order": "desc",
    })


def fetch_pi_history(profile_id: str, exclude_project_nums: set[str], limit: int = 8) -> dict | None:
    """Build an investigator's profile strictly from their OTHER grants (no leakage)."""
    try:
        results = post_nih({
            "criteria": {
                "pi_profile_ids": [int(profile_id)],
                "fiscal_years": [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026],
            },
            "include_fields": ["ProjectNum", "ProjectTitle", "Terms", "Organization"],
            "offset": 0,
            "limit": limit,
            "sort_field": "project_start_date",
            "sort_order": "desc",
        })
    except Exception:
        return None

    titles, terms, depts = [], [], []
    for r in results:
        pnum = str(r.get("project_num") or "").strip()
        if pnum and pnum in exclude_project_nums:
            continue
        t = (r.get("project_title") or "").strip()
        if t and t not in titles:
            titles.append(t)
        for term in (r.get("terms") or "").split(";"):
            term = term.strip()
            if term and term not in terms:
                terms.append(term)
        org = r.get("organization") or {}
        d = (org.get("dept_type") or org.get("org_name") or "").strip()
        if d and d not in depts:
            depts.append(d)

    if not titles and not terms:
        return None

    primary_dept = depts[0] if depts else "Biomedical Research"
    domain_text = f"{primary_dept}. " + " | ".join(titles[:3])
    return {
        "primary_field": primary_dept,
        "domain_text": domain_text[:320],
        "skills_text": ", ".join(terms[:15]),
        "raw_skill_tags": terms[:15],
        "n_prior_grants": len(titles),
    }


def main() -> None:
    seed_queries = [
        ["virtual reality", "rehabilitation"],
        ["machine learning", "oncology", "clinical"],
        ["robotics", "surgery", "sensor"],
        ["wearable", "neurology", "signal processing"],
        ["bioengineering", "drug delivery", "imaging"],
        ["artificial intelligence", "radiology", "workflow"],
        ["telemedicine", "mental health", "mobile"],
    ]

    raw_projects: list[dict] = []
    seen_proj_ids: set[str] = set()
    pi_meta: dict[str, str] = {}
    pi_test_projects: dict[str, set[str]] = {}

    for kw in seed_queries:
        print(f"[seed] Querying NIH RePORTER: {kw}")
        try:
            results = query_seed_grants(kw, limit=100)
        except Exception as e:
            print(f"  [warn] Query failed: {e}")
            continue

        for r in results:
            pid = str(r.get("project_num") or r.get("appl_id") or "").strip()
            if not pid or pid in seen_proj_ids:
                continue
            pis = r.get("principal_investigators") or []
            valid_pis = [
                (str(pi.get("profile_id")).strip(), (pi.get("full_name") or "").strip())
                for pi in pis
                if pi.get("profile_id") is not None and str(pi.get("profile_id")).strip().isdigit()
            ]
            unique_pis = list(dict.fromkeys(valid_pis))
            if len(unique_pis) < 2:
                continue

            seen_proj_ids.add(pid)
            for profile_id, name in unique_pis:
                pi_meta[profile_id] = name
                pi_test_projects.setdefault(profile_id, set()).add(pid)

            raw_projects.append({
                "project_num": pid,
                "title": (r.get("project_title") or "").strip(),
                "abstract": (r.get("abstract_text") or "").strip(),
                "award_amount": r.get("award_amount"),
                "pi_ids": [p[0] for p in unique_pis],
            })
        time.sleep(0.4)

    print(f"\n[history] Fetching independent prior-grant histories for {len(pi_meta)} PIs (excluding test grants)...")
    users: dict[str, dict] = {}
    for idx, (profile_id, name) in enumerate(pi_meta.items(), start=1):
        hist = fetch_pi_history(profile_id, exclude_project_nums=pi_test_projects[profile_id])
        if hist is not None:
            uid = f"nih_{profile_id}"
            users[uid] = {
                "user_id": uid,
                "name": name,
                **hist,
            }
        if idx % 25 == 0 or idx == len(pi_meta):
            print(f"  processed {idx}/{len(pi_meta)} PIs (kept {len(users)} with prior history)")
        time.sleep(0.12)

    projects: list[dict] = []
    for rp in raw_projects:
        kept_uids = [f"nih_{pid}" for pid in rp["pi_ids"] if f"nih_{pid}" in users]
        if len(kept_uids) < 2:
            continue
        projects.append({
            "project_id": f"nih_{rp['project_num']}",
            "title": rp["title"],
            "sanitized_desc": f"{rp['title']}. {rp['abstract']}"[:400],
            "anchor_user_id": kept_uids[0],
            "collaborator_user_ids": kept_uids[1:],
            "award_amount": rp["award_amount"],
            "split": "test",
        })

    users_path = OUT_DIR / "nih_users.jsonl"
    projs_path = OUT_DIR / "nih_projects.jsonl"

    with users_path.open("w", encoding="utf-8") as f:
        for u in users.values():
            f.write(json.dumps(u, ensure_ascii=False) + "\n")

    with projs_path.open("w", encoding="utf-8") as f:
        for p in projects:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\n[done] Saved {len(users)} independent PI profiles to {users_path}")
    print(f"[done] Saved {len(projects)} leak-free multi-PI grants to {projs_path}")


if __name__ == "__main__":
    main()