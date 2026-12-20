import json
import os
import random
import time
from pathlib import Path
from typing import Any

import requests

from bench.guardrails import is_valid_human_profile, is_valid_project_repo

GITHUB_API = "https://api.github.com"


def gh_headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def gh_get(url: str, params: dict[str, Any] | None = None, retries: int = 3) -> Any:
    for attempt in range(retries):
        resp = requests.get(url, headers=gh_headers(), params=params, timeout=20)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 403 and "rate limit" in resp.text.lower():
            reset_ts = int(resp.headers.get("X-RateLimit-Reset", time.time() + 30))
            wait_s = max(5, reset_ts - int(time.time()) + 2)
            print(f"[rate-limit] Sleeping {wait_s}s...")
            time.sleep(wait_s)
            continue
        if resp.status_code in (404, 422, 451):
            return None
        time.sleep(1.5 * (attempt + 1))
    return None


def fetch_user_profile(login: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if login in cache:
        return cache[login]

    user_json = gh_get(f"{GITHUB_API}/users/{login}")
    if not user_json:
        return None

    repos_json = gh_get(f"{GITHUB_API}/users/{login}/repos", params={"per_page": 20, "sort": "updated"}) or []
    langs = sorted({r["language"] for r in repos_json if r.get("language")})
    topics = sorted({t for r in repos_json for t in (r.get("topics") or [])})
    bio = (user_json.get("bio") or "").strip()

    domain_parts = [bio] if bio else []
    if topics:
        domain_parts.append(" ".join(topics[:12]))
    domain_text = " | ".join(domain_parts).strip() or "software engineering"

    profile = {
        "user_id": login,
        "type": user_json.get("type", "User"),
        "domain_text": domain_text,
        "skills_text": ", ".join(langs),
        "raw_skill_tags": langs,
    }
    cache[login] = profile
    return profile


def main(target_teams: int = 150) -> None:
    data_dir = Path("bench/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    queries = [
        "topic:hackathon stars:>15",
        "topic:hackathon-project stars:>10",
        "topic:hackathon-winner stars:>5",
        "hackathon in:description stars:>25",
    ]

    seen_repos: set[str] = set()
    user_cache: dict[str, dict[str, Any]] = {}
    valid_teams: list[dict[str, Any]] = []
    users_out: dict[str, dict[str, Any]] = {}
    projects_out: list[dict[str, Any]] = []

    skipped_repos = 0
    skipped_users = 0

    for q in queries:
        if len(valid_teams) >= target_teams:
            break
        for page in range(1, 6):
            if len(valid_teams) >= target_teams:
                break
            print(f"[search] q='{q}' page={page} | clean_teams={len(valid_teams)}/{target_teams}")
            data = gh_get(
                f"{GITHUB_API}/search/repositories",
                params={"q": q, "sort": "stars", "order": "desc", "per_page": 30, "page": page},
            )
            items = (data or {}).get("items", [])
            if not items:
                break

            for repo in items:
                if len(valid_teams) >= target_teams:
                    break
                full_name = repo.get("full_name", "")
                if not full_name or full_name in seen_repos:
                    continue
                seen_repos.add(full_name)

                desc = (repo.get("description") or "").strip()
                ok_repo, reason = is_valid_project_repo({"project_id": full_name, "sanitized_desc": desc})
                if not ok_repo:
                    skipped_repos += 1
                    continue

                contribs = gh_get(f"{GITHUB_API}/repos/{full_name}/contributors", params={"per_page": 10}) or []
                if len(contribs) < 2:
                    skipped_repos += 1
                    continue

                clean_members: list[str] = []
                for c in contribs:
                    login = c.get("login", "")
                    if not login or c.get("type", "User") != "User":
                        skipped_users += 1
                        continue
                    prof = fetch_user_profile(login, user_cache)
                    if not prof:
                        skipped_users += 1
                        continue
                    ok_user, _ = is_valid_human_profile(prof)
                    if not ok_user:
                        skipped_users += 1
                        continue
                    clean_members.append(login)
                    users_out[login] = prof
                    if len(clean_members) >= 5:
                        break

                if len(clean_members) < 2:
                    skipped_repos += 1
                    continue

                team_record = {
                    "project_id": full_name,
                    "sanitized_desc": desc,
                    "anchor_user_id": clean_members[0],
                    "teammate_user_ids": clean_members[1:],
                    "contributors": clean_members,
                    "topics": repo.get("topics") or [],
                    "language": repo.get("language") or "",
                }
                valid_teams.append(team_record)
                projects_out.append(team_record)
                print(f"  + [{len(valid_teams)}/{target_teams}] {full_name} ({len(clean_members)} clean members)")

    # Deterministic 70/30 train/test split
    random.seed(42)
    indices = list(range(len(projects_out)))
    random.shuffle(indices)
    split_cut = int(0.7 * len(indices))
    train_idx = set(indices[:split_cut])
    for i, proj in enumerate(projects_out):
        proj["split"] = "train" if i in train_idx else "test"

    # Write outputs to isolated files
    with (data_dir / "clean_150_raw_teams.jsonl").open("w", encoding="utf-8") as f:
        for t in valid_teams:
            f.write(json.dumps(t) + "\n")

    with (data_dir / "clean_150_projects.jsonl").open("w", encoding="utf-8") as f:
        for p in projects_out:
            f.write(json.dumps(p) + "\n")

    with (data_dir / "clean_150_users.jsonl").open("w", encoding="utf-8") as f:
        for u in users_out.values():
            f.write(json.dumps(u) + "\n")

    print("\n=== CLEAN 150-TEAM PULL COMPLETE ===")
    print(f"Clean teams saved : {len(valid_teams)} (train={len(train_idx)}, test={len(projects_out) - len(train_idx)})")
    print(f"Clean users saved : {len(users_out)}")
    print(f"Skipped repos     : {skipped_repos}")
    print(f"Skipped users     : {skipped_users}")


if __name__ == "__main__":
    main(target_teams=150)
