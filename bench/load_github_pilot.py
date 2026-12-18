import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def gh_get(url: str, token: str | None) -> dict | list:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "brainchain-bench-pilot",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_contributor_profile(login: str, exclude_full_name: str, token: str | None) -> dict | None:
    try:
        user = gh_get(f"https://api.github.com/users/{login}", token)
        if not isinstance(user, dict) or user.get("type") != "User":
            return None
        repos = gh_get(f"https://api.github.com/users/{login}/repos?sort=updated&per_page=10", token)
        if not isinstance(repos, list):
            return None
        langs: set[str] = set()
        other_topics: set[str] = set()
        for r in repos:
            if r.get("full_name") == exclude_full_name or r.get("fork"):
                continue
            if r.get("language"):
                langs.add(r["language"])
            for t in r.get("topics") or []:
                other_topics.add(t)
        if not langs and not user.get("bio"):
            return None
        return {
            "user_id": login,
            "bio": user.get("bio") or "",
            "languages": sorted(langs),
            "topics": sorted(other_topics),
            "skills_text": ", ".join(sorted(langs)) or (user.get("bio") or "software engineering"),
            "domain_text": ", ".join(sorted(other_topics)[:8]) or (user.get("bio") or "general software"),
        }
    except Exception as exc:
        print(f"    [skip user {login}] {exc}", flush=True)
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-repos", type=int, default=30)
    parser.add_argument("--topic", type=str, default="hackathon")
    parser.add_argument("--output", type=Path, default=Path("bench/data/raw_teams.jsonl"))
    args = parser.parse_args()

    token = os.getenv("GITHUB_TOKEN")
    if not token:
        print("ERROR: GITHUB_TOKEN is not set in this shell.", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    query = urllib.parse.quote(f"topic:{args.topic} stars:>5")
    search_url = f"https://api.github.com/search/repositories?q={query}&sort=stars&order=desc&per_page={min(args.max_repos, 100)}"
    print(f"Searching GitHub: {search_url}", flush=True)

    data = gh_get(search_url, token)
    items = data.get("items", []) if isinstance(data, dict) else []
    print(f"Found {len(items)} candidate repos for topic '{args.topic}'.", flush=True)

    saved = 0
    with args.output.open("w", encoding="utf-8") as out_f:
        for i, repo in enumerate(items, start=1):
            full_name = repo.get("full_name")
            desc = (repo.get("description") or "").strip()
            if not full_name or not desc:
                print(f"[{i}/{len(items)}] SKIP {full_name} (empty description)", flush=True)
                continue

            try:
                contribs = gh_get(f"https://api.github.com/repos/{full_name}/contributors?per_page=8", token)
            except urllib.error.HTTPError as exc:
                print(f"[{i}/{len(items)}] HTTP {exc.code} on {full_name} contributors", flush=True)
                continue

            if not isinstance(contribs, list) or len(contribs) < 2:
                print(f"[{i}/{len(items)}] SKIP {full_name} (<2 contributors)", flush=True)
                continue

            members = []
            for c in contribs[:6]:
                login = c.get("login")
                if not login or login.endswith("[bot]"):
                    continue
                profile = fetch_contributor_profile(login, full_name, token)
                if profile:
                    members.append(profile)
                if len(members) >= 4:
                    break

            if len(members) < 2:
                print(f"[{i}/{len(items)}] SKIP {full_name} (only {len(members)} usable member profiles)", flush=True)
                continue

            record = {
                "project_id": full_name,
                "name": repo.get("name"),
                "description": desc,
                "topics": repo.get("topics") or [],
                "language": repo.get("language") or "",
                "members": members,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            saved += 1
            print(f"[{i}/{len(items)}] SAVED #{saved}: {full_name} ({len(members)} members)", flush=True)

    print(f"\nDONE. Saved {saved} teams to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()