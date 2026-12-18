import argparse
import json
import random
import re
from pathlib import Path
from typing import Any


def sanitize_description(text: str, member_names: list[str]) -> str:
    """
    Zero-Leakage Query Rule:
    Strip author/teammate names and common attribution phrases before LLM-1 sees the text.
    """
    cleaned = text
    # Remove common attribution sentences/clauses
    cleaned = re.sub(
        r"(?i)\b(built by|created by|made by|developed by|team members?:|contributors?:)[^.\n]*",
        "",
        cleaned,
    )
    for name in member_names:
        if not name or len(name.strip()) < 2:
            continue
        pattern = re.compile(re.escape(name.strip()), re.IGNORECASE)
        cleaned = pattern.sub("[REDACTED]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def jaccard_similarity(tags_a: set[str], tags_b: set[str]) -> float:
    if not tags_a or not tags_b:
        return 0.0
    return len(tags_a & tags_b) / len(tags_a | tags_b)


def compute_team_avg_skill_similarity(
    member_ids: list[str],
    user_tags_map: dict[str, set[str]],
) -> float:
    if len(member_ids) < 2:
        return 1.0
    sims = []
    for i in range(len(member_ids)):
        for j in range(i + 1, len(member_ids)):
            sims.append(
                jaccard_similarity(
                    user_tags_map.get(member_ids[i], set()),
                    user_tags_map.get(member_ids[j], set()),
                )
            )
    return sum(sims) / len(sims) if sims else 0.0


def build_anti_leakage_dataset(
    raw_teams_path: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    seed: int = 42,
) -> None:
    """
    Expected input format (JSONL), one project team per line:
    {
      "project_id": "proj_001",
      "description": "Autonomous drone that detects tomato blight...",
      "domain": "Precision Agriculture",
      "members": [
        {
          "user_id": "u_1",
          "name": "Alice",
          "bio_domain": "Agronomy and plant pathology",
          "bio_skills": "Field trials, soil science, GIS",
          "skill_tags": ["agronomy", "gis", "soil-science"],
          "other_projects": [
            {"domain": "Crop yield modeling", "skills": ["r", "statistics"]}
          ]
        },
        ...
      ]
    }
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_teams: list[dict[str, Any]] = []
    with raw_teams_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_teams.append(json.loads(line))

    if not raw_teams:
        raise ValueError(f"No teams found in {raw_teams_path}")

    rng.shuffle(raw_teams)
    split_idx = int(len(raw_teams) * train_ratio)

    users_by_id: dict[str, dict[str, Any]] = {}
    user_tags_map: dict[str, set[str]] = {}
    processed_projects: list[dict[str, Any]] = []

    # 1. Build zero-leakage user profiles (strictly bio + OTHER projects)
    for idx, team in enumerate(raw_teams):
        split = "train" if idx < split_idx else "test"
        members = team.get("members", [])
        if len(members) < 2:
            continue

        member_names = [m.get("name", "") for m in members]
        sanitized_desc = sanitize_description(team.get("description", ""), member_names)

        for m in members:
            uid = m["user_id"]
            if uid not in users_by_id:
                other_domains = [
                    p.get("domain", "") for p in m.get("other_projects", []) if p.get("domain")
                ]
                other_skills = [
                    s
                    for p in m.get("other_projects", [])
                    for s in p.get("skills", [])
                ]
                tags = sorted(
                    {t.strip().lower() for t in (m.get("skill_tags", []) + other_skills) if t.strip()}
                )
                domain_parts = [m.get("bio_domain", "").strip()] + other_domains
                domain_text = "; ".join(p for p in domain_parts if p) or "General Technology"
                skills_text = (
                    f"{m.get('bio_skills', '').strip()}; {', '.join(tags)}".strip("; ")
                    or "General Engineering"
                )

                users_by_id[uid] = {
                    "user_id": uid,
                    "split": split,
                    "domain_text": domain_text,
                    "skills_text": skills_text,
                    "raw_skill_tags": tags,
                    "geo_region": m.get("geo_region", "GLOBAL"),
                }
                user_tags_map[uid] = set(tags)

        anchor_id = members[0]["user_id"]
        teammate_ids = [m["user_id"] for m in members[1:]]
        avg_sim = compute_team_avg_skill_similarity(
            [anchor_id] + teammate_ids,
            user_tags_map,
        )

        processed_projects.append(
            {
                "project_id": team["project_id"],
                "split": split,
                "domain": team.get("domain", ""),
                "sanitized_desc": sanitized_desc,
                "anchor_user_id": anchor_id,
                "teammate_user_ids": teammate_ids,
                "avg_team_skill_sim": round(avg_sim, 4),
            }
        )

    # 2. Label Cross-Role Complementary Subset (below median inter-team skill similarity)
    sims = sorted(p["avg_team_skill_sim"] for p in processed_projects)
    median_sim = sims[len(sims) // 2] if sims else 0.0
    for p in processed_projects:
        p["is_complementary"] = p["avg_team_skill_sim"] < median_sim

    # 3. Write outputs
    users_out = output_dir / "users.jsonl"
    projects_out = output_dir / "projects.jsonl"

    with users_out.open("w", encoding="utf-8") as f:
        for u in users_by_id.values():
            f.write(json.dumps(u) + "\n")

    with projects_out.open("w", encoding="utf-8") as f:
        for p in processed_projects:
            f.write(json.dumps(p) + "\n")

    comp_count = sum(1 for p in processed_projects if p["is_complementary"])
    train_count = sum(1 for p in processed_projects if p["split"] == "train")
    test_count = len(processed_projects) - train_count
    print(
        f"Built BrainChain-Bench: {len(processed_projects)} projects "
        f"(train={train_count}, test={test_count}, complementary={comp_count}, "
        f"median_sim={median_sim:.4f}) | {len(users_by_id)} unique users -> {output_dir}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build zero-leakage BrainChain-Bench dataset")
    parser.add_argument("--input", type=Path, required=True, help="Raw teams JSONL path")
    parser.add_argument("--output", type=Path, default=Path("bench/data"), help="Output directory")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_anti_leakage_dataset(args.input, args.output, args.train_ratio, args.seed)