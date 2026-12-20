import re
from typing import Any

BOT_SUBSTRINGS = (
    "bot",
    "greenkeeper",
    "dependabot",
    "renovate",
    "github-actions",
    "codecov",
    "snyk",
    "opensource",
)

NON_PROJECT_REPO_TERMS = (
    "awesome",
    "curated list",
    "collection of",
    "list of hackathon",
    "resources for",
    "hackathon-list",
    "boilerplate",
    "starter-template",
)

IDEA_INTENT_MARKERS = (
    "build a",
    "building a",
    "looking for",
    "need a",
    "seeking a",
    "my idea",
    "our idea",
    "problem statement",
    "platform that",
    "app that",
    "system that",
    "want to create",
    "working on",
)


def is_valid_human_profile(user: dict[str, Any]) -> tuple[bool, str]:
    """Filters out bots, org accounts, and empty/generic skill profiles."""
    uid = str(user.get("user_id", "")).lower().strip()
    if not uid:
        return False, "empty_user_id"

    if user.get("type", "User") != "User":
        return False, "non_user_account_type"

    if uid.endswith("[bot]") or uid.endswith("-bot") or any(tok in uid for tok in BOT_SUBSTRINGS):
        return False, f"bot_or_org_account:{uid}"

    raw_tags = user.get("raw_skill_tags") or []
    skills_text = str(user.get("skills_text") or "").strip()
    if len(raw_tags) == 0 and len(skills_text) < 3:
        return False, "empty_skills_profile"

    return True, "ok"


def is_valid_project_repo(project: dict[str, Any]) -> tuple[bool, str]:
    """Filters out awesome-lists, curated link collections, and empty descriptions."""
    pid = str(project.get("project_id", "")).lower()
    desc = str(project.get("sanitized_desc") or project.get("description") or "").lower().strip()

    if any(term in pid for term in NON_PROJECT_REPO_TERMS):
        return False, f"non_project_repo_name:{pid}"

    if any(term in desc for term in NON_PROJECT_REPO_TERMS):
        return False, "non_project_description"

    if len(desc) < 15:
        return False, "description_too_short"

    return True, "ok"


def check_role_mismatch(selected_role: str, input_text: str, raw_skill_tags: list[str] | None = None) -> dict[str, Any]:
    """
    Detects if a user accidentally selected Alpha without a project idea,
    or selected Beta while entering a project pitch/idea.
    """
    role = selected_role.upper().strip()
    text = (input_text or "").lower().strip()
    words = re.findall(r"[a-zA-Z0-9\+\#]+", text)
    tags = raw_skill_tags or []

    has_idea_signal = any(marker in text for marker in IDEA_INTENT_MARKERS)
    looks_like_skill_list_only = len(words) <= 6 and not has_idea_signal

    if role == "ALPHA":
        if len(words) < 6 or looks_like_skill_list_only:
            return {
                "mismatch": True,
                "selected_role": "ALPHA",
                "suggested_role": "BETA",
                "reason": "Input looks short or like a skill list rather than a concrete project idea.",
            }
    elif role == "BETA":
        if has_idea_signal and len(words) >= 10:
            return {
                "mismatch": True,
                "selected_role": "BETA",
                "suggested_role": "ALPHA",
                "reason": "Input reads like a project idea or team-search pitch. Switch to Alpha to run LLM-1 role-gap decomposition.",
            }

    return {
        "mismatch": False,
        "selected_role": role,
        "suggested_role": role,
        "reason": f"Consistent with {role} onboarding ({len(tags)} skill tags).",
    }
