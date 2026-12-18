import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return (vec / norm).astype(np.float32)


def local_fallback_embed(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic zero-cost fallback embedding for offline smoke testing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [
        t.strip().lower()
        for t in text.replace(",", " ").replace(";", " ").split()
        if t.strip()
    ]
    if not tokens:
        tokens = ["empty"]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    return l2_normalize(vec)


def get_clients(dim: int = 64):
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_key)

        def _gemini_embed(text: str) -> np.ndarray:
            for attempt in range(4):
                try:
                    resp = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=text,
                        config=types.EmbedContentConfig(output_dimensionality=dim),
                    )
                    # Stay safely under the 100 req/min free-tier quota
                    time.sleep(0.65)
                    vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
                    return l2_normalize(vec)
                except Exception as exc:
                    msg = str(exc)
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        wait = 60
                        print(f"    [429 rate limit] sleeping {wait}s ({attempt + 1}/4)...", flush=True)
                        time.sleep(wait)
                    elif (
                        "503" in msg
                        or "UNAVAILABLE" in msg
                        or "500" in msg
                        or "ConnectError" in type(exc).__name__
                        or "EOF" in msg
                        or "timed out" in msg.lower()
                    ):
                        wait = 10 * (attempt + 1)
                        print(f"    [transient error: {type(exc).__name__}] sleeping {wait}s ({attempt + 1}/4)...", flush=True)
                        time.sleep(wait)
                    else:
                        raise
            raise RuntimeError("Exceeded retry limit for _gemini_embed")

        def _gemini_llm1_role_gap(project_desc: str, anchor_skills: list[str]) -> str:
            prompt = (
                "You are LLM-1, the Role-Gap Projection Engine for a teammate recommender.\n"
                f"Project idea: {project_desc}\n"
                f"Skills the project owner ALREADY has (EXCLUDE these): {', '.join(anchor_skills) or 'none'}\n\n"
                "In 1 concise sentence (max 35 words), list ONLY the missing technical skills and role "
                "needed in a complementary teammate. Do not repeat the owner's existing skills."
            )
            for attempt in range(4):
                try:
                    resp = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt,
                    )
                    time.sleep(0.65)
                    return (resp.text or "").strip() or project_desc
                except Exception as exc:
                    msg = str(exc)
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        wait = 60
                        print(f"    [429 rate limit] sleeping {wait}s ({attempt + 1}/4)...", flush=True)
                        time.sleep(wait)
                    elif (
                        "503" in msg
                        or "UNAVAILABLE" in msg
                        or "500" in msg
                        or "ConnectError" in type(exc).__name__
                        or "EOF" in msg
                        or "timed out" in msg.lower()
                    ):
                        wait = 10 * (attempt + 1)
                        print(f"    [transient error: {type(exc).__name__}] sleeping {wait}s ({attempt + 1}/4)...", flush=True)
                        time.sleep(wait)
                    else:
                        raise
            return project_desc

        print(
            "Using Google AI Studio (gemini-embedding-001 + gemini-2.5-flash)",
            flush=True,
        )
        return _gemini_embed, _gemini_llm1_role_gap

    print(
        "GEMINI_API_KEY not set — using deterministic local fallback embeddings.",
        flush=True,
    )
    return (lambda text: local_fallback_embed(text, dim=dim)), None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def generate_embeddings_npz(
    data_dir: Path,
    output_path: Path,
    subvector_dim: int = 64,
    use_llm1: bool = False,
) -> None:
    users = load_jsonl(data_dir / "users.jsonl")
    projects = load_jsonl(data_dir / "projects.jsonl")
    if not users:
        raise ValueError(f"No users found in {data_dir / 'users.jsonl'}")

    user_map = {u["user_id"]: u for u in users}
    embed_fn, llm1_fn = get_clients(dim=subvector_dim)

    user_ids: list[str] = []
    e_domains: list[np.ndarray] = []
    e_skills: list[np.ndarray] = []

    print(f"Embedding {len(users)} users (dim={subvector_dim} per slice)...", flush=True)
    for idx, u in enumerate(users, start=1):
        user_ids.append(u["user_id"])
        e_domains.append(embed_fn(u["domain_text"]))
        e_skills.append(embed_fn(u["skills_text"]))
        if idx % 10 == 0 or idx == len(users):
            print(f"  Embedded {idx}/{len(users)} users", flush=True)

    project_ids: list[str] = []
    target_e_skills: list[np.ndarray] = []

    run_llm1 = use_llm1 and llm1_fn is not None
    print(f"Embedding {len(projects)} project targets (use_llm1={run_llm1})...", flush=True)
    for idx, p in enumerate(projects, start=1):
        project_ids.append(p["project_id"])
        desc = p.get("sanitized_desc") or p.get("domain") or "General software project"
        if run_llm1:
            anchor_skills = user_map.get(p["anchor_user_id"], {}).get("raw_skill_tags", [])
            role_gap_text = llm1_fn(desc, anchor_skills)
            target_e_skills.append(embed_fn(role_gap_text))
        else:
            target_e_skills.append(embed_fn(desc))
        if idx % 5 == 0 or idx == len(projects):
            print(f"  Embedded {idx}/{len(projects)} projects", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        user_ids=np.asarray(user_ids, dtype=object),
        e_domains=np.vstack(e_domains).astype(np.float32),
        e_skills=np.vstack(e_skills).astype(np.float32),
        project_ids=np.asarray(project_ids, dtype=object),
        target_e_skills=np.vstack(target_e_skills).astype(np.float32),
    )
    print(f"Saved embeddings to {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate bench/data/embeddings.npz with Gemini or fallback"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("bench/data"))
    parser.add_argument("--output", type=Path, default=Path("bench/data/embeddings.npz"))
    parser.add_argument("--subvector-dim", type=int, default=64)
    parser.add_argument(
        "--use-llm1",
        action="store_true",
        help="Run real LLM-1 role-gap inference on projects",
    )
    args = parser.parse_args()
    generate_embeddings_npz(
        args.data_dir, args.output, args.subvector_dim, args.use_llm1
    )