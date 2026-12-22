import json
import re
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
USERS_PATH = DATA / "nih_users.jsonl"
PROJECTS_PATH = DATA / "nih_projects.jsonl"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Domain / problem / population terms -> move STRICTLY to domain_text
DOMAIN_PATTERNS = re.compile(
    r"\b("
    r"human|humans|adult|adults|patient|patients|child|children|pediatric|elderly|aging|"
    r"male|female|men|women|animal|mice|mouse|rat|rats|rodent|monkey|primate|in vivo|in vitro|"
    r"clinical|trial|trials|hospital|clinic|outpatient|inpatient|health|healthcare|public health|"
    r"medical|medicine|disease|diseases|disorder|syndrome|symptom|diagnosis|diagnostic|prognosis|"
    r"therapy|therapeutic|treatment|intervention|care|rehabilitation|recovery|outcome|outcomes|"
    r"cancer|tumor|tumour|oncology|carcinoma|leukemia|metastasis|stroke|brain|neurolog|neural|"
    r"parkinson|alzheimer|epilepsy|seizure|dementia|depression|anxiety|mental|psychiatric|"
    r"diabetes|cardiac|cardiovascular|heart|lung|pulmonary|renal|kidney|liver|hepatic|bone|"
    r"pain|injury|wound|infection|virus|viral|bacteria|immune|immunology|inflammation|"
    r"surgery|surgical|biopsy|screening|prevention|risk|survival|cohort|epidemiology|"
    r"drug|drugs|pharmac|medication|vaccine|dosing|toxicity|safety|efficacy|placebo|"
    r"gene|genes|genetic|genomic|protein|cell|cells|cellular|tissue|organ|blood|serum|plasma"
    r")\b",
    re.IGNORECASE,
)

# Execution / method / tool / hardware / computational terms -> keep in skills_text
METHOD_PATTERNS = re.compile(
    r"\b("
    r"algorithm|algorithms|machine learning|deep learning|neural network|cnn|rnn|transformer|llm|"
    r"artificial intelligence|ai|computer vision|nlp|natural language|reinforcement learning|"
    r"statistical|statistics|bayesian|regression|classification|clustering|segmentation|optimization|"
    r"simulation|modeling|modelling|computational|data science|bioinformatics|pipeline|software|"
    r"python|matlab|unity|vr|virtual reality|augmented reality|ar|xr|haptic|gamification|"
    r"robot|robotics|robotic|autonomous|actuator|control|kinematics|mechatronics|prosthe|"
    r"sensor|sensors|wearable|wearables|iot|embedded|firmware|microcontroller|signal processing|"
    r"eeg|ecg|emg|fmri|mri|ct|pet|ultrasound|optical|imaging|microscopy|spectroscopy|tomography|"
    r"assay|pcr|sequencing|crispr|mass spec|chromatography|microfluidic|nanoparticle|polymer|"
    r"biomaterial|scaffold|membrane|3d print|fabrication|electrophysiology|opto|laser|acoustic|"
    r"mobile|app|smartphone|telemetry|wireless|bluetooth|cloud|dashboard|visualization|interface|ux"
    r")\b",
    re.IGNORECASE,
)


def split_domain_and_skills(raw_tags: list[str], fallback_domain: str) -> tuple[str, str, int]:
    """Separate topic/domain tags from execution/method tags."""
    domain_tags, method_tags = [], []
    for tag in raw_tags:
        t = tag.strip()
        if not t:
            continue
        is_method = bool(METHOD_PATTERNS.search(t))
        is_domain = bool(DOMAIN_PATTERNS.search(t))
        if is_method and not is_domain:
            method_tags.append(t)
        elif is_method and is_domain:
            # Mixed tag (e.g., "clinical machine learning"): keep only in methods if it specifies a tool/method
            method_tags.append(t)
        elif is_domain:
            domain_tags.append(t)
        else:
            # Ambiguous tags default to domain so they don't inflate skill similarity
            domain_tags.append(t)

    new_domain = f"{fallback_domain}. " + ", ".join(domain_tags[:12])
    new_skills = ", ".join(method_tags[:12]) if method_tags else "general methodology"
    return new_domain[:350], new_skills, len(method_tags)


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def evaluate(label: str, ed, es, vs, ep, projects, u2i):
    rng = np.random.default_rng(42)
    true_d, true_s, rand_d, rand_s = [], [], [], []
    for p in projects:
        a = p["anchor_user_id"]
        if a not in u2i:
            continue
        ai = u2i[a]
        for c in p["collaborator_user_ids"]:
            if c not in u2i or c == a:
                continue
            ci = u2i[c]
            true_d.append(float(bcos(ed[ci:ci+1], ed[ai])[0]))
            true_s.append(float(bcos(es[ci:ci+1], es[ai])[0]))
            ri = int(rng.integers(0, len(ed)))
            while ri == ai:
                ri = int(rng.integers(0, len(ed)))
            rand_d.append(float(bcos(ed[ri:ri+1], ed[ai])[0]))
            rand_s.append(float(bcos(es[ri:ri+1], es[ai])[0]))

    print(f"\n================ {label} ================")
    print(f"True co-PIs: d_sim = {np.mean(true_d):.3f} | s_sim = {np.mean(true_s):.3f} (n={len(true_s)} pairs)")
    print(f"Random:      d_sim = {np.mean(rand_d):.3f} | s_sim = {np.mean(rand_s):.3f}")
    print(f"Skill gap (True - Random): {np.mean(true_s) - np.mean(rand_s):+.3f}")

    for name, mu_s in [("dense_cosine", None), ("brainchain_mu070", 0.70), ("brainchain_mu075", 0.75), ("brainchain_mu080", 0.80), ("brainchain_mu085", 0.85)]:
        hits5, rrs = [], []
        for pi, p in enumerate(projects):
            a = p["anchor_user_id"]
            targets = {u2i[c] for c in p["collaborator_user_ids"] if c in u2i and c != a}
            if a not in u2i or not targets:
                continue
            ai = u2i[a]
            if mu_s is None:
                scores = vs @ vs[ai]
            else:
                d_sim = bcos(ed, ed[ai])
                s_sim = bcos(es, es[ai])
                t_fit = bcos(es, ep[pi])
                scores = 0.8 * np.sqrt(np.clip(d_sim * gaussian(s_sim, mu_s, 0.22), 0.0, 1.0)) + 0.2 * t_fit
            scores[ai] = -1e9
            ranked = np.argsort(-scores)
            hits5.append(1.0 if (targets & set(ranked[:5].tolist())) else 0.0)
            rr = 0.0
            for rank, idx in enumerate(ranked, start=1):
                if idx in targets:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
        print(f"  {name:18s} | Recall@5 = {np.mean(hits5)*100:5.2f}% | MRR = {np.mean(rrs):.4f}")


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    u2i = {u["user_id"]: i for i, u in enumerate(users)}

    print(f"[load] {len(users)} investigators, {len(projects)} multi-PI grants")
    model = SentenceTransformer(MODEL_NAME)

    # BEFORE (raw mixed tags)
    raw_d = [u.get("domain_text") or u.get("primary_field") or "" for u in users]
    raw_s = [u.get("skills_text") or "" for u in users]
    raw_v = [f"{d} | {s}" for d, s in zip(raw_d, raw_s)]
    proj_t = [p.get("sanitized_desc") or p.get("title") or "" for p in projects]

    ed_raw = model.encode(raw_d, normalize_embeddings=True, show_progress_bar=False)
    es_raw = model.encode(raw_s, normalize_embeddings=True, show_progress_bar=False)
    vs_raw = model.encode(raw_v, normalize_embeddings=True, show_progress_bar=False)
    ep = model.encode(proj_t, normalize_embeddings=True, show_progress_bar=False)

    evaluate("BEFORE (Raw Mixed NIH Terms)", ed_raw, es_raw, vs_raw, ep, projects, u2i)

    # AFTER (Domain bleed stripped out of skills_text)
    clean_d, clean_s, n_methods = [], [], []
    for u in users:
        nd, ns, nm = split_domain_and_skills(u.get("raw_skill_tags") or [], u.get("domain_text") or u.get("primary_field") or "")
        clean_d.append(nd)
        clean_s.append(ns)
        n_methods.append(nm)

    print(f"\n[decontamination] Avg pure method/tool tags kept per PI: {np.mean(n_methods):.1f} "
          f"(PIs with >=1 method tag: {sum(x > 0 for x in n_methods)}/{len(users)})")

    clean_v = [f"{d} | {s}" for d, s in zip(clean_d, clean_s)]
    ed_clean = model.encode(clean_d, normalize_embeddings=True, show_progress_bar=False)
    es_clean = model.encode(clean_s, normalize_embeddings=True, show_progress_bar=False)
    vs_clean = model.encode(clean_v, normalize_embeddings=True, show_progress_bar=False)

    evaluate("AFTER (Domain-Decontaminated Skills)", ed_clean, es_clean, vs_clean, ep, projects, u2i)


if __name__ == "__main__":
    main()