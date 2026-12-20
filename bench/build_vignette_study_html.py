import csv
import json
import random
from pathlib import Path

OUT_DIR = Path("bench/data/human_study_vignettes")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 30 high-contrast interdisciplinary scenarios:
# Each has a concrete problem boundary, an anchor, a homophily (same-field) peer,
# and a complementary (cross-field, missing-execution) specialist.
SCENARIOS = [
    {
        "id": "V01",
        "project": "Gamified VR physical therapy system so stroke rehab patients actually enjoy daily home arm exercises.",
        "anchor": "Neurologist / Stroke Rehab Physician (Clinical trials, motor recovery protocols, patient safety)",
        "homophily": ("Physical Medicine Specialist", "Neurological rehab, clinical outcome scoring, outpatient therapy guidelines",
                      "Brings deep clinical validation of stroke recovery milestones and ensures home exercises follow safe medical protocols."),
        "complementary": ("VR Game Developer (Unity / C#)", "3D interaction design, motion-tracking feedback loops, player retention",
                          "Translates repetitive rehab motions into engaging adaptive VR challenges that directly address patient dropout rates."),
    },
    {
        "id": "V02",
        "project": "Low-cost drone imaging tool to detect early fungal blight in smallholder tomato farms before crops fail.",
        "anchor": "Agronomist / Plant Pathologist (Crop disease pathology, field sampling, fungicide schedules)",
        "homophily": ("Crop Protection Researcher", "Fungal lifecycle analysis, soil-borne pathogens, greenhouse disease trials",
                      "Strengthens laboratory confirmation of blight strains and improves field-level treatment recommendations for farmers."),
        "complementary": ("Computer Vision / Edge-AI Engineer", "Multispectral image segmentation, lightweight CNNs, drone telemetry",
                          "Automates early blight detection from drone photos in real time so farmers can act days before visible symptoms spread."),
    },
    {
        "id": "V03",
        "project": "Interactive courtroom simulator to help law students practice cross-examination under realistic pressure.",
        "anchor": "Trial Law Professor (Evidence rules, cross-examination tactics, appellate brief drafting)",
        "homophily": ("Litigation Clinic Director", "Mock trial coaching, objection procedures, legal ethics instruction",
                      "Refines realistic witness scripts and guarantees that procedural objections and scoring follow courtroom standards."),
        "complementary": ("Conversational AI / Narrative Game Designer", "Branching dialogue engines, LLM persona control, real-time pacing",
                          "Builds responsive witness agents that react dynamically to student questioning styles rather than following static scripts."),
    },
    {
        "id": "V04",
        "project": "Wearable haptic wristband that helps deaf musicians feel live rhythm and bass transitions on stage.",
        "anchor": "Audio DSP / Acoustics Engineer (Signal filtering, FFT beat tracking, low-latency audio)",
        "homophily": ("Music Information Retrieval Engineer", "Tempo estimation, onset detection, real-time spectral analysis",
                      "Improves beat-tracking accuracy in noisy concert environments and reduces audio-processing latency below 15 ms."),
        "complementary": ("Occupational Therapist / Deaf Accessibility Specialist", "Tactile sensory mapping, vibrotactile comfort, user testing with deaf performers",
                          "Designs distinct haptic patterns matched to human skin sensitivity so musicians distinguish kick, snare, and tempo cues effortlessly."),
    },
    {
        "id": "V05",
        "project": "Explainable alert dashboard that warns ER nurses about early sepsis risk without causing alarm fatigue.",
        "anchor": "Critical Care Data Scientist (Time-series ML, EHR feature engineering, ROC/calibration)",
        "homophily": ("Clinical ML Researcher", "Survival modeling, multimodal ICU datasets, benchmark validation",
                      "Pushes model AUROC higher on retrospective ICU cohorts and tightens cross-hospital calibration metrics."),
        "complementary": ("Emergency Department Charge Nurse / Human Factors Lead", "Clinical triage workflows, shift handoffs, cognitive load reduction",
                          "Shapes alert timing and concise visual layout to fit fast ER rounds so nurses actually trust and act on warnings."),
    },
    {
        "id": "V06",
        "project": "Passive-cooling bus shelter for extreme heatwaves in dense Indian cities without requiring grid electricity.",
        "anchor": "Thermodynamics / Building Physics Engineer (Radiative cooling, airflow CFD, thermal mass)",
        "homophily": ("HVAC Simulation Specialist", "Heat-transfer modeling, EnergyPlus audits, microclimate CFD",
                      "Validates peak afternoon temperature drops and optimizes roof overhang geometry under high-humidity conditions."),
        "complementary": ("Urban Industrial Designer / Civic Planner", "Commuter ergonomics, vandal-resistant local materials, municipal permitting",
                          "Turns the thermal concept into a modular, maintainable public shelter that fits narrow sidewalks and local fabrication budgets."),
    },
    {
        "id": "V07",
        "project": "Micro-insurance product that pays small coastal fishers automatically when wave height stops them from sailing.",
        "anchor": "Actuarial Scientist (Parametric risk pricing, tail-loss modeling, reinsurance treaties)",
        "homophily": ("Quantitative Risk Analyst", "Extreme-value distributions, catastrophe curves, portfolio solvency stress-tests",
                      "Refines premium calculations and ensures payout reserves remain solvent during consecutive cyclone seasons."),
        "complementary": ("Marine Meteorologist / Satellite Oceanographer", "Buoy telemetry, wave-height hindcasts, coastal weather APIs",
                          "Defines reliable, tamper-proof satellite wave triggers so payouts happen automatically without disputed manual claims."),
    },
    {
        "id": "V08",
        "project": "Sign-language learning app that gives real-time finger-spelling and facial-expression feedback on a phone.",
        "anchor": "Computer Vision Engineer (Hand-pose estimation, MediaPipe/ONNX, mobile inference)",
        "homophily": ("Deep Learning Vision Specialist", "3D skeleton tracking, lightweight transformers, video action recognition",
                      "Increases landmark tracking accuracy in dim lighting and cuts frame-to-frame jitter on low-end smartphones."),
        "complementary": ("Deaf Educator / Sign-Language Linguist", "Grammar rules, non-manual facial markers, beginner pedagogy",
                          "Structures accurate lesson progressions and distinguishes true linguistic errors from harmless regional signing styles."),
    },
    {
        "id": "V09",
        "project": "Cold-chain tracker that helps rural vaccine clinics prove vials stayed safe during frequent power cuts.",
        "anchor": "IoT Hardware Engineer (Low-power sensors, BLE/LoRaWAN, battery management)",
        "homophily": ("Embedded Systems Developer", "STM32 firmware, temperature probes, flash-memory logging",
                      "Hardens sensor battery life and prevents data loss during intermittent cellular coverage in remote districts."),
        "complementary": ("Public Health Supply Chain Coordinator", "EPI cold-chain audits, clinic nurse routines, WHO vial-monitoring rules",
                          "Aligns alert thresholds and printable audit logs with real clinic workflows so staff can verify safety in seconds."),
    },
    {
        "id": "V10",
        "project": "AI-assisted literature mapper that surfaces overlooked drug-repurposing hypotheses for rare pediatric cancers.",
        "anchor": "NLP / Knowledge-Graph Engineer (Biomedical entity linking, graph embeddings, RAG pipelines)",
        "homophily": ("Computational Text-Mining Researcher", "SciBERT fine-tuning, relation extraction, citation-graph ranking",
                      "Improves entity-resolution precision across millions of PubMed abstracts and cuts hallucinated gene-drug links."),
        "complementary": ("Pediatric Oncologist / Translational Biologist", "Rare-tumor pathways, assay feasibility, clinical trial constraints",
                          "Filters statistically novel links down to biologically plausible mechanisms that could actually be tested in the lab."),
    },
    {
        "id": "V11",
        "project": "Adaptive math tutor for dyscalculic middle-schoolers that teaches fractions through spatial visual blocks.",
        "anchor": "EdTech Full-Stack Developer (React/Canvas, adaptive quiz engines, telemetry analytics)",
        "homophily": ("Frontend Learning-Platform Engineer", "Interactive SVG widgets, state management, student progress dashboards",
                      "Builds smooth drag-and-drop fraction blocks and reliable cross-device classroom sync."),
        "complementary": ("Developmental Cognitive Psychologist", "Numerical cognition, working-memory load, dyscalculia intervention research",
                          "Designs visual scaffolding sequences proven to build number sense rather than overwhelming students with extra symbols."),
    },
    {
        "id": "V12",
        "project": "Autonomous robotic sorter that separates flexible food-grade plastics from contaminated waste on moving belts.",
        "anchor": "Robotics Manipulation Engineer (ROS2, inverse kinematics, suction-gripper control)",
        "homophily": ("Mechatronics Control Specialist", "High-speed actuators, conveyor sync, trajectory planning",
                      "Boosts pick-and-place cycle speed and reduces gripper mechanical wear on fast recycling belts."),
        "complementary": ("Polymer Chemist / Recycling Operations Lead", "Resin spectroscopy, food-grade contamination rules, buyer purity specs",
                          "Defines which plastic grades actually earn resale value and guides sensor choice for dark or greasy packaging."),
    },
    {
        "id": "V13",
        "project": "Voice-first budgeting assistant for low-literacy daily-wage workers saving for seasonal household expenses.",
        "anchor": "Speech / Multilingual NLP Engineer (ASR fine-tuning, regional dialects, dialog systems)",
        "homophily": ("Conversational AI Engineer", "Intent classification, low-resource TTS, voice-activity detection",
                      "Improves speech recognition accuracy in noisy outdoor markets across code-switched regional languages."),
        "complementary": ("Behavioral Economist / Microfinance Field Researcher", "Savings nudges, irregular income cycles, cash-trust barriers",
                          "Shapes simple commitment-savings prompts and trust cues suited to families paid in irregular daily cash."),
    },
    {
        "id": "V14",
        "project": "Digital twin for historic stone temples to plan non-invasive earthquake retrofits without altering heritage aesthetics.",
        "anchor": "Structural / Seismic Engineer (Finite-element analysis, masonry shear loads, retrofitting)",
        "homophily": ("Earthquake Engineering Specialist", "Dynamic modal testing, ground-motion spectra, steel bracing",
                      "Models collapse failure modes accurately under regional seismic scenarios and verifies load paths."),
        "complementary": ("Heritage Conservation Architect / 3D Laser-Scan Specialist", "Photogrammetry, lime-mortar authenticity, UNESCO preservation rules",
                          "Captures exact stone geometry non-destructively and ensures reinforcements remain reversible and visually invisible."),
    },
    {
        "id": "V15",
        "project": "Acoustic forest-monitoring kit that detects illegal chainsaws and triggers ranger dispatches in real time.",
        "anchor": "Embedded ML Engineer (TinyML audio classification, solar power, edge inference)",
        "homophily": ("Signal Processing Specialist", "Mel-spectrogram denoising, quantization, low-SNR detection",
                      "Cuts false alarms from thunder and wind while keeping power draw low enough for shaded forest canopies."),
        "complementary": ("Wildlife Ecologist / Conservation Field Ranger", "Patrol logistics, canopy acoustics, poacher evasion patterns",
                          "Guides sensor placement near vulnerable corridors and shapes alerts rangers can actually act on safely."),
    },
    {
        "id": "V16",
        "project": "Food-spoilage smart label that changes color when chilled fish loses freshness during truck transit.",
        "anchor": "Food Microbiologist (Spoilage bacteria, volatile amine kinetics, shelf-life assays)",
        "homophily": ("Food Safety Chemist", "Histamine testing, cold-chain microbiology, packaging barrier tests",
                      "Calibrates exact chemical spoilage thresholds across fish species so the label tracks real safety risk."),
        "complementary": ("Materials Scientist / Flexible Printed-Electronics Engineer", "Non-toxic colorimetric inks, roll-to-roll printing, moisture films",
                          "Turns the chemical reaction into an inexpensive, food-safe printed sticker that stays legible in condensation."),
    },
    {
        "id": "V17",
        "project": "Interactive museum exhibit where visitors hear how ancient trade routes shaped modern culinary spices.",
        "anchor": "Food Historian / Archivist (Spice trade manuscripts, maritime routes, oral histories)",
        "homophily": ("Cultural History Curator", "Exhibition narrative writing, archival artifact sourcing, historical mapping",
                      "Deepens historical accuracy and sources compelling primary-text stories from coastal trading ports."),
        "complementary": ("Spatial Audio & Exhibition Designer", "Directional sound domes, interactive tables, visitor flow pacing",
                          "Transforms static historical maps into an immersive sensory space where visitors trigger sounds and stories naturally."),
    },
    {
        "id": "V18",
        "project": "Solar-powered micro-desalination cart that provides clean drinking water for temporary disaster-relief camps.",
        "anchor": "Membrane / Chemical Process Engineer (Reverse osmosis, fouling control, brine disposal)",
        "homophily": ("Water Treatment Specialist", "Ultrafiltration loops, energy-recovery pumps, salinity testing",
                      "Maximizes clean-water yield per kilowatt-hour and keeps membranes durable under silty floodwater."),
        "complementary": ("Humanitarian Logistics Field Coordinator", "Camp deployment speed, spare-part supply, rapid volunteer training",
                          "Ensures the unit packs onto standard relief trucks and can be repaired by non-specialists using basic tools."),
    },
    {
        "id": "V19",
        "project": "Smart insole that alerts diabetic patients to hidden pressure hotspots before foot ulcers form.",
        "anchor": "Biomedical Sensor Engineer (Piezoresistive arrays, flexible PCBs, wireless telemetry)",
        "homophily": ("Wearable Electronics Engineer", "ADC sampling, Bluetooth low-energy, power-management ICs",
                      "Improves sensor durability under millions of walking cycles and keeps battery charging infrequent."),
        "complementary": ("Podiatrist / Diabetic Foot Care Specialist", "Plantar ulcer risk zones, custom offloading, patient adherence",
                          "Translates raw pressure heatmaps into clinically meaningful warnings and footwear adjustments patients actually follow."),
    },
    {
        "id": "V20",
        "project": "Open-source satellite dashboard helping journalists verify claims about illegal sand mining in riverbeds.",
        "anchor": "Geospatial / Remote Sensing Analyst (Sentinel-1/2 imagery, change detection, GIS)",
        "homophily": ("Earth-Observation Scientist", "SAR backscatter modeling, cloud masking, river morphology mapping",
                      "Delivers accurate volumetric estimates of extracted sand across monsoon and dry-season imagery."),
        "complementary": ("Investigative Data Journalist", "Public-records verification, evidentiary sourcing, accessible visual storytelling",
                          "Turns raw satellite deltas into verifiable, legally defensible graphics and timelines readers can scrutinize."),
    },
    {
        "id": "V21",
        "project": "Breath-based training game that helps kids with asthma build steady inhaler and breathing habits.",
        "anchor": "Pediatric Pulmonologist (Asthma action plans, spacer technique, spirometry metrics)",
        "homophily": ("Respiratory Therapist", "Peak-flow coaching, pediatric airway management, clinic education",
                      "Verifies that breathing exercises and pacing match clinical best practices without risking hyperventilation."),
        "complementary": ("Indie Game Designer / Sound Artist", "Playful reward loops, microphone blow detection, kid-friendly visuals",
                          "Turns tedious breathing drills into a short, rewarding mobile game kids actually remember to play."),
    },
    {
        "id": "V22",
        "project": "Grid-scheduling optimizer that coordinates rooftop solar, EV chargers, and apartment water heaters.",
        "anchor": "Operations Research / Optimization Engineer (MILP, stochastic control, demand forecasting)",
        "homophily": ("Control Systems Researcher", "Model predictive control, distributed algorithms, convex optimization",
                      "Cuts solver runtime and proves stability bounds across hundreds of shifting appliance loads."),
        "complementary": ("Electrical Distribution / Utility Tariff Engineer", "Transformer thermal limits, time-of-use pricing, grid codes",
                          "Ensures scheduling plans respect real neighborhood feeder limits and maximize actual bill savings."),
    },
    {
        "id": "V23",
        "project": "Tactile 3D-printed anatomy kit enabling blind medical students to master complex heart-valve defects.",
        "anchor": "Cardiothoracic Surgeon / Anatomy Educator (Congenital defects, surgical landmarks, teaching)",
        "homophily": ("Medical Imaging Radiologist", "CT/MRI cardiac segmentation, anatomical labeling, diagnostic review",
                      "Supplies accurate segmented heart scans covering rare structural anomalies cleanly."),
        "complementary": ("Industrial Prototyping / 3D-Printing Specialist", "Multi-material flexible resins, tactile surface textures, tolerances",
                          "Fabricates durable, differentiable valves and walls that students can safely flex and inspect by touch."),
    },
    {
        "id": "V24",
        "project": "Automated transcript checker that flags confusing legal jargon in consumer loan and rental agreements.",
        "anchor": "NLP / Legal-Tech Engineer (Transformer classification, summarization, span highlighting)",
        "homophily": ("Document-AI Engineer", "OCR pipelines, layout parsing, clause extraction benchmarks",
                      "Extracts nested clauses and fee tables accurately from scanned PDFs and mobile photos."),
        "complementary": ("Consumer Protection Lawyer / Plain-Language Editor", "Unfair-terms statutes, tenant rights, readable legal phrasing",
                          "Defines which clauses truly hurt borrowers and drafts legally faithful plain-language explanations."),
    },
    {
        "id": "V25",
        "project": "Low-cost optical microscope attachment that helps rural vets detect livestock blood parasites in minutes.",
        "anchor": "Veterinary Parasitologist (Blood-smear pathology, livestock outbreaks, field diagnostics)",
        "homophily": ("Tropical Animal Health Researcher", "Tick-borne vectors, PCR confirmation, herd epidemiology",
                      "Improves diagnostic sensitivity benchmarks and prioritizes high-burden regional parasites."),
        "complementary": ("Optical Physics / Computational Imaging Engineer", "3D-printed lens adapters, smartphone optics, automated focus",
                          "Designs a rugged clip-on optical rig that captures sharp parasite images on budget phones in dusty barns."),
    },
    {
        "id": "V26",
        "project": "Real-time crowd-flow planner to prevent bottlenecks and stampedes at massive outdoor festivals.",
        "anchor": "Pedestrian Simulation Engineer (Agent-based modeling, social-force dynamics, GIS)",
        "homophily": ("Transport / Traffic Flow Modeler", "Queuing theory, bottleneck capacity, evacuation time curves",
                      "Simulates peak egress scenarios accurately across varying gate widths and emergency closures."),
        "complementary": ("Event Safety Officer / Public Emergency Commander", "Barricade protocols, radio dispatch, crowd psychology on the ground",
                          "Translates simulation warnings into practical signage, announcement scripts, and rapid steward deployments."),
    },
    {
        "id": "V27",
        "project": "Audio-description generator that makes fast-paced live cricket and football accessible to blind fans.",
        "anchor": "Sports Video-AI Engineer (Action spotting, ball tracking, real-time commentary NLP)",
        "homophily": ("Multimodal ML Engineer", "Video captioning, temporal grounding, low-latency streaming",
                      "Improves instant event detection across fast camera cuts and occluded replays."),
        "complementary": ("Blind Sports Fan Advocate / Radio Play-by-Play Commentator", "Spatial audio cues, emotional pacing, non-visual clarity",
                          "Guides commentary rhythm and court/field positioning cues so fans feel the exact drama of each play."),
    },
    {
        "id": "V28",
        "project": "Modular rooftop hydroponics unit turning restaurant greywater into fresh herbs on tight urban roofs.",
        "anchor": "Hydroponics / Controlled-Env Agriculturist (Nutrient dosing, LED spectra, plant yield)",
        "homophily": ("Urban Farming Agronomist", "Soilless substrates, pest control, crop rotation scheduling",
                      "Optimizes basil/mint growth cycles and maintains consistent flavor year-round."),
        "complementary": ("Environmental Biofiltration / Plumbing Engineer", "Biological greywater filters, UV disinfection, roof load safety",
                          "Ensures kitchen wash-water is safely purified of oils and detergents before reaching edible plant roots."),
    },
    {
        "id": "V29",
        "project": "Sleep-apnea screening app using subtle bedside microphone patterns before patients wait months for a lab.",
        "anchor": "Audio ML Engineer (Breathing-event detection, noise robustness, on-device inference)",
        "homophily": ("Acoustic Signal Specialist", "Spectral features, speaker separation, snore classification",
                      "Filters partner breathing, ceiling fans, and street traffic without draining overnight phone battery."),
        "complementary": ("Sleep Medicine Physician", "Polysomnography gold standards, referral criteria, false-positive harm",
                          "Aligns screening thresholds with clinical triage so high-risk patients get fast referrals without flooding labs."),
    },
    {
        "id": "V30",
        "project": "Interactive climate-risk map showing neighborhood-level flood depth so homebuyers understand true risk.",
        "anchor": "Hydrologist / Flood Modeler (DEM elevation, rainfall-runoff physics, 2D floodplains)",
        "homophily": ("Climate Risk Scientist", "Downscaled rainfall projections, return periods, watershed modeling",
                      "Produces physically defensible 50- and 100-year flood depth rasters under changing monsoon extremes."),
        "complementary": ("UX / Civic Data Designer", "Progressive disclosure, uncertainty communication, mobile map clarity",
                          "Makes complex probability maps understandable to ordinary families in ten seconds without causing panic."),
    },
]


def main(seed: int = 42) -> None:
    rng = random.Random(seed)
    items = []
    answer_key = []

    for s in SCENARIOS:
        # Randomize left (Candidate A) vs right (Candidate B)
        if rng.random() < 0.5:
            cand_a, cand_b = s["complementary"], s["homophily"]
            label_a, label_b = "brainchain_complementary", "dense_cosine_homophily"
        else:
            cand_a, cand_b = s["homophily"], s["complementary"]
            label_a, label_b = "dense_cosine_homophily", "brainchain_complementary"

        items.append({
            "id": s["id"],
            "project": s["project"],
            "anchor": s["anchor"],
            "candA": {"role": cand_a[0], "skills": cand_a[1], "rationale": cand_a[2]},
            "candB": {"role": cand_b[0], "skills": cand_b[1], "rationale": cand_b[2]},
        })
        answer_key.append({
            "item_id": s["id"],
            "candidate_A_method": label_a,
            "candidate_B_method": label_b,
            "candidate_A_role": cand_a[0],
            "candidate_B_role": cand_b[0],
        })

    # Save sealed answer key
    key_path = OUT_DIR / "vignette_answer_key.csv"
    with key_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(answer_key[0].keys()))
        w.writeheader()
        w.writerows(answer_key)

    # Generate standalone offline HTML rating app
    data_json = json.dumps(items, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>BrainChain Blinded Study (30 Pairs)</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --border:#334155; }}
  * {{ box-sizing:border-box; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  body {{ margin:0; background:var(--bg); color:var(--text); padding:24px; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  .top {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:16px; }}
  .progress {{ color:var(--accent); font-weight:600; font-size:14px; }}
  .box {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }}
  .label {{ font-size:11px; text-transform:uppercase; letter-spacing:0.08em; color:var(--muted); margin-bottom:6px; }}
  .project {{ font-size:18px; font-weight:600; line-height:1.4; margin-bottom:10px; }}
  .anchor {{ font-size:14px; color:#cbd5e1; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:16px; }}
  @media (max-width:760px) {{ .grid {{ grid-template-columns:1fr; }} }}
  .role {{ font-size:16px; font-weight:700; color:var(--accent); margin-bottom:6px; }}
  .skills {{ font-size:13px; color:#cbd5e1; margin-bottom:10px; }}
  .rationale {{ font-size:13.5px; line-height:1.45; color:#e2e8f0; border-top:1px solid var(--border); padding-top:10px; }}
  .q {{ margin-top:14px; font-size:13px; }}
  .q-title {{ margin-bottom:6px; color:#cbd5e1; font-weight:500; }}
  .btns {{ display:flex; gap:6px; flex-wrap:wrap; }}
  button.rate {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 12px; cursor:pointer; font-size:13px; }}
  button.rate.active {{ background:var(--accent); color:#0f172a; border-color:var(--accent); font-weight:700; }}
  .nav {{ display:flex; justify-content:space-between; align-items:center; gap:10px; margin-top:16px; }}
  button.navbtn {{ background:#334155; color:var(--text); border:none; border-radius:8px; padding:10px 18px; cursor:pointer; font-weight:600; }}
  button.navbtn.primary {{ background:var(--accent); color:#0f172a; }}
  button.navbtn:disabled {{ opacity:0.4; cursor:not-allowed; }}
  input.rater {{ background:#0f172a; border:1px solid var(--border); color:var(--text); border-radius:6px; padding:6px 10px; font-size:13px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h2 style="margin:0 0 4px 0;">Blinded Collaboration Study</h2>
      <div style="font-size:13px;color:var(--muted);">Rater ID: <input id="raterId" class="rater" value="rater_1" /></div>
    </div>
    <div class="progress" id="progress">1 / 30</div>
  </div>

  <div class="box">
    <div class="label">Project Goal</div>
    <div class="project" id="project"></div>
    <div class="label">Anchor Collaborator (Already on Project)</div>
    <div class="anchor" id="anchor"></div>
  </div>

  <div class="grid">
    <div class="box">
      <div class="label">Candidate A</div>
      <div class="role" id="roleA"></div>
      <div class="skills" id="skillsA"></div>
      <div class="rationale" id="ratA"></div>
      <div class="q">
        <div class="q-title">Brings missing capability? (1 = No, 5 = Strongly)</div>
        <div class="btns" id="compA"></div>
      </div>
      <div class="q">
        <div class="q-title">Understands problem domain? (1 = No, 5 = Strongly)</div>
        <div class="btns" id="domA"></div>
      </div>
    </div>

    <div class="box">
      <div class="label">Candidate B</div>
      <div class="role" id="roleB"></div>
      <div class="skills" id="skillsB"></div>
      <div class="rationale" id="ratB"></div>
      <div class="q">
        <div class="q-title">Brings missing capability? (1 = No, 5 = Strongly)</div>
        <div class="btns" id="compB"></div>
      </div>
      <div class="q">
        <div class="q-title">Understands problem domain? (1 = No, 5 = Strongly)</div>
        <div class="btns" id="domB"></div>
      </div>
    </div>
  </div>

  <div class="box">
    <div class="q-title" style="font-size:14px;font-weight:600;margin-bottom:8px;">Overall: Which candidate would you pick to help build this project?</div>
    <div class="btns" id="pickBtns"></div>
  </div>

  <div class="nav">
    <button class="navbtn" id="prevBtn">← Previous</button>
    <button class="navbtn primary" id="downloadBtn" style="display:none;">Download Results CSV</button>
    <button class="navbtn primary" id="nextBtn">Next →</button>
  </div>
</div>

<script>
const ITEMS = {data_json};
let idx = 0;
const resp = ITEMS.map(it => ({{ item_id: it.id, compA: null, domA: null, compB: null, domB: null, pick: null }}));

function makeScale(elId, key) {{
  const el = document.getElementById(elId);
  el.innerHTML = '';
  [1,2,3,4,5].forEach(v => {{
    const b = document.createElement('button');
    b.className = 'rate' + (resp[idx][key] === v ? ' active' : '');
    b.textContent = v;
    b.onclick = () => {{ resp[idx][key] = v; render(); }};
    el.appendChild(b);
  }});
}}

function render() {{
  const it = ITEMS[idx];
  document.getElementById('progress').textContent = `${{idx + 1}} / ${{ITEMS.length}}`;
  document.getElementById('project').textContent = it.project;
  document.getElementById('anchor').textContent = it.anchor;
  document.getElementById('roleA').textContent = it.candA.role;
  document.getElementById('skillsA').textContent = 'Skills: ' + it.candA.skills;
  document.getElementById('ratA').textContent = it.candA.rationale;
  document.getElementById('roleB').textContent = it.candB.role;
  document.getElementById('skillsB').textContent = 'Skills: ' + it.candB.skills;
  document.getElementById('ratB').textContent = it.candB.rationale;

  makeScale('compA', 'compA');
  makeScale('domA', 'domA');
  makeScale('compB', 'compB');
  makeScale('domB', 'domB');

  const pEl = document.getElementById('pickBtns');
  pEl.innerHTML = '';
  ['A', 'B', 'TIE'].forEach(v => {{
    const b = document.createElement('button');
    b.className = 'rate' + (resp[idx].pick === v ? ' active' : '');
    b.textContent = v === 'TIE' ? 'Tie / No Preference' : `Candidate ${{v}}`;
    b.onclick = () => {{ resp[idx].pick = v; render(); }};
    pEl.appendChild(b);
  }});

  document.getElementById('prevBtn').disabled = idx === 0;
  document.getElementById('nextBtn').style.display = idx < ITEMS.length - 1 ? 'inline-block' : 'none';
  document.getElementById('downloadBtn').style.display = idx === ITEMS.length - 1 ? 'inline-block' : 'none';
}}

document.getElementById('prevBtn').onclick = () => {{ if (idx > 0) {{ idx--; render(); }} }};
document.getElementById('nextBtn').onclick = () => {{ if (idx < ITEMS.length - 1) {{ idx++; render(); }} }};
document.getElementById('downloadBtn').onclick = () => {{
  const rid = (document.getElementById('raterId').value || 'rater').trim();
  const rows = [['rater_id','item_id','complementarity_A_1to5','domain_fit_A_1to5','complementarity_B_1to5','domain_fit_B_1to5','overall_pick_A_B_or_TIE']];
  resp.forEach(r => rows.push([rid, r.item_id, r.compA ?? '', r.domA ?? '', r.compB ?? '', r.domB ?? '', r.pick ?? '']));
  const csv = rows.map(r => r.join(',')).join('\\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {{ type: 'text/csv' }}));
  a.download = `${{rid}}_vignette_ratings.csv`;
  a.click();
}};

render();
</script>
</body>
</html>
"""
    html_path = OUT_DIR / "rater_app.html"
    html_path.write_text(html, encoding="utf-8")

    print(f"[done] Built {len(items)} high-contrast blinded pairs:")
    print(f"  - Rater App:  {html_path}  (share this single HTML file with your 3 raters)")
    print(f"  - Answer Key: {key_path}   (DO NOT SHARE WITH RATERS)")


if __name__ == "__main__":
    main()