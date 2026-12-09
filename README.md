# Trial Match Agent

**An Agentic, Cost-Aware Hybrid System for Clinical Trial Matching: Combining Rule-Based Filtering, Hybrid Retrieval, and Large Language Models**

CS 687 Capstone · City University of Seattle · Akzhol Suborov · Advisor: Prof. Sivakumar Visweswaran

A full-stack web app that matches a patient summary to clinical trials. An agent filters trials, ranks them with hybrid retrieval, checks each eligibility criterion with free rules first and a low-cost model next, escalates only unsure criteria to a stronger model within a budget, stops early when a trial is ruled out, and asks the clinician when facts are missing. The clinician makes the final decision.

## Stack

| Layer | Technology | Folder |
|---|---|---|
| Frontend | React 19 + Vite | `frontend/` |
| Backend | Python 3.10+, Flask REST API | `backend/` |
| Database | SQLite (trials, saved runs, clinician decisions) | `backend/db.py` |
| Agent | Python package (filter, retrieval, checker, orchestrator) | `backend/agent/` |
| Evaluation | Benchmark script on public data | `evaluation/` |

## Architecture

```
React UI (Match · History · Trials · Benchmark)
        │  JSON over HTTP (/api/...)
Flask REST API (app.py) ── SQLite (trials, runs, decisions)
        │
Orchestrator agent (agent/orchestrator.py)
  1. extract_facts     agent/facts.py      age, sex, location, conditions, labs, negation
  2. trial_filter      orchestrator.py     status, age, sex, location (no model cost)
  3. hybrid_retrieve   agent/retrieval.py  BM25 + TF-IDF, convex fusion with weight α
  4. check_criteria    agent/checker.py    rule check → low-cost check → escalation (budget), early stopping
  5. ask_clinician     agent/checker.py    questions for missing facts
  6. finish            trace + cost estimate
```

## Run it in GitHub Codespaces

The repo includes `.devcontainer/`, so a new Codespace installs everything. Otherwise run the install lines below.

**Terminal 1: backend**
```bash
cd backend
pip install -r requirements.txt
python app.py                  # API on http://localhost:5000
```

**Terminal 2: frontend**
```bash
cd frontend
npm install
npm run dev                    # app on http://localhost:5173 (calls /api on port 5000)
```
Open the forwarded port **5173**.

**One server instead of two:** run `npm run build` in `frontend/`, then `python app.py` serves the built app and the API on port 5000.

### Load real benchmark trials (optional)
```bash
cd backend
git clone https://github.com/ncbi-nlp/TrialGPT
python load_benchmark.py TrialGPT/dataset     # adds the SIGIR collection: 3,621 trials + example patients
```
Restart `python app.py`, then choose "Benchmark: SIGIR" on the Match page.

### Use real language models (LLM mode)
The agent calls real models for its two tiers and sends **one batched call per trial per tier**, which keeps calls and cost low.

| Provider | Tier 1 (low-cost) | Tier 2 (strong) | Key |
|---|---|---|---|
| Claude (Anthropic API, used for all results) | `claude-haiku-5-5` | `claude-sonnet-5-5` | Codespaces secret `ANTHROPIC_API_KEY` |
| OpenAI-style endpoint (optional) | `openai/gpt-4o-mini` | `openai/gpt-4o` | `MODELS_TOKEN` |

Save the key as a Codespaces secret (github.com/settings/codespaces) and restart the Codespace. Never commit keys. In the app, choose **Checker → LLM** on the Match page. If no key is found, or a call fails, the agent falls back to the rule-based checker and says so in the trace.

The web app runs the **final agent (v4)** by default: keyword weight α = 0.4, alternative criteria ("… OR", "Group 1: …") merged into one, and a trial is ruled out only when the strong model quotes the patient note to show the failure (`backend/agent/criteria.py`, `llm.grounded`). A rejection without a quote found in the note is kept for clinician review.

### Evaluate with real LLMs
```bash
cd backend && git clone https://github.com/ncbi-nlp/TrialGPT && cd ..
python evaluation/run_llm_eval.py backend/TrialGPT/dataset --check        # test both model tiers with one tiny call
python evaluation/run_llm_eval.py backend/TrialGPT/dataset --ablation     # development pairs: switch off one tool at a time
python evaluation/run_llm_eval.py backend/TrialGPT/dataset --holdout --seed 2026 --per-label 50 \
       --configs rules,agent,agent_v3,b5,b4 --workers 4                    # held-out test, TREC 2021 (150 pairs)
python evaluation/run_llm_eval.py backend/TrialGPT/dataset --benchmark trec_2022 --seed 2026 --per-label 100 \
       --configs rules,agent_v3,agent_v4,b5,b4 --workers 4                 # unseen benchmark, TREC 2022 (300 pairs)
```
Setups: **rules only**; **agent** (filter → rules → low-cost model → escalation, early stopping); **agent v3** (strong model re-checks failing criteria); **agent v4** (v3 + merged alternatives + quote-checked rejections); **B5** (low-cost model on every criterion); **B4** (strong model on every criterion). The script reports eligible pairs kept, ineligible pairs ruled out, balanced accuracy with a 95% bootstrap CI, an exact McNemar test against B4, model calls, tokens, and real cost. Progress and model answers are saved, so a stopped run continues where it left off.

### Results (real models, expert labels)

| Setup | TREC 2021 held-out (150) | Cost | TREC 2022 unseen (300) | Cost |
|---|---|---|---|---|
| Rules only | 0.535 | $0 | 0.573 | $0 |
| Agent (first version) | 0.590 (worse than B4, p = 0.03) | $0.30 | — | — |
| Agent v3 | 0.640 | $0.62 | 0.740 | $1.22 |
| **Agent v4 (app default)** | — | — | **0.755** (= B4, p = 1.0) | **$1.65** |
| B5: low-cost model on all | 0.655 | $0.13 | 0.742 | $0.24 |
| B4: strong model on all | 0.685 | $1.10 | 0.758 | $2.10 |

Balanced accuracy = mean of eligible pairs kept and ineligible pairs ruled out. On the unseen TREC 2022 benchmark the final agent matched the strong model at 21% lower cost, and the low-cost model alone came within 0.02 at 12% of the cost. TREC 2022 used a revised prompt for all setups, so the two columns are not directly comparable.

## Tests
```bash
cd backend
python -m pytest               # 57 tests: agent tools, orchestrator, LLM path (fake model), agent v4, API, database
```

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status and trial collections |
| GET | `/api/examples` | Example patients |
| GET | `/api/trials?collection=&q=&offset=&limit=` | Search trials |
| GET | `/api/trials/<collection>/<id>` | One trial |
| POST | `/api/match` | Run the agent `{summary, collection, settings, answers, save}` |
| GET | `/api/runs` · `/api/runs/<id>` | Saved runs |
| DELETE | `/api/runs/<id>` | Delete a run (and its decisions) |
| PUT / DELETE | `/api/runs/<id>/decisions/<trial_id>` | Save or clear an accept/reject decision |
| GET | `/api/stats` | Totals across runs |
| GET | `/api/benchmark` | Benchmark results for the charts |

## Benchmark results (retrieval stage)

`evaluation/run_baselines.py` uses the public TrialGPT dataset (Jin et al., 2024). On SIGIR full retrieval, the hybrid score reaches NDCG@10 0.149 at α = 0.4, compared with 0.130 for BM25 alone and 0.129 for TF-IDF alone. When re-ranking candidate trials that are already similar to the patient, similarity alone does worse than random order. In other words, similarity is not eligibility, which is why the agent checks each criterion.

## Data and safety

- `DEMO-xxx` trials and example patients are synthetic. Benchmark data is public and de-identified.
- Do not enter real patient data. The app is a research prototype, not a medical device.
- The agent only suggests matches. The clinician decides.

## Acknowledgment

This project, its research questions, design decisions, and all experiments are my own work. I used an AI assistant (Claude, Anthropic) to help write and review code, evaluation scripts, and report drafts. I reviewed, modified, ran, and tested all code, made the design changes based on the results, verified every reported number, and can explain every part of the system.

## References

- Jin, Q., Wang, Z., Floudas, C. S., et al. (2024). Matching patients to clinical trials with large language models. *Nature Communications, 15*, 9074. https://doi.org/10.1038/s41467-024-53081-z
- Yao, S., Zhao, J., Yu, D., et al. (2023). ReAct: Synergizing reasoning and acting in language models. *ICLR 2023*. https://arxiv.org/abs/2210.03629
