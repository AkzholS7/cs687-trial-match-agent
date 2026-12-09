"""Evaluate the agent with real LLMs on expert-labeled patient-trial pairs (TREC 2021 Clinical Trials, TrialGPT release).

It compares four setups on the same balanced sample of pairs:
  rules  rule-based checker only (no model)                     - the offline stand-in used so far
  agent  the full agent: filter, free rules, low-cost model, escalation of unsure criteria, early stopping
  b5     baseline B5: the low-cost model checks every criterion
  b4     baseline B4: the strong model checks every criterion (LLM-only, TrialGPT-style)

Labels: 2 = eligible, 1 = excluded, 0 = not relevant. The agent "keeps" a trial when it does not rule it out
(likely eligible or needs review) and "rules it out" when it is not eligible. Main metrics:
  eligible kept          share of eligible pairs that were not ruled out (screening should not lose patients)
  ineligible ruled out   share of excluded or not relevant pairs that were ruled out
  balanced accuracy      mean of the two
plus model calls, tokens, and estimated cost.

Usage (in the backend's Python environment, from the repository root):
  python evaluation/run_llm_eval.py TrialGPT/dataset --check            # 1 tiny call to test the token
  python evaluation/run_llm_eval.py TrialGPT/dataset                    # 10 pairs per label, all setups
  python evaluation/run_llm_eval.py TrialGPT/dataset --per-label 5      # smaller run
  python evaluation/run_llm_eval.py TrialGPT/dataset --ablation         # RQ3: switch off one tool at a time
Progress and model answers are saved, so if a daily rate limit is reached, run the same command later to continue.
"""
import argparse
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'backend'))

from agent import llm, run_agent                    # noqa: E402
from load_benchmark import split_criteria, age_limits  # noqa: E402

CONFIGS = {
    'rules': {'use_llm': False, 'use_filter': True, 'strategy': 'cascade'},
    'agent': {'use_llm': True, 'use_filter': True, 'strategy': 'cascade'},
    'agent_v2': {'use_llm': True, 'use_filter': True, 'strategy': 'cascade', 'verify_rejections': True},
    'agent_v3': {'use_llm': True, 'use_filter': True, 'strategy': 'cascade', 'verify_rejections': 'fails'},
    'agent_v4': {'use_llm': True, 'use_filter': True, 'strategy': 'cascade', 'verify_rejections': 'grounded', 'clean_criteria': True},
    'b5': {'use_llm': True, 'use_filter': False, 'strategy': 'low_only'},
    'b4': {'use_llm': True, 'use_filter': False, 'strategy': 'strong_only'},
    # ablation study (RQ3): the full agent with one tool switched off
    'no_filter': {'use_llm': True, 'use_filter': False, 'strategy': 'cascade'},
    'no_rules': {'use_llm': True, 'use_filter': True, 'strategy': 'cascade', 'use_rules': False},
    'no_early_stop': {'use_llm': True, 'use_filter': True, 'strategy': 'cascade', 'early_stop': False},
    'no_escalation': {'use_llm': True, 'use_filter': True, 'strategy': 'cascade', 'budget': 0.0},
}
NAMES = {'rules': 'Rules only (no LLM)', 'agent': 'Agent (cascade)', 'agent_v2': 'Agent v2 (verify rejections)', 'agent_v3': 'Agent v3 (verify only the failing criteria)', 'agent_v4': 'Agent v4 (clean criteria + grounded rejections)', 'b5': 'B5: low-cost model on all', 'b4': 'B4: strong model on all',
         'no_filter': 'Agent without filter', 'no_rules': 'Agent without free rules',
         'no_early_stop': 'Agent without early stopping', 'no_escalation': 'Agent without escalation'}
ABLATION = 'agent,no_filter,no_rules,no_early_stop,no_escalation'


def to_trial(t):
    inc = split_criteria(t.get('inclusion_criteria', ''), 'inclusion criteria')
    exc = split_criteria(t.get('exclusion_criteria', ''), 'exclusion criteria')
    lo, hi = age_limits(inc)
    return {'id': t['NCTID'], 'title': t.get('brief_title', ''), 'status': None, 'sex': 'All', 'min_age': lo, 'max_age': hi,
            'conditions': t.get('diseases_list') or [], 'locations': [], 'summary': t.get('brief_summary', ''),
            'inclusion': inc, 'exclusion': exc}


def sample_pairs(dataset, benchmark, per_label, seed, exclude=()):
    with open(os.path.join(dataset, benchmark, 'retrieved_trials.json'), encoding='utf-8') as f:
        data = json.load(f)
    rng = random.Random(seed)
    pairs = []
    for label in ('2', '1', '0'):
        cands = [(p, t) for p in data for t in p[label] if (t.get('inclusion_criteria') or '').strip()
                 and f"{p['patient_id']}|{t['NCTID']}" not in exclude]
        rng.shuffle(cands)
        chosen, seen = [], set()
        for p, t in cands:                       # prefer different patients
            if p['patient_id'] not in seen:
                chosen.append((p, t)); seen.add(p['patient_id'])
            if len(chosen) == per_label:
                break
        for p, t in cands:
            if len(chosen) == per_label:
                break
            if (p, t) not in chosen:
                chosen.append((p, t))
        pairs += [{'pair_id': f"{p['patient_id']}|{t['NCTID']}", 'patient_id': p['patient_id'], 'patient': p['patient'],
                   'trial': to_trial(t), 'label': int(label)} for p, t in chosen]
    return pairs


def metrics(rows):
    def share(sel, cond):
        sel = [r for r in rows if sel(r)]
        return round(sum(1 for r in sel if cond(r)) / len(sel), 3) if sel else None
    kept = share(lambda r: r['label'] == 2, lambda r: r['status'] != 'not_eligible')
    out = share(lambda r: r['label'] in (0, 1), lambda r: r['status'] == 'not_eligible')
    return {
        'pairs': len(rows),
        'eligible_kept': kept,
        'ineligible_ruled_out': out,
        'excluded_ruled_out': share(lambda r: r['label'] == 1, lambda r: r['status'] == 'not_eligible'),
        'not_relevant_ruled_out': share(lambda r: r['label'] == 0, lambda r: r['status'] == 'not_eligible'),
        'balanced_accuracy': round((kept + out) / 2, 3) if kept is not None and out is not None else None,
        'eligible_confirmed': share(lambda r: r['label'] == 2, lambda r: r['status'] == 'likely_eligible'),
        'needs_review_rate': share(lambda r: True, lambda r: r['status'] == 'needs_review'),
        'calls_low': sum(r['calls_low'] for r in rows), 'calls_strong': sum(r['calls_strong'] for r in rows),
        'tokens_in': sum(r['tokens_in'] for r in rows), 'tokens_out': sum(r['tokens_out'] for r in rows),
        'cost_total': round(sum(r['cost'] for r in rows), 5),
        'cost_per_pair': round(sum(r['cost'] for r in rows) / len(rows), 6) if rows else None,
        'criteria_skipped': sum(r['skipped'] for r in rows), 'rule_checks': sum(r['rule'] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', help='path to TrialGPT/dataset')
    ap.add_argument('--benchmark', default='trec_2021', choices=['trec_2021', 'trec_2022', 'sigir'])
    ap.add_argument('--per-label', type=int, default=10, help='pairs per label (eligible, excluded, not relevant)')
    ap.add_argument('--configs', default='rules,agent,agent_v2,b5,b4', help='comma-separated from: ' + ', '.join(CONFIGS))
    ap.add_argument('--ablation', action='store_true', help='run the ablation study: ' + ABLATION)
    ap.add_argument('--provider', choices=list(llm.PROVIDERS), help='github (free) or anthropic (paid); default: auto')
    ap.add_argument('--budget', type=float, default=0.50, help='escalation budget in dollars per pair (agent only)')
    ap.add_argument('--sleep', type=float, default=5.0, help='seconds to wait after each real model call (rate limits)')
    ap.add_argument('--seed', type=int, default=687)
    ap.add_argument('--out', help='output folder (default: llm_results_run2, or llm_results_holdout with --holdout)')
    ap.add_argument('--holdout', action='store_true',
                    help='leave out the 30 development pairs of run 2 (seed 687, 10 per label), for a held-out test')
    ap.add_argument('--workers', type=int, default=1, help='pairs checked in parallel (4 is a good choice)')
    ap.add_argument('--check', action='store_true', help='make one tiny call to test the token, then stop')
    a = ap.parse_args()

    if a.provider:
        os.environ['LLM_PROVIDER'] = a.provider
    a.out = a.out or os.path.join(HERE, 'llm_results_holdout' if a.holdout else 'llm_results_run2')
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault('LLM_CACHE', os.path.join(a.out, 'llm_cache.jsonl'))
    name = llm.provider_name()
    configs = [c.strip() for c in (ABLATION if a.ablation else a.configs).split(',') if c.strip()]
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        sys.exit(f'Unknown setup(s): {unknown}. Choose from: {", ".join(CONFIGS)}')
    if any(CONFIGS[c]['use_llm'] for c in configs) and not name:
        sys.exit('No LLM token found. Add a Codespaces secret named MODELS_TOKEN '
                 '(a GitHub token with the models:read permission) or set ANTHROPIC_API_KEY.')
    if name:
        print(f"Provider: {name} · low-cost model: {llm.model_for('low')} · strong model: {llm.model_for('strong')}")

    if a.check:
        for tier in ('low', 'strong'):
            try:
                res, info = llm.batch_check(tier, 'A 50-year-old man with type 2 diabetes.', 'CHECK',
                                            [{'criterion': 'Diagnosis of type 2 diabetes', 'exclusion': False}])
            except llm.LLMError as e:
                sys.exit(f'{tier} model ({llm.model_for(tier)}) failed: {e}')
            print(f"Token works for {info['model']}. Answer: {res[0]} | tokens: {info['tokens_in']} in, {info['tokens_out']} out")
        return

    exclude = {p['pair_id'] for p in sample_pairs(a.dataset, 'trec_2021', 10, 687)} if a.holdout else set()
    pairs = sample_pairs(a.dataset, a.benchmark, a.per_label, a.seed, exclude)
    if exclude:
        print(f'Held-out test: the {len(exclude)} development pairs of run 2 are left out.')
    print(f'{len(pairs)} pairs from {a.benchmark}: {a.per_label} eligible, {a.per_label} excluded, {a.per_label} not relevant')
    progress_path = os.path.join(a.out, 'progress.jsonl')
    done = {}
    if os.path.exists(progress_path):
        with open(progress_path, encoding='utf-8') as f:
            for line in f:
                rec = json.loads(line)
                done[(rec['config'], rec['pair_id'])] = rec

    for cfg in configs:
        todo = [p for p in pairs if (cfg, p['pair_id']) not in done]
        print(f'\n{NAMES[cfg]}: {len(pairs) - len(todo)} done, {len(todo)} to run')
        def one(p):
            r = run_agent(p['patient'], [p['trial']], {'budget': a.budget, **CONFIGS[cfg], 'top_k': 1, 'strict_llm': True})
            if r['trials']:
                t = r['trials'][0]
            else:                                  # the free filter removed the trial (age, sex, status): ruled out at no cost
                t = {'status': 'not_eligible', 'stopped_by': 'filter (age, sex, or status)', 'criteria': []}
            rec = {'config': cfg, 'pair_id': p['pair_id'], 'label': p['label'], 'status': t['status'], 'stopped_by': t['stopped_by'],
                   'calls_low': r['cost']['calls_low'], 'calls_strong': r['cost']['calls_strong'], 'tokens_in': r['cost']['tokens_in'],
                   'tokens_out': r['cost']['tokens_out'], 'cost': r['cost']['spent'] if CONFIGS[cfg]['use_llm'] else 0.0,
                   'skipped': r['cost']['skipped'], 'rule': r['cost']['rule'], 'criteria': len(t['criteria'])}
            if a.workers == 1 and CONFIGS[cfg]['use_llm'] and rec['calls_low'] + rec['calls_strong'] and a.sleep:
                time.sleep(a.sleep)
            return p, rec

        pool = ThreadPoolExecutor(max_workers=max(1, a.workers))
        futures = [pool.submit(one, p) for p in todo]
        try:
            for k, fut in enumerate(as_completed(futures), 1):
                p, rec = fut.result()
                done[(cfg, p['pair_id'])] = rec
                with open(progress_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec) + '\n')
                print(f"  [{k}/{len(todo)}] label {p['label']} → {rec['status']:<15} calls {rec['calls_low']}+{rec['calls_strong']}")
        except (llm.RateLimited, llm.LLMError, KeyboardInterrupt) as e:
            for x in futures:
                x.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(e, llm.RateLimited):
                print(f'\nRate limit reached ({e}).\nProgress is saved. Run the same command again later (or with fewer --workers) to continue.')
                code = 2
            elif isinstance(e, llm.LLMError):
                print(f'\nCould not reach the model ({e}).\nCheck the internet connection, token, or credit balance. '
                      'Progress is saved; run the same command again to continue where it stopped.')
                code = 3
            else:
                print('\nStopped by you. Progress is saved; run the same command again to continue.')
                code = 130
            write_summary(a, pairs, configs, done, name)
            os._exit(code)
        pool.shutdown()
    write_summary(a, pairs, configs, done, name)


def write_summary(a, pairs, configs, done, name):
    ids = {p['pair_id'] for p in pairs}
    summary = {'benchmark': a.benchmark, 'per_label': a.per_label, 'seed': a.seed, 'provider': name,
               'models': {'low': llm.model_for('low'), 'strong': llm.model_for('strong')} if name else None,
               'prices_per_million_tokens': {'low': llm.price_for('low'), 'strong': llm.price_for('strong')} if name else None,
               'results': {}}
    rows_all = []
    for cfg in configs:
        rows = [r for (c, pid), r in done.items() if c == cfg and pid in ids]
        rows_all += rows
        if rows:
            summary['results'][cfg] = {'name': NAMES[cfg], **metrics(rows)}
    add_statistics(summary, done, ids, configs)
    with open(os.path.join(a.out, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(a.out, 'pairs.csv'), 'w', newline='', encoding='utf-8') as f:
        if rows_all:
            w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
            w.writeheader(); w.writerows(rows_all)
    print('\n| Setup | Pairs | Eligible kept | Ineligible ruled out | Balanced acc. | Calls (low+strong) | Est. cost |')
    print('|---|---|---|---|---|---|---|')
    for cfg, m in summary['results'].items():
        print(f"| {m['name']} | {m['pairs']} | {m['eligible_kept']} | {m['ineligible_ruled_out']} | {m['balanced_accuracy']} | "
              f"{m['calls_low']}+{m['calls_strong']} | ${m['cost_total']:.4f} |")
    print('\n| Setup | Balanced acc. (95% CI) | vs. B4: only this right / only B4 right | McNemar p |')
    print('|---|---|---|---|')
    for cfg, m in summary['results'].items():
        st = m.get('stats') or {}
        mc = st.get('mcnemar_vs_b4')
        print(f"| {m['name']} | {m['balanced_accuracy']} ({st.get('ci95', ['-', '-'])[0]}–{st.get('ci95', ['-', '-'])[1]}) | "
              + (f"{mc['only_this_right']} / {mc['only_b4_right']} | {mc['p']} |" if mc else '— | — |'))
    print(f"\nSaved {os.path.join(a.out, 'results.json')} and pairs.csv")


def _correct(r):
    return (r['status'] != 'not_eligible') if r['label'] == 2 else (r['status'] == 'not_eligible')


def _ba(rs):
    e = [_correct(r) for r in rs if r['label'] == 2]
    i = [_correct(r) for r in rs if r['label'] != 2]
    return (sum(e) / len(e) + sum(i) / len(i)) / 2 if e and i else None


def add_statistics(summary, done, ids, configs, boot=10000):
    """95% bootstrap CI for balanced accuracy (stratified by label) and an exact McNemar test against B4."""
    order = sorted(ids)
    b4 = {pid: done.get(('b4', pid)) for pid in order}
    for cfg in configs:
        rs = [done[(cfg, pid)] for pid in order if (cfg, pid) in done]
        if cfg not in summary['results'] or _ba(rs) is None:
            continue
        rng = random.Random(687)
        el = [r for r in rs if r['label'] == 2]
        no = [r for r in rs if r['label'] != 2]
        vals = sorted(_ba([rng.choice(el) for _ in el] + [rng.choice(no) for _ in no]) for _ in range(boot))
        st = {'ci95': [round(vals[int(0.025 * boot)], 3), round(vals[int(0.975 * boot)], 3)]}
        if cfg != 'b4' and all(b4.get(r['pair_id']) for r in rs):
            only_this = sum(1 for r in rs if _correct(r) and not _correct(b4[r['pair_id']]))
            only_b4 = sum(1 for r in rs if not _correct(r) and _correct(b4[r['pair_id']]))
            n, k = only_this + only_b4, min(only_this, only_b4)
            p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
            st['mcnemar_vs_b4'] = {'only_this_right': only_this, 'only_b4_right': only_b4, 'p': round(p, 4)}
        summary['results'][cfg]['stats'] = st


if __name__ == '__main__':
    main()
