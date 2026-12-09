"""The orchestrator agent: extract facts, filter, retrieve, check criteria with early stopping and a cost
budget, ask the clinician for missing facts, and keep a trace of every step (thought, action, observation)."""
from .facts import extract_facts
from .retrieval import hybrid_rank
from .checker import rule_check, tier1 as rule_tier1, tier2 as rule_tier2, fmt_num
from .knowledge import lab_short
from . import llm
from .criteria import clean as clean_criteria

DEFAULTS = {'top_k': 8, 'alpha': 0.6, 'budget': 0.50, 'price_low': 0.0005, 'price_strong': 0.02, 'use_llm': False,
            'strategy': 'cascade', 'use_filter': True, 'strict_llm': False, 'use_rules': True, 'early_stop': True,
            'verify_rejections': False, 'clean_criteria': False}
STRATEGIES = ('cascade', 'low_only', 'strong_only')  # agent; baseline B5 (cheap model on all); baseline B4 (strong model on all)


def age_ok(t, f):
    return f.age is None or ((t['min_age'] is None or f.age >= t['min_age']) and (t['max_age'] is None or f.age <= t['max_age']))


def sex_ok(t, f):
    return not f.sex or t['sex'] == 'All' or t['sex'] == f.sex


def recruiting(t):
    return t.get('status') in ('Recruiting', None)  # None = status not reported (benchmark data): keep


def near(t, f):
    return not f.state or not t['locations'] or any(loc['state'] == f.state for loc in t['locations'])


def fails(row):
    return (not row['exclusion'] and row['result'] == 'no') or (row['exclusion'] and row['result'] == 'yes')


def _row(x, out, tier):
    return {'criterion': x['criterion'], 'exclusion': x['exclusion'], 'result': out['res'], 'evidence': out['ev'], 'tier': tier}


def _llm_call(tier, patient, trial_id, items, cost, s, state, f, mode='check'):
    """One batched model call for several criteria; falls back to the rule-based checker if the model fails."""
    if state.get('llm_down'):
        raise llm.LLMError(state['llm_down'])
    try:
        res, info = llm.batch_check(tier, patient, trial_id, items, state['provider'], mode=mode)
    except llm.LLMError as e:
        if s['strict_llm']:
            raise
        state['llm_down'] = f'{type(e).__name__}: {e}'[:200]
        raise
    cost['calls_low' if tier == 'low' else 'calls_strong'] += 1
    cost['tokens_in'] += info['tokens_in']; cost['tokens_out'] += info['tokens_out']; cost['spent'] += info['cost']
    return res


def _check_trial_llm(t, crits, f, patient, s, cost, state):
    """Batched LLM checking of one trial. Returns rows (in check order), stopped_by, notes, local questions."""
    strategy = s['strategy']
    name = state['provider']
    t_in, t_out = llm.estimate_tokens(llm.build_prompt(patient, t['id'], crits), len(crits))
    cost['fixed'] += llm.cost_of('strong', t_in, t_out, name)   # estimate: strong model on every criterion (B4)
    use_rules, early = s['use_rules'], s['early_stop']        # switches for the ablation study
    order = sorted(range(len(crits)), key=lambda i: 0 if (strategy == 'cascade' and use_rules and crits[i]['rule']) else 1)
    rows, stopped, notes = {}, None, []

    def run_tier(tier, idx, label, mode='check'):
        items = [crits[i] for i in idx]
        try:
            outs = _llm_call(tier, patient, t['id'], items, cost, s, state, f, mode)
        except llm.LLMError:
            if s['strict_llm']:
                raise
            outs = [(rule_tier1 if tier == 'low' else rule_tier2)(x['criterion'], f, x['exclusion']) for x in items]
            notes.append('model unavailable, rule-based fallback used')
            label = 'rule fallback'
        for i, out in zip(idx, outs):
            rows[i] = _row(crits[i], out, label)
        if tier == 'low':
            cost['low_cost'] += len(idx)
        else:
            cost['escalated'] += len(idx)

    if strategy == 'cascade':
        for i in order:                                   # 1) free rule checks; stop at the first failure
            if use_rules and crits[i]['rule']:
                rows[i] = _row(crits[i], crits[i]['rule'], 'rule'); cost['rule'] += 1
                if fails(rows[i]) and not stopped:
                    stopped = crits[i]['criterion']
                    if early:
                        break
        rest = [i for i in order if i not in rows]
        if (not stopped or not early) and rest:
            run_tier('low', rest, 'low-cost')             # 2) one low-cost call for the remaining criteria
            bad = [i for i in rest if fails(rows[i])]
            verified = set()
            if bad and not stopped and s['verify_rejections']:
                # agent v2 (True): before ruling a trial out, the strong model re-checks the failing criteria together
                # with the unsure ones, in one call, so a low-cost false "no" cannot lose a patient.
                # agent v3 ('fails'): the strong model re-checks only the failing criteria (a much shorter call);
                # unsure criteria are then escalated as usual if the trial is still in.
                # agent v4 ('grounded'): as v3, but the strong model must quote the note for every failure, and a
                # failure whose quote is not found in the note is kept for review instead of ruling the trial out.
                only_fails = s['verify_rejections'] in ('fails', 'grounded')
                grounded_mode = s['verify_rejections'] == 'grounded'
                check = bad + ([] if only_fails else [i for i in rest if rows[i]['result'] == 'unsure'])
                e_in, e_out = llm.estimate_tokens(llm.build_prompt(patient, t['id'], [crits[i] for i in check]), len(check))
                if cost['spent'] + llm.cost_of('strong', e_in, e_out, name) <= s['budget']:
                    run_tier('strong', check, 'verified' if grounded_mode else 'escalated', 'verify' if grounded_mode else 'check')
                    verified = set(check)
                    if grounded_mode:
                        for i in check:
                            if fails(rows[i]) and not llm.grounded(rows[i]['evidence'], patient):
                                rows[i]['result'] = 'unsure'
                                rows[i]['evidence'] += ' (no quote from the note: kept for review)'
                    bad = [i for i in rest if fails(rows[i])]
                    rest_done = not only_fails
                else:
                    notes.append('budget reached, rejection not verified')
                    rest_done = False
            else:
                rest_done = False
            if bad and not stopped:
                stopped = crits[bad[0]]['criterion']
            if not (stopped and early) and not rest_done:  # early stop: no escalation for a trial already ruled out
                unsure = [i for i in rest if rows[i]['result'] == 'unsure' and i not in verified]
                if unsure:                                # 3) escalate only unsure criteria, within the budget
                    e_in, e_out = llm.estimate_tokens(llm.build_prompt(patient, t['id'], [crits[i] for i in unsure]), len(unsure))
                    if cost['spent'] + llm.cost_of('strong', e_in, e_out, name) <= s['budget']:
                        run_tier('strong', unsure, 'escalated')
                        bad = [i for i in unsure if fails(rows[i])]
                        if bad and not stopped:
                            stopped = crits[bad[0]]['criterion']
                    else:
                        notes.append('budget reached, no escalation')
    else:                                                 # baselines: one model checks every criterion
        run_tier('low' if strategy == 'low_only' else 'strong', order, 'low-cost' if strategy == 'low_only' else 'strong')
        bad = [i for i in order if fails(rows[i])]
        stopped = crits[bad[0]]['criterion'] if bad else None
    out_rows = []
    for i in order:
        if i in rows:
            out_rows.append(rows[i])
        else:
            out_rows.append({'criterion': crits[i]['criterion'], 'exclusion': crits[i]['exclusion'], 'result': 'skip',
                             'evidence': 'Skipped: trial already ruled out', 'tier': '—'})
            cost['skipped'] += 1
    local_q = {}
    for z in out_rows:
        if z['result'] == 'unsure':
            k = 'crit:' + z['criterion']
            local_q[k] = {'key': k, 'kind': 'criterion', 'criterion': z['criterion'],
                          'q': ('Exclusion: ' if z['exclusion'] else 'Inclusion: ') + z['criterion'] + ' — does this apply?'}
    return out_rows, stopped, notes, local_q


def _answers_text(answers):
    """Clinician answers as extra lines for the model's patient note."""
    lines = []
    if answers.get('age') is not None:
        lines.append(f"Age: {answers['age']}")
    lines += [f'{k}: {v}' for k, v in (answers.get('labs') or {}).items()]
    lines += [f"{k}: {'yes' if v else 'no'}" for k, v in (answers.get('concepts') or {}).items()]
    lines += [f"{k}: {'applies' if v else 'does not apply'}" for k, v in (answers.get('criteria') or {}).items()]
    return ('\n\nClinician answers:\n' + '\n'.join(lines)) if lines else ''


def run_agent(summary, trials, settings=None, answers=None):
    s = {**DEFAULTS, **(settings or {})}
    answers = answers or {}
    crit_answers = answers.get('criteria') or {}
    trace = []
    log = lambda thought, action, obs: trace.append({'thought': thought, 'action': action, 'observation': obs})
    if s['strategy'] not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    cost = {'rule': 0, 'low_cost': 0, 'escalated': 0, 'skipped': 0, 'spent': 0.0, 'fixed': 0.0,
            'calls_low': 0, 'calls_strong': 0, 'tokens_in': 0, 'tokens_out': 0}
    checker1, checker2, mode = llm.checkers(s['use_llm'])
    provider = llm.provider_name() if s['use_llm'] else None
    if s['use_llm'] and not provider:
        if s['strict_llm']:
            raise llm.LLMError('No LLM provider configured (set GITHUB_TOKEN, GITHUB_MODELS_TOKEN, or ANTHROPIC_API_KEY)')
        mode = 'rule-based (no LLM key found)'
    if provider:
        mode = f"llm: {provider} ({llm.model_for('low', provider)} → {llm.model_for('strong', provider)})"
    state = {'provider': provider}

    f = extract_facts(summary, answers)
    conds = ', '.join(k for k, v in f.concepts.items() if v) or 'none found'
    labs = ', '.join(f'{lab_short(k)} {fmt_num(v)}' for k, v in f.labs.items()) or 'none'
    log('I need the patient’s key facts before searching.', 'extract_facts(patient_summary)',
        f"age {f.age if f.age is not None else '?'}, {f.sex or 'sex ?'}, {f'{f.city}, {f.state}' if f.city else 'location ?'}; conditions: {conds}; labs: {labs}")
    questions = {}
    if f.age is None:
        questions['age'] = {'key': 'age', 'kind': 'age', 'q': 'What is the patient’s age?', 'trials': ['all']}

    if s['use_filter']:
        s1 = [t for t in trials if recruiting(t)]
        s2 = [t for t in s1 if age_ok(t, f) and sex_ok(t, f)]
        s3 = [t for t in s2 if near(t, f)]
    else:
        s1 = s2 = s3 = list(trials)
    funnel = [len(trials), len(s1), len(s2), len(s3)]
    log('Remove trials the patient cannot join before spending any model calls.',
        f"trial_filter(status=\"Recruiting\", age={f.age if f.age is not None else '?'}, sex={f.sex or '?'}, state={f.state or 'any'})",
        f"{len(trials)} trials → {len(s1)} recruiting → {len(s2)} fit age and sex → {len(s3)} near {f.state or 'any location'}"
        + (f" ({unreported} trials do not report status or location and were kept)" if (unreported := sum(1 for t in trials if t.get('status') is None)) else ''))

    ranked = hybrid_rank(summary, s3, s['alpha'], int(s['top_k']))
    log('Rank the remaining trials by keyword and meaning similarity.', f"hybrid_retrieve(top_k={int(s['top_k'])}, alpha={s['alpha']})",
        '  '.join(f"{r['trial']['id']} {r['fused']:.2f}" for r in ranked))

    patient = summary + _answers_text(answers)
    for r in ranked:
        t = r['trial']
        inc, exc = t['inclusion'], t['exclusion']
        if s['clean_criteria']:                          # agent v4: drop headers, merge alternatives
            inc, exc = clean_criteria(inc), clean_criteria(exc, exclusion=True)
        crits = [{'criterion': c, 'exclusion': False} for c in inc] + [{'criterion': c, 'exclusion': True} for c in exc]
        for x in crits:
            x['rule'] = rule_check(x['criterion'], f)
        if provider:
            rows, stopped, notes, local_q = _check_trial_llm(t, crits, f, patient, s, cost, state)
            order = []
        else:
            cost['fixed'] += len(crits) * s['price_strong']
            order = sorted(crits, key=lambda x: 0 if x['rule'] else 1)  # free rule checks first (stable)
            rows, stopped, notes, local_q = [], None, [], {}
        for x in order:
            if stopped:
                rows.append({'criterion': x['criterion'], 'exclusion': x['exclusion'], 'result': 'skip', 'evidence': 'Skipped: trial already ruled out', 'tier': '—'})
                cost['skipped'] += 1
                continue
            if x['rule']:
                out, tier = x['rule'], 'rule'; cost['rule'] += 1
            else:
                out, tier = checker1(x['criterion'], f, x['exclusion']), 'low-cost'
                cost['low_cost'] += 1; cost['spent'] += s['price_low']
                if out['res'] == 'unsure':
                    if cost['spent'] + s['price_strong'] <= s['budget']:
                        out, tier = checker2(x['criterion'], f, x['exclusion']), 'escalated'
                        cost['escalated'] += 1; cost['spent'] += s['price_strong']
                    else:
                        notes.append('budget reached, no escalation')
            if out['res'] == 'unsure' and out.get('missing'):
                local_q[out['missing']['key']] = out['missing']
            elif out['res'] == 'unsure' and not x['rule']:
                local_q['crit:' + x['criterion']] = {'key': 'crit:' + x['criterion'], 'kind': 'criterion', 'criterion': x['criterion'],
                                                     'q': ('Exclusion: ' if x['exclusion'] else 'Inclusion: ') + x['criterion'] + ' — does this apply?'}
            row = {'criterion': x['criterion'], 'exclusion': x['exclusion'], 'result': out['res'], 'evidence': out['ev'], 'tier': tier}
            rows.append(row)
            if fails(row):
                stopped = x['criterion']
        unsure = sum(1 for z in rows if z['result'] == 'unsure')
        if not stopped:
            for k, q in local_q.items():
                g = questions.get(k) or {**q, 'trials': []}
                g['trials'].append(t['id']); questions[k] = g
        r['rows'], r['stopped_by'] = rows, stopped
        log(f"Check {t['id']} criteria: rules first, then the low-cost model; escalate only unsure ones."
            + (' (one batched model call per tier)' if provider else ''),
            f"check_criteria({t['id']}) → {sum(z['tier'] == 'rule' for z in rows)} rule, {sum(z['tier'] == 'low-cost' for z in rows)} low-cost, {sum(z['tier'] == 'escalated' for z in rows)} escalated",
            f"Ruled out by “{stopped}”; stopped early and skipped {sum(z['result'] == 'skip' for z in rows)} criteria" if stopped else
            (f'{unsure} criteria still unsure → needs clinician review' if unsure else 'All criteria satisfied → likely eligible' + (f' ({notes[0]})' if notes else '')))

    qs = [q for q in questions.values() if not (q['kind'] == 'criterion' and q['criterion'] in crit_answers)]
    for r in ranked:
        for row in r['rows']:
            if row['result'] == 'unsure' and row['criterion'] in crit_answers:
                row['result'] = 'yes' if crit_answers[row['criterion']] else 'no'
                row['evidence'], row['tier'] = 'Clinician answer', 'clinician'
    for r in ranked:
        r['status'] = 'not_eligible' if any(fails(z) for z in r['rows']) else ('needs_review' if any(z['result'] == 'unsure' for z in r['rows']) else 'likely_eligible')
    rank_order = {'likely_eligible': 0, 'needs_review': 1, 'not_eligible': 2}
    ranked.sort(key=lambda r: (rank_order[r['status']], -r['fused']))
    if qs:
        log('Some facts are missing; ask the clinician instead of guessing.', f'ask_clinician({len(qs)} questions)', '\n'.join('• ' + q['q'] for q in qs))
    counts = {k: sum(r['status'] == k for r in ranked) for k in rank_order}
    saving = 1 - cost['spent'] / cost['fixed'] if cost['fixed'] > 0 else 0.0
    if state.get('llm_down'):
        log('The model could not be reached, so the rule-based checker was used instead.', 'fallback()', state['llm_down'])
    log('Stop: every candidate trial has been scored.', 'finish()',
        f"{counts['likely_eligible']} likely eligible, {counts['needs_review']} need review, {counts['not_eligible']} not eligible. "
        f"Estimated cost ${cost['spent']:.4f} vs ${cost['fixed']:.3f} if a strong model checked every criterion ({round(saving * 100)}% lower)."
        + (f" Model calls: {cost['calls_low']} low-cost, {cost['calls_strong']} strong; tokens {cost['tokens_in']} in, {cost['tokens_out']} out." if provider else ''))
    return {
        'facts': f.to_dict(), 'funnel': funnel, 'counts': counts, 'mode': mode,
        'cost': {**cost, 'spent': round(cost['spent'], 6 if provider else 4), 'fixed': round(cost['fixed'], 6 if provider else 4), 'saving': round(saving, 4)},
        'trials': [{'id': r['trial']['id'], 'title': r['trial']['title'], 'locations': r['trial']['locations'],
                    'bm25': round(r['bm25'], 3), 'vector': round(r['vector'], 3), 'match': round(r['fused'], 3),
                    'status': r['status'], 'stopped_by': r['stopped_by'], 'criteria': r['rows']} for r in ranked],
        'questions': qs, 'trace': trace, 'settings': s,
    }
