"""Tests for the LLM path with a fake model (no network): batching, cascade, early stopping, budget,
baselines, fallback, parsing, and the response cache."""
import json

import pytest

from agent import llm, run_agent

TRIAL = {'id': 'T1', 'title': 'Test trial', 'status': None, 'sex': 'All', 'min_age': None, 'max_age': None,
         'conditions': [], 'locations': [], 'summary': 'test',
         'inclusion': ['Diagnosis of asthma', 'Uses an inhaler daily'], 'exclusion': ['Current smoker']}
PATIENT = 'A 40-year-old woman with asthma. Uses an albuterol inhaler daily. Never smoked.'


class FakeModel:
    """Answers by criterion text; records every call."""
    def __init__(self, low, strong=None):
        self.answers = {'low': low, 'strong': strong or {}}
        self.calls = []

    def __call__(self, name, model, prompt):
        tier = 'low' if model == llm.model_for('low', name) else 'strong'
        self.calls.append((tier, prompt))
        crit_lines = [l for l in prompt.splitlines() if l[:1].isdigit() and '. [' in l]
        results = []
        for line in crit_lines:
            i = int(line.split('.')[0])
            text = line.split('] ', 1)[1]
            results.append({'id': i, 'result': self.answers[tier].get(text, 'unsure'), 'evidence': f'{tier} says'})
        return json.dumps({'results': results}), 100 * len(crit_lines), 30 * len(crit_lines)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv('GITHUB_TOKEN', 'test-token')
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('LLM_PROVIDER', raising=False)
    monkeypatch.setenv('LLM_CACHE', str(tmp_path / 'cache.jsonl'))
    monkeypatch.setattr(llm, '_cache', None)

    def install(low, strong=None):
        m = FakeModel(low, strong)
        monkeypatch.setattr(llm, '_chat', m)
        return m
    return install


def settings(**kw):
    return {'use_llm': True, 'top_k': 1, 'use_filter': False, **kw}


def test_cascade_one_batched_call_when_all_clear(fake):
    m = fake({'Diagnosis of asthma': 'yes', 'Uses an inhaler daily': 'yes', 'Current smoker': 'no'})
    r = run_agent(PATIENT, [TRIAL], settings())
    assert r['trials'][0]['status'] == 'likely_eligible'
    assert [c[0] for c in m.calls] == ['low']                       # one call for all three criteria
    assert r['cost']['calls_low'] == 1 and r['cost']['calls_strong'] == 0
    assert r['cost']['tokens_in'] == 300 and r['cost']['spent'] > 0
    assert r['mode'].startswith('llm: github')


def test_cascade_escalates_only_unsure(fake):
    m = fake({'Diagnosis of asthma': 'yes', 'Uses an inhaler daily': 'unsure', 'Current smoker': 'no'},
             {'Uses an inhaler daily': 'yes'})
    r = run_agent(PATIENT, [TRIAL], settings())
    assert [c[0] for c in m.calls] == ['low', 'strong']
    strong_prompt = m.calls[1][1]
    assert 'Uses an inhaler daily' in strong_prompt and 'Current smoker' not in strong_prompt
    assert r['trials'][0]['status'] == 'likely_eligible'
    assert r['cost']['escalated'] == 1


def test_cascade_no_escalation_after_failure(fake):
    m = fake({'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'unsure', 'Current smoker': 'unsure'})
    r = run_agent(PATIENT, [TRIAL], settings())
    assert [c[0] for c in m.calls] == ['low']                       # early stop: strong model never called
    assert r['trials'][0]['status'] == 'not_eligible'
    assert r['trials'][0]['stopped_by'] == 'Diagnosis of asthma'


def test_rule_failure_needs_no_model_call(fake):
    m = fake({})
    trial = {**TRIAL, 'inclusion': ['Age 60 to 80 years'] + TRIAL['inclusion']}
    r = run_agent(PATIENT, [trial], settings())
    assert m.calls == [] and r['trials'][0]['status'] == 'not_eligible'
    assert r['cost']['skipped'] == 3


def test_budget_blocks_escalation(fake):
    m = fake({'Diagnosis of asthma': 'yes', 'Uses an inhaler daily': 'unsure', 'Current smoker': 'no'})
    r = run_agent(PATIENT, [TRIAL], settings(budget=0))
    assert [c[0] for c in m.calls] == ['low'] and r['trials'][0]['status'] == 'needs_review'
    assert r['questions'][0]['criterion'] == 'Uses an inhaler daily'


@pytest.mark.parametrize('strategy,tier', [('low_only', 'low'), ('strong_only', 'strong')])
def test_baselines_use_one_model_for_everything(fake, strategy, tier):
    m = fake({'Diagnosis of asthma': 'yes'}, {'Diagnosis of asthma': 'yes'})
    r = run_agent(PATIENT, [TRIAL], settings(strategy=strategy))
    assert [c[0] for c in m.calls] == [tier]
    assert r['cost']['rule'] == 0 and r['cost']['skipped'] == 0


def test_fallback_to_rules_when_model_fails(fake, monkeypatch):
    def broken(*a):
        raise llm.LLMError('HTTP 401: bad token')
    monkeypatch.setattr(llm, '_chat', broken)
    r = run_agent(PATIENT, [TRIAL], settings())
    assert any(z['tier'] == 'rule fallback' for z in r['trials'][0]['criteria'])
    assert r['trace'][-2]['action'] == 'fallback()'


def test_strict_mode_raises_on_rate_limit(fake, monkeypatch):
    def limited(*a):
        raise llm.RateLimited('HTTP 429')
    monkeypatch.setattr(llm, '_chat', limited)
    with pytest.raises(llm.RateLimited):
        run_agent(PATIENT, [TRIAL], settings(strict_llm=True))


def test_cache_avoids_repeat_calls(fake, monkeypatch):
    m = fake({'Diagnosis of asthma': 'yes', 'Uses an inhaler daily': 'yes', 'Current smoker': 'no'})
    run_agent(PATIENT, [TRIAL], settings())
    monkeypatch.setattr(llm, '_cache', None)                         # reload from disk, as in a new process
    r = run_agent(PATIENT, [TRIAL], settings())
    assert len(m.calls) == 1 and r['trials'][0]['status'] == 'likely_eligible'


def test_no_key_falls_back_to_rules(monkeypatch):
    for k in ('MODELS_TOKEN', 'GITHUB_TOKEN', 'GITHUB_MODELS_TOKEN', 'ANTHROPIC_API_KEY', 'LLM_PROVIDER'):
        monkeypatch.delenv(k, raising=False)
    r = run_agent(PATIENT, [TRIAL], settings())
    assert r['mode'] == 'rule-based (no LLM key found)'


def test_parse_results_is_robust():
    text = 'Here you go:\n{"results": [{"id": 2, "result": "YES", "evidence": "x"}, {"id": 9, "result": "no"}, {"id": "a"}]}'
    out = llm.parse_results(text, 3)
    assert [o['res'] for o in out] == ['unsure', 'yes', 'unsure']
    assert llm.parse_results('not json', 2)[0]['res'] == 'unsure'


def test_anthropic_selected_when_key_set(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'k'); monkeypatch.delenv('LLM_PROVIDER', raising=False)
    assert llm.provider_name() == 'anthropic' and llm.model_for('low') == 'claude-haiku-5-5'
    monkeypatch.setenv('LLM_PROVIDER', 'github'); monkeypatch.setenv('GITHUB_TOKEN', 't')
    assert llm.provider_name() == 'github' and llm.model_for('strong') == 'openai/gpt-4o'


def test_ablation_without_rules_sends_rule_criteria_to_model(fake):
    m = fake({'Age 18 to 80 years': 'yes', 'Diagnosis of asthma': 'yes', 'Uses an inhaler daily': 'yes', 'Current smoker': 'no'})
    trial = {**TRIAL, 'inclusion': ['Age 18 to 80 years'] + TRIAL['inclusion']}
    r = run_agent(PATIENT, [trial], settings(use_rules=False))
    assert r['cost']['rule'] == 0 and 'Age 18 to 80 years' in m.calls[0][1]


def test_ablation_without_early_stop_keeps_checking(fake):
    m = fake({'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'unsure', 'Current smoker': 'no'},
             {'Uses an inhaler daily': 'yes'})
    trial = {**TRIAL, 'inclusion': ['Age 60 to 80 years'] + TRIAL['inclusion']}   # fails a free rule first
    r = run_agent(PATIENT, [trial], settings(early_stop=False))
    assert [c[0] for c in m.calls] == ['low', 'strong']                         # no stop after the rule or the low-cost failure
    assert r['trials'][0]['status'] == 'not_eligible' and r['cost']['skipped'] == 0
    assert r['trials'][0]['stopped_by'] == 'Age 60 to 80 years'


def test_non_json_reply_gives_clear_error(monkeypatch):
    class Resp:
        status = 200
        def read(self): return b'<html>Sign in</html>'
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(llm.urllib.request, 'urlopen', lambda req, timeout=0: Resp())
    with pytest.raises(llm.LLMError, match='not JSON'):
        llm._post('https://example.test', {}, {})


def test_models_token_secret_is_used(monkeypatch):
    for k in ('MODELS_TOKEN', 'GITHUB_TOKEN', 'GITHUB_MODELS_TOKEN', 'ANTHROPIC_API_KEY', 'LLM_PROVIDER'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('MODELS_TOKEN', 'secret-value')
    assert llm.provider_name() == 'github' and llm._token(llm.PROVIDERS['github']) == 'secret-value'


def test_anthropic_request_has_no_temperature(monkeypatch):
    sent = {}
    def fake_post(url, headers, body, timeout=90):
        sent.update(body)
        return {'content': [{'text': '{"results": []}'}], 'usage': {'input_tokens': 5, 'output_tokens': 2}}
    monkeypatch.setattr(llm, '_post', fake_post)
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'k'); monkeypatch.delenv('LLM_TEMPERATURE', raising=False)
    llm._chat('anthropic', 'claude-haiku-5-5', 'hi')
    assert 'temperature' not in sent and sent['model'] == 'claude-haiku-5-5'


def test_parse_results_recovers_cut_off_reply():
    text = '{"results": [{"id": 1, "result": "yes", "evidence": "54 \\"year\\" old"}, {"id": 2, "result": "no", "evidence": "no DM"}, {"id": 3, "result": "unsure", "evid'
    out = llm.parse_results(text, 3)
    assert [o['res'] for o in out] == ['yes', 'no', 'unsure']
    assert out[0]['ev'] == '54 "year" old' and out[2]['ev'] == 'No answer from the model'


def test_agent_v2_verifies_rejection_with_strong_model(fake):
    m = fake({'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'yes', 'Current smoker': 'no'},
             {'Diagnosis of asthma': 'yes'})                                  # the cheap model was wrong
    r = run_agent(PATIENT, [TRIAL], settings(verify_rejections=True))
    assert [c[0] for c in m.calls] == ['low', 'strong']
    assert 'Diagnosis of asthma' in m.calls[1][1] and 'Current smoker' not in m.calls[1][1]
    assert r['trials'][0]['status'] == 'likely_eligible'


def test_agent_v2_still_rules_out_when_strong_model_agrees(fake):
    m = fake({'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'unsure', 'Current smoker': 'no'},
             {'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'yes'})
    r = run_agent(PATIENT, [TRIAL], settings(verify_rejections=True))
    assert [c[0] for c in m.calls] == ['low', 'strong']                       # one strong call covers both
    assert r['trials'][0]['status'] == 'not_eligible' and r['trials'][0]['stopped_by'] == 'Diagnosis of asthma'


def test_agent_v3_verifies_only_the_failing_criterion(fake):
    m = fake({'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'unsure', 'Current smoker': 'no'},
             {'Diagnosis of asthma': 'yes', 'Uses an inhaler daily': 'yes'})   # the cheap model was wrong
    r = run_agent(PATIENT, [TRIAL], settings(verify_rejections='fails'))
    assert [c[0] for c in m.calls] == ['low', 'strong', 'strong']
    assert 'Diagnosis of asthma' in m.calls[1][1] and 'Uses an inhaler daily' not in m.calls[1][1]   # short check first
    assert 'Uses an inhaler daily' in m.calls[2][1] and 'Diagnosis of asthma' not in m.calls[2][1]   # then usual escalation
    assert r['trials'][0]['status'] == 'likely_eligible'


def test_agent_v3_rules_out_without_escalating_when_confirmed(fake):
    m = fake({'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'unsure', 'Current smoker': 'no'},
             {'Diagnosis of asthma': 'no'})
    r = run_agent(PATIENT, [TRIAL], settings(verify_rejections='fails'))
    assert [c[0] for c in m.calls] == ['low', 'strong']                       # early stop: no escalation after confirming
    assert r['trials'][0]['status'] == 'not_eligible' and r['trials'][0]['stopped_by'] == 'Diagnosis of asthma'


def test_clean_criteria_drops_headers_and_merges_alternatives():
    from agent.criteria import clean
    items = ['Criteria for hospitalisation:', 'Prednisone up to 60 mg/day for 2 months, OR', 'Methotrexate for 3 months',
             'Group 1: relapsed disease after one regimen', 'Group 2: refractory disease', 'Age 18 or older']
    out = clean(items)
    assert 'Criteria for hospitalisation:' not in out
    assert 'Prednisone up to 60 mg/day for 2 months, OR Methotrexate for 3 months' in out
    assert out[-1].startswith('Meets at least one of the following: Group 1') and 'Group 2' in out[-1]
    assert 'Age 18 or older' in out                              # "or" inside a criterion is not an alternative marker
    assert clean(['Group 1: x', 'Group 2: y'], exclusion=True) == ['Group 1: x', 'Group 2: y']


def test_grounded_quote_check():
    from agent import llm
    note = 'A 58-year-old man with type 2 diabetes and an HbA1c of 9.1%.'
    assert llm.grounded('claude-sonnet-5-5: "58-year-old man with type 2 diabetes"', note)
    assert not llm.grounded('claude-sonnet-5-5: patient was not enrolled in Mexico', note)


def test_agent_v4_keeps_ungrounded_rejection_for_review(fake):
    m = fake({'Diagnosis of asthma': 'no', 'Uses an inhaler daily': 'yes', 'Current smoker': 'no'},
             {'Diagnosis of asthma': 'no'})                    # strong model still says "no", but quotes nothing
    r = run_agent(PATIENT, [TRIAL], settings(verify_rejections='grounded', clean_criteria=True))
    t = r['trials'][0]
    assert [c[0] for c in m.calls] == ['low', 'strong']
    assert t['status'] == 'needs_review' and 'kept for review' in ' '.join(c['evidence'] for c in t['criteria'])
