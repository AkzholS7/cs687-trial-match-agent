"""Real language-model checks for the two tiers of the agent.

Providers (choose with the environment variable LLM_PROVIDER, or let the app pick automatically):
  github     GitHub Models (free, rate-limited). Uses GITHUB_MODELS_TOKEN or the GITHUB_TOKEN that
             Codespaces provides. Tier 1 = openai/gpt-4o-mini, tier 2 = openai/gpt-4o.
  anthropic  Claude through the Anthropic API (paid). Uses ANTHROPIC_API_KEY.
             Tier 1 = claude-haiku-5-5, tier 2 = claude-sonnet-5-5.
Model names can be changed with LLM_LOW_MODEL and LLM_STRONG_MODEL. Prices (US dollars per million
tokens, used only for cost estimates) can be changed with LLM_PRICE_LOW_IN, LLM_PRICE_LOW_OUT,
LLM_PRICE_STRONG_IN, LLM_PRICE_STRONG_OUT; check the provider's current price list before reporting.

The agent sends all criteria of one trial in ONE request per tier (batching), which keeps the number of
calls low. Responses can be cached on disk (LLM_CACHE=path.jsonl) so an evaluation can be resumed
without paying for, or waiting on, the same request twice. No third-party packages are needed.
"""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request

from .checker import tier1 as rule_tier1, tier2 as rule_tier2

PROVIDERS = {
    'github': {
        'url': 'https://models.github.ai/inference/chat/completions', 'keys': ['GITHUB_MODELS_TOKEN', 'GITHUB_TOKEN'],
        'format': 'openai', 'low': 'openai/gpt-4o-mini', 'strong': 'openai/gpt-4o',
        # OpenAI list prices per 1M tokens (input, output) for gpt-4o-mini and gpt-4o; GitHub Models itself is free.
        'price': {'low': (0.15, 0.60), 'strong': (2.50, 10.00)},
    },
    'anthropic': {
        'url': 'https://api.anthropic.com/v1/messages', 'keys': ['ANTHROPIC_API_KEY'],
        'format': 'anthropic', 'low': 'claude-haiku-5-5', 'strong': 'claude-sonnet-5-5',
        # Placeholder prices per 1M tokens: set LLM_PRICE_* from the Anthropic pricing page before reporting costs.
        'price': {'low': (1.00, 5.00), 'strong': (3.00, 15.00)},
    },
}

SYSTEM = ('You are a clinical research coordinator who screens patients for clinical trials. '
          'Judge each eligibility criterion using only the patient note. Do not invent facts.')
PROMPT = """Patient note:
{patient}

Eligibility criteria of trial {trial_id}:
{criteria}

For each criterion, decide:
- Inclusion criterion: "yes" if the patient meets it, "no" if the patient clearly does not.
- Exclusion criterion: "yes" if the exclusion applies to the patient (the patient would be excluded), "no" if it does not.
- "unsure" if the note does not give enough information to decide.
A condition that is not mentioned may be treated as absent ("no" for an exclusion) only when it would normally be
documented in a note like this one; otherwise answer "unsure".

Reply with JSON only, in this exact form:
{{"results": [{{"id": 1, "result": "yes", "evidence": "short quote from the note or reason"}}]}}"""


class LLMError(Exception):
    def __init__(self, msg, transient=False):
        super().__init__(msg)
        self.transient = transient  # True for network errors and server errors worth retrying


class RateLimited(LLMError):
    pass


def _token(cfg):
    return next((os.environ[k] for k in cfg['keys'] if os.environ.get(k)), None)


def provider_name():
    """The provider to use, or None when no key or token is available."""
    name = os.environ.get('LLM_PROVIDER')
    if name:
        return name if name in PROVIDERS and _token(PROVIDERS[name]) else None
    if os.environ.get('ANTHROPIC_API_KEY'):
        return 'anthropic'
    if os.environ.get('GITHUB_MODELS_TOKEN') or os.environ.get('GITHUB_TOKEN'):
        return 'github'
    return None


def model_for(tier, name=None):
    cfg = PROVIDERS[name or provider_name()]
    env = os.environ.get('LLM_LOW_MODEL' if tier == 'low' else 'LLM_STRONG_MODEL')
    return env or cfg[tier]


def price_for(tier, name=None):
    cfg = PROVIDERS[name or provider_name()]
    p_in, p_out = cfg['price'][tier]
    t = 'LOW' if tier == 'low' else 'STRONG'
    return float(os.environ.get(f'LLM_PRICE_{t}_IN', p_in)), float(os.environ.get(f'LLM_PRICE_{t}_OUT', p_out))


def cost_of(tier, tokens_in, tokens_out, name=None):
    p_in, p_out = price_for(tier, name)
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000


def estimate_tokens(text, n_items):
    """Rough token estimate used before a call (about 4 characters per token, about 40 output tokens per criterion)."""
    return len(text) // 4 + 60, 40 * n_items + 20


def build_prompt(patient, trial_id, items):
    lines = [f"{i + 1}. [{'Exclusion' if it['exclusion'] else 'Inclusion'}] {it['criterion']}" for i, it in enumerate(items)]
    return PROMPT.format(patient=patient.strip(), trial_id=trial_id, criteria='\n'.join(lines))


# ---------------- cache ----------------
_lock = threading.Lock()
_cache = None


def _cache_path():
    return os.environ.get('LLM_CACHE')


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        path = _cache_path()
        if path and os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        _cache[rec['key']] = rec
    return _cache


def _cache_put(key, rec):
    path = _cache_path()
    if not path:
        return
    with _lock:
        _load_cache()[key] = rec
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'key': key, **rec}) + '\n')


# ---------------- HTTP ----------------
def _post(url, headers, body, timeout=90):
    req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'), headers=headers, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        detail = e.read().decode('utf-8', 'replace')[:300]
        if e.code == 429:
            raise RateLimited(f'Rate limit reached (HTTP 429): {detail}')
        raise LLMError(f'HTTP {e.code}: {detail}', transient=e.code >= 500)
    except (urllib.error.URLError, TimeoutError) as e:
        raise LLMError(f'Network error: {e}', transient=True)


def _chat(name, model, prompt):
    """Send one prompt; return (text, tokens_in, tokens_out)."""
    cfg = PROVIDERS[name]
    key = _token(cfg)
    if cfg['format'] == 'openai':
        body = {'model': model, 'temperature': 0, 'max_tokens': 2000,
                'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]}
        data = _post(cfg['url'], {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json',
                                  'Accept': 'application/vnd.github+json'}, body)
        usage = data.get('usage') or {}
        return data['choices'][0]['message']['content'], usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0)
    body = {'model': model, 'max_tokens': 2000, 'temperature': 0, 'system': SYSTEM, 'messages': [{'role': 'user', 'content': prompt}]}
    data = _post(cfg['url'], {'x-api-key': key, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'}, body)
    usage = data.get('usage') or {}
    return ''.join(b.get('text', '') for b in data['content']), usage.get('input_tokens', 0), usage.get('output_tokens', 0)


def parse_results(text, n):
    """Parse the model's JSON reply into a list of n dicts {'res', 'ev'}; anything missing becomes 'unsure'."""
    out = [{'res': 'unsure', 'ev': 'No answer from the model'} for _ in range(n)]
    try:
        data = json.loads(text[text.index('{'):text.rindex('}') + 1])
    except ValueError:
        return out
    for item in data.get('results', []):
        try:
            i = int(item.get('id')) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < n:
            res = str(item.get('result', 'unsure')).lower().strip()
            out[i] = {'res': res if res in ('yes', 'no', 'unsure') else 'unsure', 'ev': str(item.get('evidence', ''))[:300]}
    return out


def batch_check(tier, patient, trial_id, items, name=None, retries=4):
    """Check several criteria of one trial in one request.

    Returns (results, info) where results is a list of {'res', 'ev'} in the order of items and info holds
    model, tokens_in, tokens_out, cost, cached. Raises RateLimited or LLMError.
    """
    name = name or provider_name()
    if not name:
        raise LLMError('No LLM provider configured')
    model = model_for(tier, name)
    prompt = build_prompt(patient, trial_id, items)
    key = hashlib.sha256(f'{name}|{model}|{SYSTEM}|{prompt}'.encode('utf-8')).hexdigest()
    hit = _load_cache().get(key)
    if hit:
        text, t_in, t_out, cached = hit['text'], hit['tokens_in'], hit['tokens_out'], True
    else:
        for attempt in range(retries + 1):
            try:
                text, t_in, t_out = _chat(name, model, prompt)
                break
            except RateLimited:
                raise
            except LLMError as e:
                if attempt == retries or not e.transient:
                    raise
                time.sleep(3 * 2 ** attempt)  # 3, 6, 12, 24 s: rides out short network drops
        cached = False
        _cache_put(key, {'model': model, 'text': text, 'tokens_in': t_in, 'tokens_out': t_out})
    results = parse_results(text, len(items))
    for r in results:
        r['ev'] = f'{model.split("/")[-1]}: {r["ev"]}'
    return results, {'model': model, 'tokens_in': t_in, 'tokens_out': t_out, 'cost': cost_of(tier, t_in, t_out, name), 'cached': cached}


def checkers(use_llm):
    """Rule-based checkers for the per-criterion path. Returns (tier1, tier2, mode label)."""
    return rule_tier1, rule_tier2, 'rule-based'
