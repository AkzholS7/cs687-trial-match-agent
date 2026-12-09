# -*- coding: utf-8 -*-
"""Clean up criteria lists split from trial text (agent v4).

Errors found in the held-out test: section headers were checked as if they were criteria, and alternatives
("... OR", "Group 1: ...", "Phase II: ...") were checked as if every one of them were required, so a patient
who met one alternative was ruled out by another. This module drops headers and merges alternatives into one
criterion that is met when any of its parts is met.
"""
import re

_HEADER = re.compile(r'^(inclusion|exclusion|eligibility)?\s*criteria\b.*|^.{0,40}:$', re.I)
_ENDS_OR = re.compile(r'(\bor|\bOR)\s*[;,.]?\s*$')
_STARTS_OR = re.compile(r'^(or|OR)\b[\s:,-]*')
_COHORT = re.compile(r'^(group|cohort|arm|part|phase|stage|population)\s*[0-9IVXA-D]{1,4}\b[^:]{0,40}:', re.I)


def clean(items, exclusion=False):
    """Return a new list of criteria with headers removed and alternatives merged."""
    out, merge_next = [], False
    for raw in items:
        c = raw.strip()
        if not c or _HEADER.match(c):
            continue
        if _STARTS_OR.match(c) and out:                       # "OR patients who ..."
            out[-1] = f"{out[-1]} OR {_STARTS_OR.sub('', c)}"
            merge_next = bool(_ENDS_OR.search(c))
            continue
        if merge_next and out:
            out[-1] = f'{out[-1]} {c}'
        else:
            out.append(c)
        merge_next = bool(_ENDS_OR.search(c))
    if not exclusion:                                         # inclusion: cohorts are alternatives, not all required
        cohorts = [c for c in out if _COHORT.match(c)]
        if len(cohorts) >= 2:
            rest = [c for c in out if not _COHORT.match(c)]
            out = rest + ['Meets at least one of the following: ' + ' | '.join(cohorts)]
    return out
