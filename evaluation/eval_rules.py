"""RagSale's rule checks for the agent evaluation: plain Python, no model.

Ragas has no built-in metric for these, so evaluation/ragas_score.py wraps each one as a
Ragas custom metric (`discrete_metric`). They live here, free of Ragas and RagSale imports,
so the unit tests can check them in RagSale's own environment.

Every check takes (case, result, catalog) and returns (verdict, reason):
verdict True = pass, False = fail, None = not checked for this case.
"""
import re
import unicodedata

EXPECTED_INTENT = {'discovery': {'discovery'}, 'scoped': {'scoped_question'},
                   'not_found': {'scoped_question'}, 'ambiguous': {'ambiguous_question'},
                   'comparison': {'comparison'}, 'report': {'report'}, 'ranking': {'ranking'}}


def normalize(text):
    text = unicodedata.normalize('NFKC', text or '').casefold()
    return re.sub(r'[\s,]+', '', text)


def has_any(text, alternatives):
    body = normalize(text)
    return any(normalize(a) in body for a in alternatives)


def _names_in(text, catalog):
    body = normalize(text)
    found = []
    for name in sorted(catalog, key=len, reverse=True):
        key = normalize(name)
        if key in body and not any(key in normalize(f) for f in found):
            found.append(name)
    return found


def listed_projects(answer, catalog):
    """Catalog names written in the answer text; longer names win over contained ones. A list answer
    ("- Name [12] — “quote”") is read line by line, from the name before the citation: the project
    named only "Report" sits inside "Test Report Magnetic tube-di soric" and was never counted
    (D11, 2026-11-24), and a quote's words are not a listed project."""
    heads = [re.split(r'\s+(?:\[\d|—)', line.strip()[2:], maxsplit=1)[0]
             for line in answer.splitlines() if line.strip().startswith('- ')]
    if not heads:
        return set(_names_in(answer, catalog))
    return {name for head in heads for name in _names_in(head, catalog)[:1]}


def answer_text(result):
    return result.get('answer', '') if isinstance(result, dict) else ''


# Lines RagSale's Python adds under an answer about the search itself ("searched 32/32 projects",
# "3 claims were dropped", "reference documents were not included"). No cited page can support
# them, so an AI judge would count them as unsupported statements (Ragas faithfulness 0.11 for a
# correct one-project answer, 2026-11-13).
SEARCH_NOTE = re.compile(
    r'^\s*_?(ค้นหาแล้ว|ยังไม่ได้ตรวจ|ตัดออก|มีข้อความที่ค้นพบแต่|การค้นหาบางส่วนล้มเหลว|ไม่ได้รวมเอกสารอ้างอิง'
    r'|ตรวจข้อความตรงตัว|Python อ่านค่า|ค่าแต่ละช่องมาจาก|ข้อความบางส่วนยาวเกิน'
    r'|Search coverage:|Some retrieved evidence|Part of the search failed|Some searches failed'
    r'|Exact text check|Values read by Python|Each value comes only from'
    r'|\d+ (projects with excerpts were not reviewed|reference documents)'
    r'|\d+ \w+ (were|was) (dropped|removed))')


def answer_for_judge(answer):
    """The answer without RagSale's search notes: what an AI judge should read."""
    kept = [line for line in (answer or '').splitlines() if not SEARCH_NOTE.match(line)]
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(kept)).strip()


def error(result):
    return result.get('error') if isinstance(result, dict) else str(result)


def cited_pages(result):
    """Distinct (project, page) pairs the answer cites."""
    sources = result.get('sources', []) if isinstance(result, dict) else []
    return {(s['metadata'].get('project_name'), s['metadata'].get('page')) for s in sources}


def intent(case, result):
    if not isinstance(result, dict):
        return None
    found = (result.get('agent_coverage') or {}).get('intent')
    if result.get('type') == 'clarification' and found is None:
        found = 'ambiguous_question' if case['kind'] == 'ambiguous' else 'clarification'
    return found


def allowed_projects(case):
    return set(case.get('projects', [])) | set(case.get('expected_projects', [])) | set(case.get('acceptable_projects', []))


def page_counts(case, result):
    """Cited pages against the case's evidence pages, per distinct page: expected pages cited (tp),
    extra pages (fp), missed pages (fn). None when the case lists no evidence pages."""
    evidence = {(p, page) for p, page in case.get('evidence') or []}
    if not evidence:
        return None
    cited = cited_pages(result)
    found = cited & evidence
    return {'tp': len(found), 'fp': len(cited - evidence), 'fn': len(evidence - found)}


def discovery_lists(case, result, catalog):
    """Projects an answer lists, with recall and precision against the case. Projects named under
    "Stated values that do not meet it" were excluded by Python, so they do not count as listed."""
    # The project list ends where Python's number note, the "also mention" part (not confirmed) or the
    # reference-document part ("not customer projects") begins.
    listed = listed_projects(re.split(r'\n\n(?:Python (?:compared|เปรียบเทียบ)|Also in reference documents|พบในเอกสารอ้างอิงด้วย|Also mention |มีคำว่า .{1,80} ในเอกสาร แต่ไม่ได้ยืนยัน)',
                                      answer_text(result))[0], catalog)
    expected, acceptable = set(case['expected_projects']), set(case.get('acceptable_projects', []))
    return {'listed': sorted(listed), 'recall': len(listed & expected) / len(expected),
            'precision': len(listed & (expected | acceptable)) / len(listed) if listed else None}


# --- The checks -----------------------------------------------------------------------------

def no_error(case, result, catalog):
    problem = error(result)
    return (False, problem) if problem else (True, 'answered without an error')


def routing(case, result, catalog):
    found = intent(case, result)
    ok = found in EXPECTED_INTENT[case['kind']]
    return ok, f"route {found or 'none'}" + ('' if ok else f", expected {' or '.join(sorted(EXPECTED_INTENT[case['kind']]))}")


def project_list(case, result, catalog):
    if case['kind'] != 'discovery':
        return None, 'not a "which projects" question'
    found = discovery_lists(case, result, catalog)
    listed = set(found['listed'])
    missed = sorted(set(case['expected_projects']) - listed)
    wrong = sorted(listed - set(case['expected_projects']) - set(case.get('acceptable_projects', [])))
    reason = 'listed: ' + (', '.join(found['listed']) or 'none')
    if missed:
        reason += '; missed: ' + ', '.join(missed)
    if wrong:
        reason += '; not expected: ' + ', '.join(wrong)
    return not missed and not wrong, reason


def required_facts(case, result, catalog):
    if case['kind'] not in ('scoped', 'comparison', 'ranking'):
        return None, 'no required facts for this kind'
    missing = [group[0] for group in case.get('must_contain', []) if not has_any(answer_text(result), group)]
    if isinstance(result, dict) and result.get('type') != 'answer':
        return False, f"reply type {result.get('type')}, not an answer"
    return not missing, ('missing: ' + ', '.join(missing)) if missing else 'all required facts present'


def forbidden_text(case, result, catalog):
    if not case.get('must_not_contain'):
        return None, 'nothing forbidden'
    bad = [b for b in case['must_not_contain'] if has_any(answer_text(result), [b])]
    return not bad, ('contains: ' + ', '.join(bad)) if bad else 'no forbidden text'


def report_facts(case, result, catalog):
    if case['kind'] != 'report':
        return None, 'not a report'
    hits = [group[0] for group in case['facts'] if has_any(answer_text(result), group)]
    return len(hits) >= case['min_facts'], f"{len(hits)} of {case['min_facts']} needed facts: " + ', '.join(hits)


def not_stated(case, result, catalog):
    """A question the documents cannot answer: PASS only when RagSale says so or asks back.

    Until 2026-11-16 an answer that cited only the asked project also passed. That let through
    answers that never told the user the fact is missing: asked ACME's price, both models listed
    "Price (Include Mechanical Structure)", the warranty and the lead time (H10); asked for a GPU,
    qwen3:8b listed the cameras (N2). The AI judge scored those 0.
    """
    if case['kind'] != 'not_found':
        return None, 'not a "not stated" question'
    result = result if isinstance(result, dict) else {}
    if result.get('insufficient_evidence'):
        return True, 'said the documents do not state it'
    if result.get('type') == 'clarification':
        return True, 'asked a question back'
    outside = sorted({p for p, _ in cited_pages(result)} - allowed_projects(case))
    if outside:
        return False, 'answered from other projects: ' + ', '.join(outside)
    return False, 'answered instead of saying it is not stated'


def asks_back(case, result, catalog):
    if case['kind'] != 'ambiguous':
        return None, 'not a vague question'
    kind = result.get('type') if isinstance(result, dict) else 'error'
    return kind == 'clarification', 'asked which project' if kind == 'clarification' else f'answered ({kind}) instead of asking'


def citations_in_scope(case, result, catalog):
    projects = {p for p, _ in cited_pages(result)}
    allowed = allowed_projects(case)
    if not projects or not allowed:
        return None, 'no citations or no expected projects'
    outside = sorted(projects - allowed)
    return not outside, ('also cited: ' + ', '.join(outside)) if outside else 'cited only expected projects'


def evidence_cited(case, result, catalog):
    counts = page_counts(case, result)
    if counts is None:
        return None, 'no evidence pages listed'
    return counts['tp'] > 0, f"{counts['tp']}/{counts['tp'] + counts['fn']} expected pages cited, {counts['fp']} extra"


RULES = {'no_error': no_error, 'routing': routing, 'project_list': project_list, 'required_facts': required_facts,
         'forbidden_text': forbidden_text, 'report_facts': report_facts, 'not_stated': not_stated,
         'asks_back': asks_back, 'citations_in_scope': citations_in_scope, 'evidence_cited': evidence_cited}

# The rules that decide PASS for each kind of case (unchanged from the former agent_eval.py).
# Routing, citations and evidence pages are reported but do not decide PASS.
PASS_RULES = {'discovery': ['no_error', 'project_list'],
              'scoped': ['no_error', 'required_facts', 'forbidden_text'],
              'comparison': ['no_error', 'required_facts', 'forbidden_text'],
              'ranking': ['no_error', 'required_facts', 'forbidden_text'],
              'report': ['no_error', 'report_facts', 'forbidden_text'],
              'not_found': ['no_error', 'not_stated', 'forbidden_text'],
              'ambiguous': ['no_error', 'asks_back', 'forbidden_text']}


def passed(case, verdicts):
    """PASS when every deciding rule for the case's kind passed (a rule not checked counts as passed)."""
    return all(verdicts.get(name) is not False for name in PASS_RULES[case['kind']])
