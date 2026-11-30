"""Resolve full names or distinctive multiword portions of project/file names."""

import re
from pathlib import PurePath

from .clarification import GENERIC_WORDS, words


COMMON_COVER_PROJECTS = 3  # A word on this many projects' covers does not identify one.
NAME_WORD_PROJECTS = 6  # A name word shared by more files than this names a topic, not a product.
# A phrase from a file name that the pages of this many OTHER projects also hold is a topic, not a name:
# "deep learning" is in five file names (three Open eVision manuals among them) and on the pages of ten other
# projects. Taken as a name, "โปรเจคที่ใช้ deep learning" was answered from the manuals (👎 #27, 2026-11-26).
TOPIC_PROJECTS = 2
# A mention in a comparison or exclusion is not a single-project selection.
SCOPE_MODIFIERS = {'compare', 'comparison', 'versus', 'vs', 'difference',
                   'differences', 'both', 'all', 'other', 'another', 'except',
                   'excluding', 'exclude', 'not', 'rather', 'instead'}
# Kinds of document, not names: "datasheet" is on no project's pages but names no product.
DOCUMENT_KIND_WORDS = {'manual', 'manuals', 'datasheet', 'datasheets', 'brochure', 'brochures', 'catalog',
                       'catalogue', 'guide', 'guides', 'tutorial', 'tutorials', 'handbook', 'notes', 'release',
                       'document', 'documents', 'documentation', 'reference', 'instruction', 'technical',
                       'series', 'chapter', 'concept', 'design', 'project', 'projects', 'system', 'systems'}


def cover_aliases(projects):
    """{project_id: [cover names]}: each cover title without words found on the covers of
    several projects ("Vision System check Brass Rod" -> "brass rod"), so "vision
    system" names no project. Titles left with fewer than two words are not used."""
    titles = {p['project_id']: [words(d['cover_title']) for d in p['documents'] if d.get('cover_title')]
              for p in projects}
    seen = {}
    for project_id, project_titles in titles.items():
        for word in {w for title in project_titles for w in title}:
            seen[word] = seen.get(word, 0) + 1
    common = {w for w, count in seen.items() if count >= COMMON_COVER_PROJECTS}
    aliases = {}
    for project_id, project_titles in titles.items():
        kept = [[w for w in title if w not in common] for title in project_titles]
        aliases[project_id] = [' '.join(title) for title in kept if len(title) >= 2]
    return aliases


def project_aliases(project, covers=None):
    """Names a project can be called by: its name, its file names and, given cover_aliases()
    output, its cover names ("collect data from temperature controller and logging" for
    "Concept Design- PQR-Deltaco check measure scope.pdf")."""
    aliases = [project['project_name'], *(PurePath(doc['filename']).stem for doc in project['documents'])]
    return aliases + (covers or {}).get(project['project_id'], [])


def _capital_names(projects):
    """{word: project ids}: words of 4+ letters written in capitals in project or file names
    ("ORION", "ELECTRIC", "ACME"), proper names rather than ordinary words like "camera".
    3-letter words are left out: "QVX" is also the company's own name on every report."""
    found = {}
    for project in projects:
        for alias in project_aliases(project):
            for word in re.findall(r'(?<![A-Za-z])[A-Z][A-Z0-9]{3,}(?![a-z])', alias):
                word = word.casefold()
                if word not in GENERIC_WORDS and not word.isdigit():
                    found.setdefault(word, set()).add(project['project_id'])
    return found


def named_projects(question, projects, covers=True, single_word=False, mentioned_in=None):
    """Projects the question names. With mentioned_in(phrase, projects) (find_text), a match made only of
    a part of a name ("deep learning") is dropped when other projects' pages hold that part too."""
    query = words(question)
    # Leave comparisons and exclusions to the existing evidence-based scope assessment.
    if SCOPE_MODIFIERS.intersection(query):
        return []
    padded_query = ' ' + ' '.join(query) + ' '
    cover_names = cover_aliases(projects) if covers else {}
    matches = []
    shortened_matches = []
    parts = {}  # project_id -> the name parts the question holds (for the topic check)
    generic = GENERIC_WORDS | {'project', 'scope', 'work', 'summary'}
    for project in projects:
        shortened = False
        for alias in project_aliases(project, cover_names):
            tokens = words(alias)
            # A title like "Report" is too generic to establish the user's scope.
            if not tokens or not any(token not in generic for token in tokens):
                continue
            if ' ' + ' '.join(tokens) + ' ' in padded_query:
                matches.append(project)
                break
            # "test ยา" may omit the generic word "Report" from "Test Report ยา".
            # Require an explicit document marker as well as the remaining title.
            optional = {'test', 'report', 'document', 'pdf'}
            core = [token for token in tokens if token not in optional]
            if (set(tokens).intersection(optional).intersection(query) and core
                    and any(token not in generic for token in core)
                    and ' ' + ' '.join(core) + ' ' in padded_query):
                shortened = True
                parts.setdefault(project['project_id'], set()).add(' '.join(core))
            # Require adjacent complete words, not a loose keyword overlap.
            # For example, "valve inspection" can identify "QVX Valve Inspection".
            for start in range(len(tokens) - 1):
                pair = tokens[start:start + 2]
                distinctive = any(len(token) >= 3 and not token.isdigit()
                                  and token not in generic for token in pair)
                if distinctive and ' ' + ' '.join(pair) + ' ' in padded_query:
                    shortened = True
                    parts.setdefault(project['project_id'], set()).add(' '.join(pair))
        if shortened:
            shortened_matches.append(project)
    if shortened_matches and mentioned_in is not None:
        shortened_matches = _without_topics(shortened_matches, parts, projects, mentioned_in)
    # A full name is stronger than a shared portion; duplicates remain ambiguous.
    if matches or shortened_matches or not single_word:
        return matches or shortened_matches
    # One capitalised name word that only one project has: "ขอรายละเอียด ORION หน่อย" ->
    # "ORION ELECTRIC - Welding machine monitoring - Concept Design" (2026-10-21: unresolved,
    # the agent searched every project and hit its step limit). "brass" names two projects
    # and stays unresolved.
    ids = {pid for word, owners in _capital_names(projects).items() if word in query and len(owners) == 1
           for pid in owners}
    return [p for p in projects if p['project_id'] in ids] if len(ids) == 1 else []


def _without_topics(matched, parts, projects, mentioned_in):
    """The matches that keep a name part no more than TOPIC_PROJECTS - 1 other projects' pages hold."""
    matched_ids = {p['project_id'] for p in matched}
    others = [p for p in projects if p['project_id'] not in matched_ids]
    topics = {part for ps in parts.values() for part in ps if len(mentioned_in(part, others)) >= TOPIC_PROJECTS}
    return [p for p in matched if parts.get(p['project_id'], set()) - topics]


def distinctive_name_projects(question, projects, mentioned_in):
    """Projects named by one word of their names that no other project's pages contain:
    "hitachi" -> the three Hitachi UX files (instruction manual, technical manual, brochure).

    named_projects needs two adjacent name words ("Hitachi UX") or one word in capitals that a
    single project has ("ORION"); "การเชื่อมต่อทั้งหมดของเครื่องปริ้น ink jet hitachi" and
    "hitachi" matched neither, so the agent searched the first catalog page, which held no
    Hitachi file (2026-11-16, three 👎 "หาไม่เจอ"). A word every other project's pages leave
    out ("hitachi", "cocopure") names those files; "camera" or "check" are on 20+ projects' pages.
    mentioned_in(word, projects) returns the projects whose stored pages contain the word."""
    query = set(words(question))
    if SCOPE_MODIFIERS & query:
        return []
    owners = {}
    for project in projects:
        for alias in project_aliases(project):
            for word in words(alias):
                if (word in query and len(word) >= 4 and word.isalpha() and word not in GENERIC_WORDS
                        and word not in DOCUMENT_KIND_WORDS):
                    owners.setdefault(word, set()).add(project['project_id'])
    found = set()
    for word, ids in owners.items():
        others = [p for p in projects if p['project_id'] not in ids]
        if len(ids) <= NAME_WORD_PROJECTS and not mentioned_in(word, others):
            found |= ids
    return [p for p in projects if p['project_id'] in found] if len(found) <= NAME_WORD_PROJECTS else []


# Words that may stand around a name without asking anything: "the ACME project", "โปรเจค ACME".
NAME_FILLER = DOCUMENT_KIND_WORDS | {'the', 'a', 'an', 'of', 'about', 'โครงการ', 'โปรเจค', 'โปรเจ็ค',
                                     'โปรเจ็กต์', 'งาน', 'เอกสาร', 'ไฟล์', 'file'}
# Words that ask for something even when a file name contains them: "Report valve",
# "report decal" (Test Report Decal) want a report, not a question back.
ASKING_WORDS = {'report', 'reports', 'summary', 'summarize', 'summarise', 'result', 'results', 'overview',
                'สรุป', 'รายงาน', 'ผล'}


def only_names(question, projects):
    """True when the question is nothing but these projects' names ("hitachi", "Hitachi UX",
    "โปรเจค ACME"): it names what to look at and asks nothing about it."""
    tokens = words(question)
    names = {w for project in projects for alias in project_aliases(project, cover_aliases(projects))
             for w in words(alias)}
    if not tokens or ASKING_WORDS & set(tokens):
        return False
    return any(t in names for t in tokens) and all(t in names or t in NAME_FILLER for t in tokens)


def shared_name(projects, fallback):
    """What to call these files in a reply: their common leading words ("Hitachi UX" for
    Hitachi_UX_Instruction_Manual, Hitachi_UX_Technical_Manual, ...), else `fallback`."""
    if len(projects) == 1:
        return projects[0]['project_name']
    split = [re.split(r'[\s_]+', p['project_name'].strip()) for p in projects]
    common = []
    for parts in zip(*split):
        if len({part.casefold() for part in parts}) != 1:
            break
        common.append(parts[0])
    return ' '.join(common) or fallback
