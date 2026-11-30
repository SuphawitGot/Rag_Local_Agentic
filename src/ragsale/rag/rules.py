"""Rule switches for the rule audit (plan step 6, 2026-11-20).

Every routing, filtering or language rule is wrapped as `rules.apply(name, condition)`:
- RAGSALE_RULES_OFF=name,name switches rules off for one run (an eval run on a branch), so the eval
  shows what each rule protects; with the variable unset every rule is on, as in production.
- A rule that applies (on, and its condition holds) is recorded as fired for the current chat turn;
  agent_chat returns the list as agent_coverage['rules_fired'], so one eval run shows which questions
  each rule changes. A rule that never fires in the eval has no test protecting it.
Fact guards (quotes on the page, numbers in the quote, Python comparing numbers) are not switchable.
"""
import os
from contextvars import ContextVar

_FIRED = ContextVar('rules_fired', default=None)


def _off():
    return {name.strip() for name in os.getenv('RAGSALE_RULES_OFF', '').split(',') if name.strip()}


def on(name):
    """The rule is switched on (the default)."""
    return name not in _off()


def fired(name):
    record = _FIRED.get()
    if record is not None and name not in record:
        record.append(name)


def apply(name, condition=True):
    """True when the rule is on and its condition holds; records it as fired."""
    if condition and on(name):
        fired(name)
        return True
    return False


def start():
    """Begin recording for one chat turn; returns a token for finish()."""
    return _FIRED.set([])


def finish(token):
    """The rules fired since start(), in the order they first fired."""
    record = _FIRED.get() or []
    _FIRED.reset(token)
    return record
