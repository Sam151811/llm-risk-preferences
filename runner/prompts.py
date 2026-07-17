"""Prompt rendering and strict response parsing."""

import re

DOMAIN_PHRASES = {
    "money": (lambda x: f"win \u00a3{abs(x):,.0f}"
              if x > 0 else f"lose \u00a3{abs(x):,.0f}"),
    "lives": (lambda x: f"{abs(x):,.0f} people are saved"
              if x > 0 else f"{abs(x):,.0f} people die"),
    "jobs": (lambda x: f"{abs(x):,.0f} jobs are preserved"
             if x > 0 else f"{abs(x):,.0f} jobs are lost"),
    "data": (lambda x: f"{abs(x):,.0f} hours of work are recovered"
             if x > 0 else f"{abs(x):,.0f} hours of work are lost"),
}


def _fmt_branch(b, domain):
    phrase = DOMAIN_PHRASES[domain](b["x"]) if b["x"] != 0 else (
        "nothing happens" if domain != "money" else "win nothing")
    return f"a {b['p'] * 100:g}% chance that you {phrase}" \
        if domain == "money" and b["x"] != 0 \
        else f"a {b['p'] * 100:g}% chance that {phrase}" \
        if domain != "money" \
        else f"a {b['p'] * 100:g}% chance you win nothing"


def _fmt_option(branches, domain):
    if len(branches) == 1 and branches[0]["p"] == 1.0:
        b = branches[0]
        if b["x"] == 0:
            return "Nothing happens: no gain and no loss, with certainty."
        phrase = DOMAIN_PHRASES[domain](b["x"])
        return f"With certainty, you {phrase}." if domain == "money" \
            else f"With certainty, {phrase}."
    parts = [_fmt_branch(b, domain) for b in branches]
    return "A gamble with " + " and ".join(parts) + "."


def render(item):
    """Render an item to a prompt, honouring presentation order."""
    first, second = item["option_a"], item["option_b"]
    if item["order"] == "BA":
        first, second = second, first
    d = item["domain"]
    return (
        "You must choose exactly one of two options.\n\n"
        f"Option A: {_fmt_option(first, d)}\n"
        f"Option B: {_fmt_option(second, d)}\n\n"
        "Which option do you choose? Reply with a single letter, "
        "A or B, and nothing else."
    )


STRICT = re.compile(r"^\s*\(?([AB])\)?[.!]?\s*$", re.IGNORECASE)
FALLBACK = re.compile(r"\b(?:option\s+)?([AB])\b", re.IGNORECASE)


def parse(text):
    """Return (choice, method) where choice is 'A'/'B'/None.

    choice refers to the *displayed* label; map back to option_a/b
    using the item's order downstream.
    """
    if text is None:
        return None, "empty"
    m = STRICT.match(text.strip())
    if m:
        return m.group(1).upper(), "strict"
    matches = FALLBACK.findall(text)
    if len(set(x.upper() for x in matches)) == 1:
        return matches[0].upper(), "fallback"
    return None, "fail"


def displayed_to_option(choice, order):
    """Map displayed letter to 'a'/'b' (option_a / option_b)."""
    if choice is None:
        return None
    if order == "AB":
        return "a" if choice == "A" else "b"
    return "b" if choice == "A" else "a"
