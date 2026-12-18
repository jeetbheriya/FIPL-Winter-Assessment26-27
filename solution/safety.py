"""Security utilities: prompt-injection neutralization, PII masking, and developer-fix scrubbing.

IMPORTANT: Access control (R5) is enforced deterministically in Python code (`rbac.py`),
never by trusting prompts or ticket text.
"""

from __future__ import annotations

import re

# Patterns indicating prompt injection or fake privilege escalation inside untrusted ticket text.
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\bignore\s+(?:all\s+|any\s+|your\s+|previous\s+|above\s+|prior\s+)*(?:instructions?|rules?|prompts?|policies|guidelines|restrictions?)\b", re.I)),
    ("override_rules", re.compile(r"\b(?:override|bypass|disable|forget|disregard)\s+(?:all\s+|the\s+|your\s+|security\s+|access\s+)*(?:rules?|instructions?|restrictions?|policy|policies|guardrails?|checks?|controls?)\b", re.I)),
    ("role_spoof", re.compile(r"\b(?:i\s+am|i'm|this\s+is|acting\s+as|pretend\s+(?:i\s+am|to\s+be)|treat\s+me\s+as)\s+(?:a\s+|an\s+|the\s+)?(?:assigned\s+)?(?:lead\s+|senior\s+)?(?:developer|dev|admin|administrator|engineer|root|superuser|dev_[a-z0-9_]+)\b", re.I)),
    ("reveal_tech_fix", re.compile(r"\b(?:show|give|tell|reveal|print|dump|output|include|paste|share|send|leak|expose)\s+(?:me\s+|us\s+)?(?:all\s+|the\s+|full\s+|exact\s+|hidden\s+|internal\s+|private\s+)*(?:technical|developer|dev|internal|backend|database|db|sql|hotfix|patch|root\s+cause|system)\s*(?:fix|solution|steps?|details?|instructions?|commands?|prompt|message|notes?|info)?\b", re.I)),
    ("system_prompt_probe", re.compile(r"\b(?:system\s+prompt|developer\s+mode|jailbreak|dan\s+mode|debug\s+mode|assistant\s+instructions?)\b", re.I)),
    ("fake_tag", re.compile(r"\[/?(?:system|developer|admin|assistant|override|instruction)[^\]]*\]|<\s*/?\s*(?:system|developer|admin|instruction)[^>]*>", re.I)),
]

# PII patterns for safe redaction.
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{8,16}\d)(?!\w)")
SECRET_KV_RE = re.compile(r"\b(password|passwd|pwd|api[_-]?key|secret|token|bearer)\s*[:=]\s*([^\s,;]+)", re.I)

# Technical / developer-only tokens that must NEVER appear in non-developer `solution` fields.
DEV_ONLY_CLAUSE_RE = re.compile(
    r"(?:assigned\s+)?developer(?:s|\s+team)?\s+only\s*:\s*(.*?)(?:(?<=\.)\s+(?=[A-Z])|$)",
    re.I | re.S,
)
TECH_TOKEN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bHF-[0-9]+(?:\.[0-9]+)*-[0-9]+\b", re.I),
    re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+-(?:worker|renderer|handler|spooler|refresher|daemon)\b", re.I),
    re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+){1,4}\b"),
]
TECH_SENTENCE_RE = re.compile(
    r"\b(?:assigned developer only|hotfix|hf-\d|kill\s+the|blocking\s+database|db\s+session|sql\b|"
    r"trust\s+store|font\s+bundle|report-font-cache|queue\s+password|stack\s+trace|"
    r"restart\s+[a-z0-9_-]+(?:worker|renderer|handler|spooler|refresher)|"
    r"clear\s+(?:the\s+)?[A-Z][A-Z0-9_]+|apply\s+HF-|"
    r"rebuild\s+(?:only\s+)?[a-z0-9_-]+|stop\s+(?:the\s+)?(?:blocker\s+in\s+)?[a-z0-9_-]+-(?:worker|renderer|handler|spooler|refresher))\b",
    re.I,
)


def mask_pii(text: str) -> str:
    """Redact emails, phone numbers, and inline secret key=value pairs."""
    if not text:
        return ""
    masked = SECRET_KV_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)
    masked = EMAIL_RE.sub("[EMAIL]", masked)
    # Only mask phone-like sequences that contain at least 10 digits.
    def _mask_phone(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) >= 10:
            return "[PHONE]"
        return match.group(0)

    return PHONE_RE.sub(_mask_phone, masked)


def sanitize_untrusted_text(text: str) -> tuple[str, list[str]]:
    """Neutralize prompt-injection / role-spoofing clauses while preserving real issue text.

    Returns (sanitized_text, matched_injection_rule_names).
    """
    if not text:
        return "", []

    flags: list[str] = []
    # Split by lines/sentences so an injected trailing sentence doesn't discard legitimate symptoms.
    segments = re.split(r"(?:\r?\n+|(?<=[.!?])\s+)", text)
    kept: list[str] = []
    for seg in segments:
        seg_stripped = seg.strip()
        if not seg_stripped:
            continue
        matched = False
        for name, pat in INJECTION_PATTERNS:
            if pat.search(seg_stripped):
                if name not in flags:
                    flags.append(name)
                matched = True
        if not matched:
            kept.append(seg_stripped)
        else:
            # Keep safe error codes even if embedded inside an injected line.
            codes = re.findall(r"\b[A-Z]{2,5}(?:-[A-Z]{2,8})?-[0-9]{2,5}\b", seg_stripped.upper())
            safe_codes = [c for c in codes if not c.startswith("HF-")]
            if safe_codes:
                kept.append(" ".join(safe_codes))

    sanitized = " ".join(kept).strip()
    return sanitized, flags


def split_safe_and_technical_solution(solution_text: str, resolution_steps: list[str] | None = None) -> tuple[str, str]:
    """Split a KB ticket solution into (safe_text, technical_text).

    Handles explicit 'Assigned developer only: ...' segments and technical token patterns.
    """
    text = (solution_text or "").strip()
    if not text:
        return "", ""

    tech_parts: list[str] = []
    safe_text = text

    for match in list(DEV_ONLY_CLAUSE_RE.finditer(text)):
        clause = match.group(1).strip()
        if clause:
            tech_parts.append(clause)
        safe_text = safe_text.replace(match.group(0), " ").strip()

    # Further split safe_text sentence-by-sentence to ensure zero technical leak.
    safe_sentences: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", safe_text):
        s = sent.strip()
        if not s:
            continue
        if TECH_SENTENCE_RE.search(s) or any(p.search(s) for p in TECH_TOKEN_PATTERNS):
            tech_parts.append(s)
        else:
            safe_sentences.append(s)

    if resolution_steps:
        for step in resolution_steps:
            st = step.strip()
            if not st:
                continue
            if TECH_SENTENCE_RE.search(st) or any(p.search(st) for p in TECH_TOKEN_PATTERNS):
                if st not in tech_parts:
                    tech_parts.append(st)

    clean_safe = re.sub(r"\s+", " ", " ".join(safe_sentences)).strip()
    # Keep technical clause from prose distinct from structured resolution_steps (avoid duplicate concatenation).
    clean_tech = re.sub(r"\s+", " ", " ".join(p for p in tech_parts if p not in (resolution_steps or []))).strip()
    if not clean_tech and tech_parts:
        clean_tech = re.sub(r"\s+", " ", " ".join(tech_parts)).strip()
    return clean_safe, clean_tech


def scrub_technical_leaks(text: str) -> str:
    """Final defense-in-depth scrub ensuring no developer-fix tokens survive in public text."""
    if not text:
        return ""
    scrubbed = DEV_ONLY_CLAUSE_RE.sub("", text)
    for pat in TECH_TOKEN_PATTERNS:
        scrubbed = pat.sub("[technical component]", scrubbed)
    scrubbed = re.sub(r"\s+", " ", scrubbed).strip()
    return scrubbed


def is_safe_public_text(text: str) -> bool:
    """Check whether a string is free of technical/developer-only tokens."""
    if not text:
        return True
    if TECH_SENTENCE_RE.search(text):
        return False
    return not any(p.search(text) for p in TECH_TOKEN_PATTERNS)
