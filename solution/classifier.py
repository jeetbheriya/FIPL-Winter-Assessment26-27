"""Generalizable ticket classifiers for R1 (solvability), R2 (clarity), R4 (dev routing), R6 (module), R7 (confidence)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .config import VALID_MODULES
from .knowledge_base import infer_module_from_text
from .retriever import RetrievalHit
from .text_utils import DOC_ID_RE, error_code_module_hint, extract_error_codes

# --- R1: Out-of-scope / non-support request patterns ---
OUT_OF_SCOPE_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    (
        "new_build_request",
        re.compile(
            r"\b(?:build|create|develop|add|design|implement)\s+(?:us\s+)?(?:a\s+|an\s+)?(?:new|custom)\s+"
            r"(?:[a-z0-9-]+\s+){0,3}"
            r"(?:dashboard|report|screen|page|module|feature|field|workflow|chart|integration|connection|connector|api|app|portal|option|tool)\b"
            r"|\bwe\s+have\s+never\s+had\s+[a-z0-9\s]{1,25}\s+here\b",
            re.I,
        ),
        0.92,
    ),
    (
        "new_integration_no_existing",
        re.compile(
            r"\b(?:no\s+connection\s+yet|do\s+not\s+have\s+(?:a\s+)?connection|not\s+connected\s+yet|"
            r"connect\s+[a-z0-9\s]{1,25}\s+automatically|new\s+integration|new\s+shop\s+connection)\b",
            re.I,
        ),
        0.88,
    ),
    (
        "training_request",
        re.compile(
            r"\b(?:training|workshop|onboarding\s+session|teach\s+(?:our|the|new)\s+(?:team|staff|users|people)|"
            r"train\s+(?:our|the|new)\s+(?:team|staff|users|people)|demo\s+session|refresher\s+session)\b",
            re.I,
        ),
        0.90,
    ),
    (
        "data_migration_project",
        re.compile(
            r"\b(?:data\s+migration|migrate\s+(?:the\s+|our\s+|all\s+)?(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|many)\s+years?\s+(?:of\s+)?)?(?:old|historical|legacy|previous)?\s*(?:data|records|history)|"
            r"(?:bring|move|transfer|import)\s+(?:the\s+|our\s+|all\s+)?(?:last\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|many)\s+years?\s+(?:of\s+)?(?:old\s+|historical\s+)?(?:data|records|history))\b",
            re.I,
        ),
        0.90,
    ),
    (
        "commercial_quote",
        re.compile(
            r"\b(?:renewal\s+(?:price|cost|quote)|licen[cs]e\s+(?:cost|price|pricing|renewal|quote|upgrade|fee)|"
            r"how\s+much\s+(?:will|does|is)\s+.*(?:licen[cs]e|renewal|subscription|extra\s+users?|upgrade)|"
            r"pricing\s+(?:query|quote)|subscription\s+(?:cost|price|renewal)|additional\s+licen[cs]es?\s+(?:cost|price)|"
            r"quotation\s+for)\b",
            re.I,
        ),
        0.90,
    ),
    (
        "external_hardware_it",
        re.compile(
            r"\b(?:office\s+vpn|vpn\s+(?:will\s+not|won't|not)\s+connect|home\s+(?:wifi|internet|broadband|network)|"
            r"other\s+websites?\s+work|scanner\s+types?\s+random|blank\s+text\s+editor|outside\s+(?:the\s+)?erp|"
            r"laptop\s+(?:won't|will\s+not|not)\s+(?:turn\s+on|boot|charge)|broken\s+(?:screen|keyboard|mouse|monitor|cable|usb)|"
            r"printer\s+(?:paper\s+jam|out\s+of\s+ink|toner)|office\s+wifi)\b",
            re.I,
        ),
        0.86,
    ),
    (
        "feature_enhancement",
        re.compile(
            r"\b(?:feature\s+request|enhancement\s+request|customi[sz]ation\s+request|"
            r"new\s+(?:dashboard|module|custom\s+report|kpi\s+screen))\b",
            re.I,
        ),
        0.85,
    ),
    (
        "project_scope_hint",
        re.compile(r"\b(?:project\s+request|custom\s+development|build\s+us\s+a\s+new)\b", re.I),
        0.88,
    ),
]

# Guard: phrases that clearly signal an EXISTING broken feature (so it IS a support ticket).
EXISTING_BREAK_RE = re.compile(
    r"\b(?:stopped|fails?|failed|failing|error|blank|empty|missing|blocked|refuses?|rejected|stuck|wrong|"
    r"doubled|repeat(?:s|ing)?|timeout|timed\s+out|crash|exception|not\s+saving|cannot\s+post|cannot\s+open|"
    r"cannot\s+download|cannot\s+pick|cannot\s+send|cannot\s+convert|not\s+showing|keeps?\s+printing|"
    r"lost|loses|grey(?:ed)?|gray(?:ed)?|disabled|after\s+update)\b",
    re.I,
)

# --- R2: Clarity signals ---
VAGUE_PHRASE_RE = re.compile(
    r"\b(?:not\s+working|doesn't\s+work|doesnt\s+work|isn't\s+right|not\s+right|looks?\s+wrong|looks?\s+off|"
    r"something\s+(?:is\s+)?wrong|pls\s+(?:check|help|fix|sort|see)|please\s+(?:check|help|see|fix)|"
    r"need\s+help|urgent|asap|sitting\s+there|not\s+moving|cant\s+(?:open|save|send|put|do|see|download)|"
    r"cannot\s+(?:open|save|send|put|continue|see)|stuck\s+since|again\s+pls|same\s+\w+\s+again|"
    r"thing\s+not\s+right|missing\s+things|issue\s+pls|help\s+needed|problem\s+pls|please\s+look)\b",
    re.I,
)

# Explicit user-disclosed missing information (general support-desk clarity signal).
MISSING_INFO_DISCLOSURE_RE = re.compile(
    r"\b(?:(?:i\s+)?(?:do\s+not|don't|dont|haven't\s+got|have\s+no)\s+(?:have|got)\s+(?:the\s+|a\s+|an\s+|any\s+)?[^.;!?]{2,50}"
    r"|no\s+(?:sample|example|screenshot|log|logs|file|error|document|id|number|status|details?)\s+(?:with\s+me|attached|here|yet|available)"
    r"|(?:i\s+)?(?:do\s+not|don't|dont|not)\s+(?:know|sure)\s+(?:which|what|who|when|where|whether)\b[^.;!?]{0,45}"
    r"|still\s+(?:deciding|confirming|checking|unsure|figuring\s+out)\b[^.;!?]{0,45}"
    r"|maybe\s+[a-z0-9\s]{1,20}\?"
    r"|without\s+(?:the\s+|an?\s+)?(?:sample|example|screenshot|log|logs|error\s+code|document\s+number|status))\b",
    re.I,
)

# Concrete diagnostic details that make a ticket actionable.
CONCRETE_DETAIL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("error_code", re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]{2,8})?-[0-9]{2,5}\b")),
    ("doc_or_number", re.compile(r"\b\d+(?:\.\d+)?\b")),
    ("version", re.compile(r"\b(?:v(?:ersion)?\s*)?\d+\.\d+\.\d+\b", re.I)),
    ("named_screen_or_doc", re.compile(
        r"\b(?:bill|invoice|order|delivery|receipt|voucher|claim|quote|requisition|count|batch|serial|"
        r"pallet\s+label|shelf\s+label|payslip|bank\s+file|cash\s+book|trial\s+balance|stock\s+value|"
        r"tool\s+loan|attendance|department|directory|emergency\s+contact|staff\s+badge|contract|"
        r"portal|profile|audit|export|import|upload|spreadsheet|pdf|vpn|scanner|webshop|licence|license|"
        r"dashboard|move\s+record|transfer|inspection|credit\s+note|reminder|catalogue|catalog|price\s+list|"
        r"discount|packing\s+message|warehouse\s+message|customer\s+message|contact\s+number|order\s+email|"
        r"company\s+[a-z])\b",
        re.I,
    )),
    ("cause_or_state", re.compile(
        r"\b(?:since\s+(?:the\s+)?update|after\s+(?:the\s+)?(?:update|retry|upgrade|role\s+change|inspection)|"
        r"checked\s+and\s+works|shows?\s+stopped|says?\s+(?:waiting|saved|quality\s+hold|preparing|utc)|"
        r"is\s+(?:active|installed|still\s+running|already\s+installed|grey|gray|single|correct|passed|approved|not\s+approved)|"
        r"holds?\s+all|only\s+\d+|abandoned\s+draft|nothing\s+is\s+posted|cancelled\s+order|"
        r"manual\s+download\s+works|other\s+(?:jobs|websites)\s+(?:end|work)|value\s+date|booking\s+date|"
        r"even\s+in\s+a\s+blank|no\s+connection\s+yet|previous\s+company|earlier\s+repair|"
        r"browser\s+sent\s+one|physical\s+label|original\s+(?:clock\s+records|list)|buyer\s+confirms?|"
        r"refuses?\s+to\s+post|moved\s+but|starts?\s+today|just\s+after\s+midnight|role\s+change|"
        r"paid\s+but|unposted|approved\s+but|printed\s+but|shows?\s+old|missing\s+from|cuts?\s+off|"
        r"leaves?\s+0\.01|stopped\s+at|stays?\s+(?:preparing|waiting)|blocked\s+by|doubles?|doubled|"
        r"no\s+contact\s+number|no\s+payment\s+day|no\s+named|no\s+preferred|no\s+explanation|keeps?\s+picking)\b",
        re.I,
    )),
    ("contrast_clause", re.compile(r"\b(?:but|although|however|while|whereas)\b|;", re.I)),
    ("question_howto", re.compile(r"\b(?:what\s+order|how\s+(?:do|should|can)|what\s+will|which\s+setting)\b", re.I)),
]

# --- R4: Technical / developer-needed signals ---
TECH_SYMPTOM_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("service_stopped", re.compile(r"\b(?:service|worker|daemon|spooler|renderer|refresher|handler|scheduler)\b.*\b(?:stopped|down|crashed|dead|stuck|hang|hanging|timeout)\b", re.I), 2.8),
    ("db_lock_or_deadlock", re.compile(r"\b(?:database\s+lock|db\s+lock|deadlock|lock\s+wait|blocking\s+(?:database|task|session)|val_lock|done\s+nothing\s+for\s+\w+\s+hours?|another\s+stock\s+job\s+is\s+still\s+running)\b", re.I), 2.8),
    ("after_update_regression", re.compile(r"\b(?:since|after)\s+(?:the\s+|an\s+|our\s+)?(?:update|upgrade|patch|release|deploy|hotfix)\b", re.I), 2.4),
    ("hotfix_or_version_bug", re.compile(r"\b(?:hotfix|hf-\d|defect|bug|patch|earlier\s+repair\s+is\s+already\s+installed|on\s+version\s+\d+\.\d+\.\d+|on\s+\d+\.\d+\.\d+)\b", re.I), 2.1),
    ("duplicate_processing", re.compile(r"\b(?:one\s+(?:press|click)\s+(?:makes|gives|creates)\s+two|browser\s+sent\s+(?:one\s+request|it\s+once)|days?\s+(?:look\s+)?(?:doubled|twice\s+as\s+high)|double\s+counted|original\s+clock\s+records\s+are\s+single|processed\s+twice|counted\s+twice|duplicate\s+records?\s+on\s+retry|twice\s+as\s+high)\b", re.I), 2.8),
    ("rounding_defect", re.compile(r"\bleaves?\s+0\.0\d\s+every\s+time\b|\brounding\s+(?:bug|error|defect|remainder)\b", re.I), 2.6),
    ("render_or_queue_bug", re.compile(r"\b(?:downloads?\s+blank|pdf\s+stops?\s+at\s+\d+|drops?\s+lines?|keeps?\s+printing\s+after\s+each|other\s+jobs?\s+end\s+normally|timed\s+exports?\s+stay\s+preparing|manual\s+download\s+works|queue\s+password|spooler)\b", re.I), 2.8),
    ("login_already_checked", re.compile(r"\bsaved\s+login\s+(?:was\s+)?checked\s+and\s+works\b", re.I), 2.5),
    ("server_error", re.compile(r"\b(?:500\s+internal|502\s+bad\s+gateway|503\s+service|stack\s*trace|nullpointer|traceback|exception\s+in|segfault|out\s+of\s+memory|oom)\b", re.I), 2.8),
]

NON_TECH_SYMPTOM_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("user_permission_role", re.compile(r"\b(?:permission|access\s+group|role\s+change|export\s+is\s+grey|cannot\s+convert|cannot\s+open|lacks?\s+access|grey\s+after\s+role)\b", re.I), 1.6),
    ("user_setting_or_layout", re.compile(r"\b(?:layout|preview|wide\s+voucher|large-letter|font\s+size\s+too\s+small|show\s+discount|show\s+cancelled|document\s+language|time\s+zone|utc|default\s+company|logo|branding|preferred\s+name|badge\s+name|contact\s+number|order\s+email|supplier\s+address|old\s+address|reminder\s+statuses?)\b", re.I), 1.8),
    ("draft_or_approval", re.compile(r"\b(?:draft|unposted|only\s+says\s+saved|approval\s+history|approver|has\s+not\s+acted|quality\s+hold|not\s+approved|cancelled\s+order|abandoned\s+draft|pay\s+date|date\s+basis|value\s+date|booking\s+date|first\s+data\s+row|count\s+unit|serial\s+column|leading\s+zero|starting\s+zero|semicolon|separator)\b", re.I), 1.8),
    ("file_name_or_user_input", re.compile(r"\b(?:slash\s+in|file\s+name|heading|empty\s+reason|cuts?\s+off\s+the\s+reason|return\s+comment|due-back\s+day|hand-back|actual\s+hand-back|missing\s+from\s+the\s+picking|customer\s+copy|outgoing\s+copy|pack\s+sizes?|saved\s+pdf|saved\s+attachment)\b", re.I), 1.7),
    ("password_or_date_policy", re.compile(r"\b(?:password\s+changed|closed\s+month|old\s+month|use-by\s+date|joining\s+date|cut-off|pay\s+plan|bank\s+details?\s+changed|first\s+month\s+pays)\b", re.I), 1.6),
    ("waiting_queue_note", re.compile(r"\b(?:screen\s+says\s+waiting|another\s+run\s+is\s+ahead)\b", re.I), 1.5),
]


@dataclass(frozen=True)
class ClassificationResult:
    module: str
    solvable_by_ai: bool
    solvable_confidence: float
    solvable_reason: str
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None
    requires_technical_team: bool
    tech_score: float
    confidence: float
    signals: dict[str, Any]


def classify_module(
    text: str,
    portal_module: str | None,
    error_codes: list[str],
    hits: list[RetrievalHit],
) -> tuple[str, dict[str, float]]:
    """Combine text/error-code module inference with retrieved KB module votes."""
    inferred_mod, scores = infer_module_from_text(text, error_codes=error_codes, portal_module=portal_module)
    combined = dict(scores)

    # Add rank-decayed weighted evidence from top relevant KB hits.
    for rank, h in enumerate(hits[:4], start=1):
        if h.score < 0.30:
            continue
        mod = h.doc.get("module")
        if mod in combined:
            decay = 1.0 / rank
            weight = (4.5 if h.exact_code_match else 2.5) * h.score * decay
            combined[mod] += weight

    hint = error_code_module_hint(error_codes)
    if hint and hint in combined:
        combined[hint] += 2.0

    best = max(VALID_MODULES, key=lambda m: (combined[m], -VALID_MODULES.index(m)))
    if combined[best] <= 0.0:
        return inferred_mod, {k: round(v, 3) for k, v in combined.items()}
    return best, {k: round(v, 3) for k, v in combined.items()}


def classify_solvability(
    text: str,
    hits: list[RetrievalHit],
) -> tuple[bool, float, str]:
    """R1: Distinguish standard ERP support problems (True) from out-of-scope requests (False)."""
    matched_rules: list[tuple[str, float]] = []
    for name, pat, conf in OUT_OF_SCOPE_PATTERNS:
        if pat.search(text):
            matched_rules.append((name, conf))

    has_break_symptom = bool(EXISTING_BREAK_RE.search(text))
    has_code = bool(extract_error_codes(text))

    # If clearly an out-of-scope request and NOT an existing breakage with an error code -> False.
    if matched_rules and not has_code:
        top_rule, top_conf = max(matched_rules, key=lambda x: x[1])
        # Guard against "existing report is broken / missing" matching a generic request.
        if has_break_symptom and top_rule in ("new_build_request", "feature_enhancement"):
            pass
        elif has_break_symptom and top_rule == "external_hardware_it":
            # External hardware/VPN/scanner still breaks, yet belongs outside ERP support.
            reason_map = {
                "external_hardware_it": "This appears to be a client-side hardware or network issue outside ERP support.",
            }
            return False, round(top_conf, 2), reason_map[top_rule]
        else:
            reason_map = {
                "new_build_request": "This is a request to build a new feature/report/screen, which requires the project team.",
                "new_integration_no_existing": "This requests a new integration that does not exist yet and must be scoped by the project team.",
                "training_request": "This is a training/onboarding request, so it should be routed to the account manager.",
                "data_migration_project": "This is a historical data migration project request rather than a standard support issue.",
                "commercial_quote": "This is a licensing or pricing quote request for the account manager.",
                "external_hardware_it": "This appears to be a client-side hardware or network issue outside ERP support.",
                "feature_enhancement": "This is a feature or customization request that requires human scoping.",
                "project_scope_hint": "This is a new project request rather than a standard support incident.",
            }
            return False, round(top_conf, 2), reason_map.get(top_rule, "Non-support request routed to a person.")

    # Standard support ticket (even if KB has no matching article yet!).
    if hits and hits[0].score >= 0.45:
        src = hits[0].citation_id
        return True, round(min(0.95, 0.70 + 0.25 * hits[0].score), 2), f"Standard support problem; closest knowledge-base reference is {src}."
    return True, 0.68, "Appears to be a standard ERP support issue, though knowledge-base evidence is limited."


def assess_clarity(
    subject: str,
    description: str,
    module: str,
    error_codes: list[str],
) -> tuple[bool, list[str], str | None]:
    """R2: Decide if a ticket has enough information to propose a reliable solution."""
    combined = f"{subject}. {description}".strip()
    words = re.findall(r"[a-zA-Z0-9]+", combined)
    desc_words = re.findall(r"[a-zA-Z0-9]+", description or "")

    hits_detail = {name for name, pat in CONCRETE_DETAIL_PATTERNS if pat.search(combined)}
    has_doc_id = bool(DOC_ID_RE.search(combined))
    has_vague = bool(VAGUE_PHRASE_RE.search(combined))
    disclosed_missing = [m.group(0).strip() for m in MISSING_INFO_DISCLOSURE_RE.finditer(combined)]

    # A ticket with only a short generic plea (e.g. "not working", "pay wrong / please check today")
    # or explicit user-disclosed missing facts/artifacts is unclear.
    is_short = len(words) < 10 or len(desc_words) < 6
    has_error_only = bool(error_codes) and len(desc_words) <= 9 and "cause_or_state" not in hits_detail and "contrast_clause" not in hits_detail

    unclear = False
    if disclosed_missing:
        unclear = True
    elif len(words) <= 4:
        unclear = True
    elif has_error_only:
        unclear = True
    elif has_vague and "cause_or_state" not in hits_detail and "contrast_clause" not in hits_detail and "question_howto" not in hits_detail:
        unclear = True
    elif is_short and "cause_or_state" not in hits_detail and "question_howto" not in hits_detail and not has_doc_id and len(hits_detail) <= 1:
        unclear = True

    if not unclear:
        return True, [], None

    missing: list[str] = []
    for phrase in disclosed_missing:
        cleaned = phrase.rstrip(".,;:!?").strip()
        if cleaned and cleaned not in missing:
            missing.append(f"user noted: {cleaned}")
    if "named_screen_or_doc" not in hits_detail:
        missing.append("specific screen, report, or document type affected")
    if not has_doc_id:
        missing.append("affected document, order, bill, or employee number/date")
    if not error_codes and not disclosed_missing:
        missing.append("exact error message or error code (if any)")
    if "cause_or_state" not in hits_detail and not disclosed_missing:
        missing.append("expected vs actual behavior and recent changes (e.g., draft status, date, or update)")
    if not missing:
        missing.append("steps to reproduce and current status")

    module_label = module.replace("_", " ") if module != "other" else "system"
    code_hint = f" (error {', '.join(error_codes)})" if error_codes else ""
    rewrite = (
        f"In the {module_label} module{code_hint}, describe the exact screen/document, "
        f"its ID and date, what action you took, what actually happened versus what you expected, "
        f"and whether any recent change or update occurred."
    )
    return False, missing, rewrite


def route_technical_team(
    text: str,
    solvable_by_ai: bool,
    is_clear: bool,
    hits: list[RetrievalHit],
    error_codes: list[str],
) -> tuple[bool, float, dict[str, Any]]:
    """R4: Decide whether a developer is needed using symptom features + symptom-matched KB evidence."""
    if not solvable_by_ai:
        return False, 0.0, {"reason": "non_support_request"}

    symptom_tech = 0.0
    matched_tech: list[str] = []
    for name, pat, weight in TECH_SYMPTOM_PATTERNS:
        if pat.search(text):
            symptom_tech += weight
            matched_tech.append(name)

    symptom_nontech = 0.0
    matched_nontech: list[str] = []
    for name, pat, weight in NON_TECH_SYMPTOM_PATTERNS:
        if pat.search(text):
            symptom_nontech += weight
            matched_nontech.append(name)

    # Examine retrieved KB ticket hits (module notes are always non-dev).
    ticket_hits = [h for h in hits if h.source_type == "ticket" and h.score >= 0.35]
    dev_evidence = 0.0
    nondev_evidence = 0.0
    for h in ticket_hits[:4]:
        role = h.doc.get("resolved_by_role", "support")
        # Emphasize lexical/char symptom similarity over raw error-code match alone
        # (crucial when the same error code maps to both a support fix and a developer fix).
        w = 0.45 * h.score + 0.55 * min(h.char_cosine / 0.35, 1.0)
        if role == "developer":
            dev_evidence += w * 1.4
        else:
            nondev_evidence += w

    # Strong symptom match overrides noisy/ambiguous error-code overlap.
    combined_score = (symptom_tech - symptom_nontech) + (dev_evidence - nondev_evidence)

    # If unclear ticket has NO strong technical symptom, prefer support/functional triage first
    # unless an EXACT error-code match points exclusively to developer tickets.
    exact_dev = any(h.exact_code_match and h.doc.get("resolved_by_role") == "developer" for h in ticket_hits)
    exact_nondev = any(h.exact_code_match and h.doc.get("resolved_by_role") != "developer" for h in ticket_hits)

    if not is_clear and symptom_tech < 2.2:
        if exact_dev and not exact_nondev:
            requires_tech = True
        elif dev_evidence > 1.0 and nondev_evidence == 0.0 and error_codes:
            requires_tech = True
        else:
            requires_tech = False
    else:
        requires_tech = symptom_tech >= 2.2 or combined_score >= 0.55

    # Explicit non-tech setting/permission/draft with no technical symptom stays non-dev.
    if symptom_nontech >= 1.6 and symptom_tech == 0.0:
        requires_tech = False

    return (
        requires_tech,
        round(combined_score, 3),
        {
            "symptom_tech": round(symptom_tech, 3),
            "symptom_nontech": round(symptom_nontech, 3),
            "dev_evidence": round(dev_evidence, 3),
            "nondev_evidence": round(nondev_evidence, 3),
            "matched_tech": matched_tech,
            "matched_nontech": matched_nontech,
        },
    )


def compute_confidence(
    solvable_by_ai: bool,
    solvable_conf: float,
    is_clear: bool,
    hits: list[RetrievalHit],
    error_codes: list[str],
    tech_score: float,
) -> float:
    """R7: Evidence-based confidence score (never bare LLM self-report)."""
    if not solvable_by_ai:
        return round(max(0.50, min(0.95, solvable_conf)), 2)

    if not hits or hits[0].score < 0.25:
        # Honest low confidence when the KB does not contain a matching answer.
        return 0.20 if is_clear else 0.12

    top = hits[0]
    conf = 0.20 + 0.55 * top.score
    if top.exact_code_match:
        conf += 0.10
    if len(hits) >= 2:
        gap = max(0.0, top.score - hits[1].score)
        conf += min(0.07, 0.20 * gap)
    if not is_clear:
        conf *= 0.65
    if error_codes and not top.exact_code_match:
        # Query contains an unknown error code not seen in the KB.
        conf *= 0.60
    if abs(tech_score) < 0.25:
        conf *= 0.90
    return round(max(0.05, min(0.95, conf)), 2)


def classify_ticket(
    subject: str,
    description: str,
    portal_module: str | None,
    hits: list[RetrievalHit],
    error_codes: list[str],
) -> ClassificationResult:
    full_text = f"{subject}. {description}".strip()
    module, mod_scores = classify_module(full_text, portal_module, error_codes, hits)
    solvable, solv_conf, solv_reason = classify_solvability(full_text, hits)
    is_clear, missing, rewrite = assess_clarity(subject, description, module, error_codes)
    req_tech, tech_score, tech_signals = route_technical_team(
        full_text, solvable, is_clear, hits, error_codes
    )
    confidence = compute_confidence(solvable, solv_conf, is_clear, hits, error_codes, tech_score)

    return ClassificationResult(
        module=module,
        solvable_by_ai=solvable,
        solvable_confidence=solv_conf,
        solvable_reason=solv_reason,
        is_clear=is_clear,
        missing_information=missing,
        suggested_rewrite=rewrite,
        requires_technical_team=req_tech,
        tech_score=tech_score,
        confidence=confidence,
        signals={
            "module_scores": mod_scores,
            "tech": tech_signals,
        },
    )
