"""Text normalization, lightweight stemming, domain synonym expansion, and entity extraction."""

from __future__ import annotations

import re
from collections import Counter

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "get", "got", "had",
        "has", "have", "he", "her", "here", "him", "his", "how", "i", "if", "in",
        "into", "is", "it", "its", "just", "me", "my", "no", "nor", "of", "on",
        "once", "only", "or", "other", "our", "out", "over", "own", "please",
        "pls", "plz", "s", "same", "she", "should", "so", "some", "such", "t",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "too", "under", "until", "up", "us", "very", "was",
        "we", "were", "what", "when", "where", "which", "while", "who", "will",
        "with", "would", "you", "your", "hi", "hello", "dear", "team", "kindly",
        "help", "check", "today", "yesterday", "morning", "still", "yet", "also",
        "one", "two", "three", "need", "needs", "needed", "sir", "madam", "ji",
        "hai", "hain", "ho", "raha", "rahi", "rahe", "kar", "karo", "kardo",
        "tha", "thi", "ko", "ka", "ki", "ke", "se", "mein", "par", "pe", "bhai",
    }
)

# Common shorthand, typo, and Hinglish -> English canonical tokens for ERP support.
TOKEN_SYNONYMS: dict[str, str] = {
    "pls": "please",
    "plz": "please",
    "cant": "cannot",
    "can't": "cannot",
    "dont": "do not",
    "don't": "do not",
    "wont": "will not",
    "won't": "will not",
    "isnt": "is not",
    "isn't": "is not",
    "doesnt": "does not",
    "doesn't": "does not",
    "nahi": "not",
    "nahin": "not",
    "nhi": "not",
    "band": "stopped",
    "ruka": "stopped",
    "ruk": "stopped",
    "atak": "stuck",
    "atka": "stuck",
    "galat": "wrong",
    "galti": "wrong",
    "paise": "payment",
    "paisa": "payment",
    "salary": "pay",
    "wages": "pay",
    "payroll": "payroll",
    "payslip": "payslip",
    "slip": "payslip",
    "bill": "bill",
    "invoice": "bill",
    "chalan": "delivery",
    "challan": "delivery",
    "maal": "stock",
    "godown": "store",
    "warehouse": "store",
    "khareed": "procurement",
    "buying": "procurement",
    "purchase": "procurement",
    "vendor": "supplier",
    "party": "customer",
    "client": "customer",
    "bhej": "send",
    "bheja": "send",
    "khul": "open",
    "aaya": "received",
    "mila": "received",
    "gayab": "missing",
    "hat": "remove",
    "chhutti": "leave",
    "haziri": "attendance",
    "tankhwa": "pay",
    "vetan": "pay",
    "licence": "license",
    "colour": "color",
    "catalogue": "catalog",
    "cancelled": "cancel",
    "canceled": "cancel",
    "zeroes": "zero",
    "zeros": "zero",
    "qty": "quantity",
    "amt": "amount",
    "acct": "account",
    "ac": "account",
    "inv": "inventory",
    "po": "purchase order",
    "grn": "goods receipt",
    "so": "sales order",
    "einv": "government invoice",
    "dept": "department",
    "pwd": "password",
    "pass": "password",
    "login": "login",
    "signin": "login",
    "sign-in": "login",
    "timezone": "time zone",
    "dupl": "duplicate",
    "dup": "duplicate",
    "pdf": "pdf",
    "csv": "spreadsheet",
    "excel": "spreadsheet",
    "sheet": "spreadsheet",
    "xlsx": "spreadsheet",
    "printer": "print",
    "printing": "print",
    "printed": "print",
    "valuation": "value",
    "revaluation": "value",
    "unposted": "draft",
    "unsent": "draft",
    "approver": "approve",
    "approval": "approve",
    "approved": "approve",
    "blocked": "block",
    "blocks": "block",
    "blocking": "block",
    "locked": "lock",
    "locking": "lock",
    "failed": "fail",
    "fails": "fail",
    "failing": "fail",
    "failure": "fail",
    "uploaded": "upload",
    "uploading": "upload",
    "imported": "import",
    "importing": "import",
    "exported": "export",
    "exporting": "export",
    "posted": "post",
    "posting": "post",
    "matching": "match",
    "matched": "match",
    "received": "receipt",
    "receiving": "receipt",
    "returned": "return",
    "returns": "return",
    "returning": "return",
    "reserved": "reserve",
    "reservation": "reserve",
    "reservations": "reserve",
    "permission": "access",
    "permissions": "access",
    "restricted": "restrict",
    "restriction": "restrict",
    "rejected": "reject",
    "refused": "refuse",
    "refuses": "refuse",
    "doubled": "double",
    "twice": "double",
    "repeated": "repeat",
    "repeats": "repeat",
    "repeating": "repeat",
    "reminder": "remind",
    "reminders": "remind",
    "reminded": "remind",
    "missing": "miss",
    "misses": "miss",
    "missed": "miss",
    "dropped": "drop",
    "drops": "drop",
    "loses": "lose",
    "lost": "lose",
    "stopped": "stop",
    "stops": "stop",
    "starting": "start",
    "started": "start",
    "changed": "change",
    "changes": "change",
    "changing": "change",
    "disabled": "disable",
    "enabled": "enable",
    "closed": "close",
    "closing": "close",
    "opened": "open",
    "opening": "open",
    "removed": "remove",
    "removes": "remove",
    "deleted": "delete",
    "deleting": "delete",
    "saved": "save",
    "saving": "save",
    "shows": "show",
    "showing": "show",
    "shown": "show",
    "counted": "count",
    "counting": "count",
    "counts": "count",
    "moved": "move",
    "moving": "move",
    "moves": "move",
    "paid": "pay",
    "paying": "pay",
    "pays": "pay",
    "owes": "owe",
    "owed": "owe",
    "owing": "owe",
    "queued": "queue",
    "waiting": "wait",
    "waits": "wait",
    "rounded": "round",
    "rounding": "round",
    "previewing": "preview",
    "previews": "preview",
    "reprint": "print",
    "rerun": "run",
    "retry": "retry",
    "retries": "retry",
    "retried": "retry",
    "retired": "old",
    "previous": "old",
    "departed": "left",
    "abandoned": "old",
    "blank": "empty",
    "grey": "disabled",
    "gray": "disabled",
    "greyed": "disabled",
    "grayed": "disabled",
}

ERROR_CODE_RE = re.compile(r"\b([A-Z]{2,5}(?:-[A-Z]{2,8})?-[0-9]{2,5})\b")
HOTFIX_RE = re.compile(r"\bHF-[0-9]+(?:\.[0-9]+)*-[0-9]+\b", re.IGNORECASE)
SERVICE_NAME_RE = re.compile(
    r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+-(?:worker|renderer|handler|spooler|refresher|service|job|daemon))\b"
)
UPPER_SNAKE_RE = re.compile(r"\b([A-Z][A-Z0-9]*(?:_[A-Z0-9]+){1,4})\b")
DOC_ID_RE = re.compile(r"\b(?:T|PO|SO|INV|BILL|GR|EMP|ORD|Q|CN|PR)[-#]?\s*[0-9]{2,8}\b", re.IGNORECASE)


def extract_error_codes(text: str) -> list[str]:
    """Extract normalized ERP error codes, excluding hotfix codes (HF-...)."""
    if not text:
        return []
    seen: list[str] = []
    upper_text = text.upper()
    for match in ERROR_CODE_RE.findall(upper_text):
        if match.startswith("HF-"):
            continue
        if match not in seen:
            seen.append(match)
    return seen


def extract_components(text: str) -> list[str]:
    """Extract technical component identifiers (services/workers/DB tables/queues/locks)."""
    if not text:
        return []
    found: list[str] = []
    for svc in SERVICE_NAME_RE.findall(text.lower()):
        if svc not in found:
            found.append(svc)
    for tbl in UPPER_SNAKE_RE.findall(text):
        if tbl.startswith("MOD_"):
            continue
        if tbl not in found:
            found.append(tbl)
    return found


def extract_hotfixes(text: str) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    for hf in HOTFIX_RE.findall(text):
        up = hf.upper()
        if up not in out:
            out.append(up)
    return out


def simple_stem(token: str) -> str:
    """Tiny conservative suffix stemmer safe for ERP vocabulary."""
    if len(token) <= 4 or "-" in token or any(ch.isdigit() for ch in token):
        return token
    for suffix in ("ings", "ment", "tion", "ness", "ers", "ing", "ies", "ied", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            if suffix == "ied":
                return token[:-3] + "y"
            if suffix == "s" and token.endswith("ss"):
                continue
            return token[: -len(suffix)]
    return token


def tokenize(text: str, keep_codes: bool = True, drop_stopwords: bool = True) -> list[str]:
    """Tokenize with shorthand/Hinglish normalization and conservative stemming."""
    if not text:
        return []
    tokens: list[str] = []

    if keep_codes:
        for code in extract_error_codes(text):
            tokens.append(code.lower())
            # Also add prefix token so FIN-AP-217 links lightly with FIN-AP-* issues.
            parts = code.lower().split("-")
            if len(parts) >= 2:
                tokens.append(f"{parts[0]}-{parts[1]}")

    lowered = text.lower().replace("’", "'")
    # Preserve hyphenated codes separately; split regular prose cleanly.
    raw_words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", lowered)
    for w in raw_words:
        if len(w) <= 1 and not w.isdigit():
            continue
        mapped = TOKEN_SYNONYMS.get(w, w)
        for part in mapped.split():
            if drop_stopwords and part in STOPWORDS:
                continue
            stemmed = simple_stem(part)
            if drop_stopwords and stemmed in STOPWORDS:
                continue
            tokens.append(stemmed)
    return tokens


def char_ngram_tf(text: str, n_min: int = 3, n_max: int = 4) -> Counter[str]:
    """Compute character n-gram term frequencies for typo/Hinglish robustness."""
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    cleaned = re.sub(r"[^a-z0-9 -]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return Counter()
    padded = f" {cleaned} "
    counts: Counter[str] = Counter()
    length = len(padded)
    for n in range(n_min, n_max + 1):
        if length < n:
            continue
        for i in range(length - n + 1):
            gram = padded[i : i + n]
            if gram.strip():
                counts[gram] += 1
    return counts


def error_code_module_hint(error_codes: list[str]) -> str | None:
    """Infer ERP module family from standard error-code prefixes (excluding ambiguous SEC-*)."""
    prefix_map = {
        "FIN": "finance",
        "INV": "inventory",
        "SAL": "sales",
        "PRC": "procurement",
        "HR": "hr_payroll",
        "PAY": "hr_payroll",
        "SYS": "other",
    }
    votes: Counter[str] = Counter()
    for code in error_codes:
        prefix = code.split("-", 1)[0].upper()
        if prefix in prefix_map:
            votes[prefix_map[prefix]] += 1
    if not votes:
        return None
    return votes.most_common(1)[0][0]
