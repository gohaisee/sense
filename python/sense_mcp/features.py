"""Causal 76D base feature extractor for multilingual (RU+EN) controller inference.

Uses only Python stdlib re and numpy (no PyTorch or external NLP libraries).
"""
from collections import OrderedDict
import re
import numpy as np

_DATE_TICKET_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b[A-Z]{2,10}-\d+\b",
)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_ENT_RE = re.compile(r"\b(?:[A-ZА-ЯЁ][a-zа-яё]{2,}|[a-z]+_[a-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
_LOG_SYNTAX_RE = re.compile(
    r"(?:goroutine \d+|traceback \(most recent|sha256:[0-9a-f]+|CACHED \[|RUN go |cargo (?:build|test)|"
    r"docker build|level=(?:info|debug|warn)|\[(?:INFO|DEBUG|WARN|CI|RUNNER)\]|exit status \d+|"
    r"passed \d+ packages|ruff check|uploading coverage|retrying pipeline|"
    r"^\s*(?:ok|ок|ага|ладно|ясно|спс|спасибо|круто|норм|хорошо|понял|yeah|yep|sure|cool|thanks|haha|lgtm|ping|pong|bump|done|waiting)\b)",
    re.IGNORECASE,
)
_RULE_MARKER_RE = re.compile(
    r"(?:запрещ\w*|обязательн\w*|нельзя|никогда|инвариант\w*|правил\w*|всегда|строго|не трога\w*|не лома\w*|"
    r"mandatory|forbid\w*|never|must|invariant|strictly|always|do not|never merge|fail-closed|constraint|decision|rule:)",
    re.IGNORECASE,
)


class CausalFeatureBuilder:
    """Bounded-LRU (4096 entities) multilingual feature builder emitting 76D float32 vectors."""

    def __init__(self, max_seen: int = 4096):
        self._max_seen = int(max_seen)
        self._seen: OrderedDict[str, int] = OrderedDict()

    def reset(self):
        self._seen.clear()

    def build(self, s_sem64: np.ndarray, text: str, src: int, lam: float) -> np.ndarray:
        scan = str(text)[:8192]
        n_chars = len(text)
        n_words = max(len(scan.split()), 1)
        ents = _ENT_RE.findall(scan)
        uniq = set(ents)
        rep = (sum(self._seen.get(e, 0) for e in uniq) / max(len(uniq), 1)) if uniq else 0.0
        for e in uniq:
            if e in self._seen:
                self._seen[e] += 1
                self._seen.move_to_end(e)
            else:
                self._seen[e] = 1
                if len(self._seen) > self._max_seen:
                    self._seen.popitem(last=False)

        extra12 = np.array([
            min(np.log1p(n_chars) / 6.0, 1.5),
            min(n_words / 40.0, 1.5),
            1.0 if _LOG_SYNTAX_RE.search(scan) else 0.0,
            1.0 if _DATE_TICKET_RE.search(scan) else 0.0,
            1.0 if _NUM_RE.search(scan) else 0.0,
            1.0 if "?" in scan else 0.0,
            min(len(ents) / float(n_words), 1.0),
            min(rep, 3.0) / 3.0,
            1.0 if _RULE_MARKER_RE.search(scan) else 0.0,
            1.0 if src == 0 else 0.0,
            1.0 if src == 2 else 0.0,
            1.0 if (not np.isfinite(lam)) else min(max(float(lam), 0.0), 1.0),
        ], dtype=np.float32)
        return np.concatenate([s_sem64.astype(np.float32), extra12]).astype(np.float32)
