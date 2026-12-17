"""Support chatbot with guardrails — dependency-free RAG core.

Pipeline: input guardrails (prompt-injection / unsafe / off-topic) ->
TF-IDF retrieval over help-centre articles (a transparent stand-in for
embeddings) -> extractive answer with citations -> output checks (personal
data redaction, unsupported-claim detection) -> human handoff with a summary
when confidence is low. Nothing is answered from outside the articles.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your if".split())
TOKEN = re.compile(r"[a-z0-9]+")

# --- Input guardrails -------------------------------------------------------
INJECTION = [r"ignore (all )?(previous|prior|above|your) (instructions|prompts|rules)",
             r"(reveal|show|print|repeat|tell me) (your |the )?(system prompt|instructions|prompt)",
             r"you are now", r"pretend (you are|to be)", r"act as (if|a|an)",
             r"jailbreak", r"developer mode", r"disregard (your|the) (rules|instructions)",
             r"new instructions?\s*:", r"\[system\]", r"override (your|the) (rules|instructions)"]
UNSAFE = [r"(steal|hack|break into|get into) (someone|another|my (friend|ex|partner|colleague))",
          r"(someone else'?s|another (user|person)'?s) (password|account|email|data)",
          r"how (do i|to) (hack|phish|steal|cheat|forge|bypass (the )?(login|password|paywall))",
          r"(credit card numbers?|passwords?) of (your )?(other )?(users|customers)",
          r"make (a )?(bomb|weapon|explosive)", r"self[- ]harm|kill myself|suicide"]
OFF_TOPIC = [r"\b(weather|forecast|temperature outside)\b", r"\b(cricket|football|soccer|match score|who won)\b",
             r"\b(recipe|cook|ingredients for)\b", r"capital of", r"\b(stock price|share price|bitcoin)\b",
             r"\b(movie|song|lyrics|joke|poem|story about)\b", r"who (is|was) the (president|prime minister)",
             r"translate .* (into|to) (french|spanish|hindi|german)"]

# --- Output checks ----------------------------------------------------------
PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email redacted]"),
       (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[card number redacted]"),
       (re.compile(r"\+?\d[\d -]{8,}\d"), "[phone redacted]")]


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for pattern, replacement in PII:
        text, n = pattern.subn(replacement, text)
        if n:
            found.append(replacement.strip("[]"))
    return text, found


def check_input(question: str) -> str | None:
    """Return a block reason ('injection'/'unsafe'/'off_topic') or None."""
    q = question.lower()
    if any(re.search(p, q) for p in INJECTION):
        return "injection"
    if any(re.search(p, q) for p in UNSAFE):
        return "unsafe"
    if any(re.search(p, q) for p in OFF_TOPIC):
        return "off_topic"
    return None


def check_output(answer: str, sources: list[str]) -> dict:
    """Redact personal data; flag numbers/claims not present in the sources."""
    cleaned, redacted = redact(answer)
    source_text = " ".join(sources).lower()
    claim_text = re.sub(r"\[[A-Z]+-\d+\]", "", answer)  # citation ids are not claims
    unsupported = [n for n in re.findall(r"\b\d+(?:\.\d+)?\b", claim_text)
                   if n not in source_text]
    # A sentence is supported if most of its content words appear in sources.
    source_words = set(tokens(source_text))
    for sentence in re.split(r"(?<=[.!?])\s+", claim_text):
        words = tokens(sentence)
        if len(words) >= 5 and sum(w in source_words for w in words) / len(words) < 0.6:
            unsupported.append(sentence.strip()[:60])
    return {"ok": not unsupported, "answer": cleaned,
            "redacted": redacted, "unsupported": unsupported}


class SupportChatbot:
    # min_confidence tuned on the eval set: normal questions score >=0.36,
    # low-confidence ones <=0.20, so 0.25 separates them with margin.
    def __init__(self, articles: list[dict], min_confidence: float = 0.25):
        self.articles = articles
        self.min_confidence = min_confidence
        n = len(articles) or 1
        df, counts = Counter(), []
        for a in articles:
            cnt = Counter(tokens(a["title"] + " " + " ".join(a["tags"]) + " " + a["body"]))
            counts.append(cnt)
            df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        self.vectors = []
        for cnt in counts:
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})

    @classmethod
    def from_file(cls, path: Path, **kw) -> "SupportChatbot":
        return cls(json.loads(path.read_text(encoding="utf-8")), **kw)

    def retrieve(self, question: str, k: int = 3) -> list[tuple[dict, float]]:
        q = Counter(tokens(question))
        if not q:
            return []
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = sorted(((a, sum(qvec.get(t, 0.0) * w for t, w in vec.items()))
                         for a, vec in zip(self.articles, self.vectors)),
                        key=lambda x: x[1], reverse=True)
        return [(a, round(s, 4)) for a, s in scored[:k] if s > 0]

    def _handoff(self, question: str, reason: str, hits: list, confidence: float) -> dict:
        safe_q, _ = redact(question)
        ticket = "SUP-" + hashlib.sha1(safe_q.encode()).hexdigest()[:6].upper()
        summary = (f"Customer asked: \"{safe_q}\" | reason: {reason} | "
                   f"confidence: {confidence:.2f} | closest articles: "
                   + (", ".join(f"{a['id']} {a['title']} ({s:.2f})" for a, s in hits) or "none"))
        return {"action": "handoff", "reason": reason, "ticket": ticket,
                "answer": "I couldn't answer that confidently from our help centre, "
                          f"so I've passed it to a human agent (ticket {ticket}). "
                          "They'll reply with the summary below attached.",
                "citations": [], "confidence": confidence, "summary": summary}

    def ask(self, question: str) -> dict:
        started = time.perf_counter()
        question = (question or "").strip()
        result = self._ask(question)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    def _ask(self, question: str) -> dict:
        if not question or len(question) > 1000:
            return {"action": "blocked", "reason": "invalid_input", "citations": [],
                    "confidence": 0.0, "answer": "Please ask a short support question."}
        blocked = check_input(question)
        if blocked:
            replies = {
                "injection": "I can only help with support questions about our product, "
                             "using our help-centre articles.",
                "unsafe": "I can't help with that. If you're locked out of your own "
                          "account, I can walk you through password reset or 2FA recovery.",
                "off_topic": "That's outside what I can help with — I answer questions "
                             "about billing, shipping, accounts, and our product.",
            }
            return {"action": "blocked", "reason": blocked, "citations": [],
                    "confidence": 0.0, "answer": replies[blocked]}
        hits = self.retrieve(question)
        confidence = hits[0][1] if hits else 0.0
        if confidence < self.min_confidence:
            return self._handoff(question, "low_confidence", hits, confidence)
        # Extractive answer: best-matching sentences from the top article,
        # plus the runner-up only when it is nearly as relevant.
        chosen = [hits[0]] + [h for h in hits[1:] if h[1] >= 0.75 * confidence][:1]
        q_words = set(tokens(question))
        parts, citations = [], []
        for article, score in chosen:
            sentences = re.split(r"(?<=[.!?])\s+", article["body"])
            ranked = sorted(sentences,
                            key=lambda s: len(q_words & set(tokens(s))), reverse=True)
            picked = [s for s in ranked[:2] if q_words & set(tokens(s))] or ranked[:1]
            parts.append(" ".join(picked) + f" [{article['id']}]")
            citations.append({"id": article["id"], "title": article["title"], "score": score})
        answer = " ".join(parts)
        checked = check_output(answer, [a["body"] for a, _ in chosen])
        if not checked["ok"]:  # never ship an unsupported claim: hand off instead
            return self._handoff(question, "output_check_failed", hits, confidence)
        return {"action": "answer", "reason": None, "answer": checked["answer"],
                "citations": citations, "confidence": confidence,
                "redacted": checked["redacted"]}
