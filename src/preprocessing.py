"""
PhishGuard AI — Text Preprocessing, Tokenizer, and Explainable Phishing Indicators
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NUM_PATTERN = re.compile(r"\b\d+(?:[\.,]\d+)*\b")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9<>\s']")

URGENCY_KEYWORDS = [
    "urgent", "immediately", "verify", "suspended", "suspend", "confirm",
    "click here", "click below", "update your account", "security alert",
    "unauthorized", "expire", "limited time", "action required", "password",
    "bank", "paypal", "wire transfer", "lottery", "winner", "prize",
    "claim now", "free money", "ssn", "credit card", "billing", "invoice",
    "dear customer", "kindly", "account locked", "unusual activity",
    "login", "log in", "sign in", "reset your password", "gift card",
]


def clean_email_text(text: str) -> str:
    """Membersihkan teks email secara konsisten untuk training dan inference."""
    if not isinstance(text, str):
        return ""
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" <url> ", text)
    text = EMAIL_PATTERN.sub(" <email> ", text)
    text = text.lower()
    text = NUM_PATTERN.sub(" <num> ", text)
    text = NON_ALNUM_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_for_bert(text: str) -> str:
    """Pembersihan ringan untuk BERT agar konteks tanda baca & struktur kalimat tetap terjaga."""
    if not isinstance(text, str):
        return ""
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" [URL] ", text)
    text = EMAIL_PATTERN.sub(" [EMAIL] ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_phishing_indicators(raw_text: str) -> Dict:
    """Mengekstrak indikator keamanan heuristik untuk explainability di dashboard."""
    if not isinstance(raw_text, str):
        raw_text = ""

    urls = URL_PATTERN.findall(raw_text)
    emails = EMAIL_PATTERN.findall(raw_text)
    lower = raw_text.lower()
    matched_keywords = [kw for kw in URGENCY_KEYWORDS if kw in lower]

    letters = [c for c in raw_text if c.isalpha()]
    upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0
    excl_count = raw_text.count("!")
    has_ip_url = bool(re.search(r"https?://\d{1,3}(?:\.\d{1,3}){3}", raw_text))
    has_shortener = bool(re.search(r"(bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly|rb\.gy)", lower))

    risk_flags = []
    if len(urls) > 0:
        risk_flags.append(f"Mengandung {len(urls)} tautan/URL")
    if has_ip_url:
        risk_flags.append("URL menggunakan alamat IP langsung (sangat mencurigakan)")
    if has_shortener:
        risk_flags.append("Menggunakan pemendek URL (URL shortener)")
    if matched_keywords:
        risk_flags.append(f"Terdapat {len(matched_keywords)} frasa pemicu urgensi/phishing")
    if upper_ratio > 0.25 and len(letters) > 20:
        risk_flags.append(f"Proporsi huruf kapital tinggi ({upper_ratio*100:.0f}%)")
    if excl_count >= 3:
        risk_flags.append(f"Penggunaan tanda seru berlebihan ({excl_count}x)")

    return {
        "url_count": len(urls),
        "urls": urls[:5],
        "email_count": len(emails),
        "matched_keywords": matched_keywords,
        "upper_ratio": round(upper_ratio, 4),
        "exclamation_count": excl_count,
        "has_ip_url": has_ip_url,
        "has_shortener": has_shortener,
        "word_count": len(raw_text.split()),
        "char_count": len(raw_text),
        "risk_flags": risk_flags,
    }


class SimpleWordTokenizer:
    """Tokenizer berbasis kosakata kata (Word-level) untuk model BiLSTM."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, max_vocab: int = 20000, min_freq: int = 2, max_len: int = 160):
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.max_len = max_len
        self.word2idx: Dict[str, int] = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}

    def fit(self, texts: List[str]) -> "SimpleWordTokenizer":
        counter = Counter()
        for t in texts:
            counter.update(t.split())
        most_common = [w for w, c in counter.most_common(self.max_vocab - 2) if c >= self.min_freq]
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        for idx, word in enumerate(most_common, start=2):
            self.word2idx[word] = idx
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)

    def encode(self, text: str) -> List[int]:
        tokens = text.split()[: self.max_len]
        ids = [self.word2idx.get(tok, 1) for tok in tokens]
        if len(ids) < self.max_len:
            ids.extend([0] * (self.max_len - len(ids)))
        return ids

    def batch_encode(self, texts: List[str]) -> List[List[int]]:
        return [self.encode(t) for t in texts]

    def save(self, path: Path) -> None:
        payload = {
            "max_vocab": self.max_vocab,
            "min_freq": self.min_freq,
            "max_len": self.max_len,
            "word2idx": self.word2idx,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "SimpleWordTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls(
            max_vocab=payload["max_vocab"],
            min_freq=payload["min_freq"],
            max_len=payload["max_len"],
        )
        tok.word2idx = payload["word2idx"]
        return tok
