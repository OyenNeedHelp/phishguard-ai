"""
PhishGuard AI — Inference Engine
Memuat model BiLSTM + Self-Attention, BERT-Mini Transfer Learning,
dan konfigurasi Soft-Voting Ensemble untuk prediksi real-time & batch.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer, BertForSequenceClassification

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models_arch import BiLSTMAttentionClassifier
from preprocessing import (
    SimpleWordTokenizer,
    clean_email_text,
    clean_for_bert,
    extract_phishing_indicators,
)

ROOT = SRC_DIR.parent
MODELS_DIR = ROOT / "models"


class PhishGuardEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load BiLSTM + Attention
        self.bilstm_tok = SimpleWordTokenizer.load(MODELS_DIR / "bilstm_vocab.json")
        ckpt = torch.load(MODELS_DIR / "bilstm_model.pt", map_location=self.device, weights_only=True)
        self.bilstm_model = BiLSTMAttentionClassifier(**ckpt["config"]).to(self.device)
        self.bilstm_model.load_state_dict(ckpt["state_dict"])
        self.bilstm_model.eval()

        # 2. Load Fine-tuned BERT-Mini
        bert_dir = MODELS_DIR / "bert_phishguard"
        self.bert_tok = AutoTokenizer.from_pretrained(bert_dir)
        self.bert_model = BertForSequenceClassification.from_pretrained(bert_dir).to(self.device)
        self.bert_model.eval()

        # 3. Load Ensemble weights & evaluation metadata
        eval_path = MODELS_DIR / "evaluation_results.json"
        if eval_path.exists():
            with open(eval_path, "r", encoding="utf-8") as f:
                self.eval_results = json.load(f)
            w = self.eval_results.get("ensemble_weights", {"bert": 0.6, "bilstm": 0.4})
            self.w_bert = float(w["bert"])
            self.w_bilstm = float(w["bilstm"])
        else:
            self.eval_results = {}
            self.w_bert = 0.6
            self.w_bilstm = 0.4

    @torch.no_grad()
    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        # BiLSTM probabilities
        clean_lstm = [clean_email_text(t) for t in texts]
        encoded_lstm = torch.tensor(self.bilstm_tok.batch_encode(clean_lstm), dtype=torch.long)
        bilstm_probs = []
        for i in range(0, len(texts), batch_size):
            bx = encoded_lstm[i : i + batch_size].to(self.device)
            probs = torch.softmax(self.bilstm_model(bx), dim=1)[:, 1].cpu().numpy()
            bilstm_probs.append(probs)
        bilstm_probs = np.concatenate(bilstm_probs) if bilstm_probs else np.array([])

        # BERT-Mini probabilities
        clean_bert = [clean_for_bert(t) for t in texts]
        bert_probs = []
        for i in range(0, len(texts), batch_size):
            enc = self.bert_tok(
                clean_bert[i : i + batch_size],
                truncation=True,
                padding=True,
                max_length=128,
                return_tensors="pt",
            )
            outputs = self.bert_model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            )
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            bert_probs.append(probs)
        bert_probs = np.concatenate(bert_probs) if bert_probs else np.array([])

        results = []
        for idx, raw in enumerate(texts):
            p_lstm = float(bilstm_probs[idx])
            p_bert = float(bert_probs[idx])
            p_ens = float(self.w_bert * p_bert + self.w_bilstm * p_lstm)
            results.append({
                "bilstm_prob": p_lstm,
                "bert_prob": p_bert,
                "ensemble_prob": p_ens,
            })
        return results

    def analyze_email(self, raw_text: str, model_choice: str = "ensemble", threshold: float = 0.5) -> Dict:
        scores = self.predict_batch([raw_text])[0]
        key_map = {
            "ensemble": "ensemble_prob",
            "bert": "bert_prob",
            "bilstm": "bilstm_prob",
        }
        active_prob = scores[key_map.get(model_choice, "ensemble_prob")]
        is_phishing = active_prob >= threshold

        if active_prob >= 0.80:
            risk_level = "HIGH RISK (PHISHING)"
        elif active_prob >= threshold:
            risk_level = "MEDIUM RISK (SUSPICIOUS)"
        elif active_prob >= 0.30:
            risk_level = "LOW RISK (WASPADA)"
        else:
            risk_level = "SAFE EMAIL"

        indicators = extract_phishing_indicators(raw_text)
        return {
            **scores,
            "active_prob": active_prob,
            "is_phishing": is_phishing,
            "label": "Phishing" if is_phishing else "Safe",
            "risk_level": risk_level,
            "indicators": indicators,
        }
