"""
PhishGuard AI — Training & Evaluation Pipeline
Melatih dan mengevaluasi:
  1. Model 1: BiLSTM + Self-Attention (PyTorch)
  2. Model 2: BERT-Mini Transfer Learning (google/bert_uncased_L-4_H-256_A-4)
  3. Model 3: Weighted Soft-Voting Ensemble (BiLSTM + BERT-Mini)

Menghasilkan:
  - models/bilstm_model.pt & models/bilstm_vocab.json
  - models/bert_phishguard/ (fine-tuned HuggingFace safetensors + tokenizer)
  - models/evaluation_results.json
  - assets/*.png (EDA, Learning Curves, Confusion Matrices, Model Comparison & ROC)
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup

from models_arch import BiLSTMAttentionClassifier
from preprocessing import SimpleWordTokenizer, clean_email_text, clean_for_bert

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    # Downsample ROC points untuk JSON ringan
    step = max(1, len(fpr) // 100)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Safe Email (0)", "Phishing Email (1)"], output_dict=True
        ),
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[::step]] + [1.0],
            "tpr": [round(float(x), 4) for x in tpr[::step]] + [1.0],
        },
    }


def generate_eda_plot(df: pd.DataFrame):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)

    # 1. Class distribution
    counts = df["label"].value_counts().sort_index()
    labels_txt = ["Safe Email (0)", "Phishing Email (1)"]
    colors = ["#10B981", "#EF4444"]
    bars = axes[0].bar(labels_txt, [counts[0], counts[1]], color=colors, width=0.55, edgecolor="#1F2937")
    axes[0].set_title("Distribusi Kelas Dataset Email Phishing (n=25.000)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Jumlah Email")
    for bar in bars:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 250,
            f"{int(h):,}\n({h/len(df)*100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts) * 1.18)

    # 2. Word count distribution (clipped at 500 words for clarity)
    word_lens = df["text"].astype(str).str.split().str.len().clip(upper=500)
    sns.histplot(
        x=word_lens,
        hue=df["label"].map({0: "Safe Email", 1: "Phishing Email"}),
        bins=40,
        kde=True,
        palette={"Safe Email": "#10B981", "Phishing Email": "#EF4444"},
        alpha=0.5,
        ax=axes[1],
    )
    axes[1].set_title("Distribusi Panjang Kata Email (Clipped <= 500 Kata)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Jumlah Kata per Email")
    axes[1].set_ylabel("Frekuensi")

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "eda_distribution.png", bbox_inches="tight")
    plt.close()
    print("[OK] Grafik EDA disimpan ke assets/eda_distribution.png", flush=True)


# ==============================================================================
# MODEL 1: BiLSTM + Self-Attention
# ==============================================================================
def train_bilstm(
    train_texts: List[str],
    val_texts: List[str],
    test_texts: List[str],
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
) -> Tuple[Dict, np.ndarray, np.ndarray, float]:
    print("\n" + "=" * 65, flush=True)
    print("MODEL 1: Training BiLSTM + Self-Attention", flush=True)
    print("=" * 65, flush=True)
    t0 = time.time()

    train_clean = [clean_email_text(t) for t in train_texts]
    val_clean = [clean_email_text(t) for t in val_texts]
    test_clean = [clean_email_text(t) for t in test_texts]

    tokenizer = SimpleWordTokenizer(max_vocab=20000, min_freq=2, max_len=160)
    tokenizer.fit(train_clean)
    tokenizer.save(MODELS_DIR / "bilstm_vocab.json")
    print(f"[INFO] Vocab size: {tokenizer.vocab_size:,} | Max len: {tokenizer.max_len}", flush=True)

    X_train = torch.tensor(tokenizer.batch_encode(train_clean), dtype=torch.long)
    X_val = torch.tensor(tokenizer.batch_encode(val_clean), dtype=torch.long)
    X_test = torch.tensor(tokenizer.batch_encode(test_clean), dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train, torch.tensor(y_train, dtype=torch.long)),
        batch_size=64,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, torch.tensor(y_val, dtype=torch.long)),
        batch_size=128,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(X_test, torch.tensor(y_test, dtype=torch.long)),
        batch_size=128,
        shuffle=False,
    )

    model_cfg = dict(
        vocab_size=tokenizer.vocab_size,
        embed_dim=128,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3,
        num_classes=2,
    )
    model = BiLSTMAttentionClassifier(**model_cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] BiLSTM Total Parameters: {total_params:,}", flush=True)

    criterion = nn.CrossEntropyLoss()
    epochs = 5
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_loss, correct, n_samples = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * len(by)
            preds = logits.argmax(dim=1)
            correct += (preds == by).sum().item()
            n_samples += len(by)

        scheduler.step()
        train_loss = total_loss / n_samples
        train_acc = correct / n_samples

        # Validation
        model.eval()
        val_loss_sum, val_probs, val_targets = 0.0, [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss_sum += loss.item() * len(by)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                val_probs.append(probs)
                val_targets.append(by.cpu().numpy())

        val_probs_arr = np.concatenate(val_probs)
        val_targets_arr = np.concatenate(val_targets)
        val_loss = val_loss_sum / len(val_targets_arr)
        val_preds = (val_probs_arr >= 0.5).astype(int)
        val_acc = accuracy_score(val_targets_arr, val_preds)
        val_f1 = f1_score(val_targets_arr, val_preds)

        history["train_loss"].append(round(float(train_loss), 4))
        history["val_loss"].append(round(float(val_loss), 4))
        history["train_acc"].append(round(float(train_acc), 4))
        history["val_acc"].append(round(float(val_acc), 4))
        history["val_f1"].append(round(float(val_f1), 4))

        print(
            f"  Epoch {epoch}/{epochs} ({time.time()-ep_t0:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save({"config": model_cfg, "state_dict": best_state}, MODELS_DIR / "bilstm_model.pt")
    train_time = round(time.time() - t0, 1)

    # Final val & test probabilities with best model
    model.eval()
    val_probs, test_probs = [], []
    with torch.no_grad():
        for bx, _ in val_loader:
            probs = torch.softmax(model(bx.to(device)), dim=1)[:, 1].cpu().numpy()
            val_probs.append(probs)
        for bx, _ in test_loader:
            probs = torch.softmax(model(bx.to(device)), dim=1)[:, 1].cpu().numpy()
            test_probs.append(probs)

    val_probs = np.concatenate(val_probs)
    test_probs = np.concatenate(test_probs)
    print(f"[OK] BiLSTM selesai dalam {train_time}s | Best Val F1: {best_val_f1:.4f}", flush=True)
    return {"history": history, "params": total_params, "train_time_sec": train_time}, val_probs, test_probs, train_time


# ==============================================================================
# MODEL 2: BERT-Mini Transfer Learning
# ==============================================================================
class BertEmailDataset(Dataset):
    def __init__(self, encodings: Dict[str, torch.Tensor], labels: np.ndarray):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def train_bert(
    train_texts: List[str],
    val_texts: List[str],
    test_texts: List[str],
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
) -> Tuple[Dict, np.ndarray, np.ndarray, float]:
    print("\n" + "=" * 65, flush=True)
    print("MODEL 2: Fine-Tuning BERT-Mini (google/bert_uncased_L-4_H-256_A-4)", flush=True)
    print("=" * 65, flush=True)
    t0 = time.time()

    pretrained_dir = MODELS_DIR / "bert_mini_pretrained"
    tokenizer = AutoTokenizer.from_pretrained(pretrained_dir)
    model = BertForSequenceClassification.from_pretrained(pretrained_dir).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] BERT-Mini Total Parameters: {total_params:,}", flush=True)

    train_clean = [clean_for_bert(t) for t in train_texts]
    val_clean = [clean_for_bert(t) for t in val_texts]
    test_clean = [clean_for_bert(t) for t in test_texts]

    print("[INFO] Tokenizing texts (max_length=128)...", flush=True)
    train_enc = tokenizer(train_clean, truncation=True, padding=True, max_length=128, return_tensors="pt")
    val_enc = tokenizer(val_clean, truncation=True, padding=True, max_length=128, return_tensors="pt")
    test_enc = tokenizer(test_clean, truncation=True, padding=True, max_length=128, return_tensors="pt")

    train_loader = DataLoader(BertEmailDataset(train_enc, y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(BertEmailDataset(val_enc, y_val), batch_size=128, shuffle=False)
    test_loader = DataLoader(BertEmailDataset(test_enc, y_test), batch_size=128, shuffle=False)

    epochs = 3
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_loss, correct, n_samples = 0.0, 0, 0
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * len(labels)
            preds = outputs.logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            n_samples += len(labels)

            if step % 90 == 0 or step == len(train_loader):
                print(
                    f"    [Epoch {epoch}] Step {step}/{len(train_loader)} | "
                    f"Running Loss: {total_loss/n_samples:.4f} | Acc: {correct/n_samples:.4f}",
                    flush=True,
                )

        train_loss = total_loss / n_samples
        train_acc = correct / n_samples

        # Validation
        model.eval()
        val_loss_sum, val_probs, val_targets = 0.0, [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss_sum += outputs.loss.item() * len(labels)
                probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
                val_probs.append(probs)
                val_targets.append(labels.cpu().numpy())

        val_probs_arr = np.concatenate(val_probs)
        val_targets_arr = np.concatenate(val_targets)
        val_loss = val_loss_sum / len(val_targets_arr)
        val_preds = (val_probs_arr >= 0.5).astype(int)
        val_acc = accuracy_score(val_targets_arr, val_preds)
        val_f1 = f1_score(val_targets_arr, val_preds)

        history["train_loss"].append(round(float(train_loss), 4))
        history["val_loss"].append(round(float(val_loss), 4))
        history["train_acc"].append(round(float(train_acc), 4))
        history["val_acc"].append(round(float(val_acc), 4))
        history["val_f1"].append(round(float(val_f1), 4))

        print(
            f"  Epoch {epoch}/{epochs} ({time.time()-ep_t0:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    save_dir = MODELS_DIR / "bert_phishguard"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    train_time = round(time.time() - t0, 1)

    # Final val & test probabilities with best model
    model.eval()
    val_probs, test_probs = [], []
    with torch.no_grad():
        for batch in val_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            val_probs.append(torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy())
        for batch in test_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            test_probs.append(torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy())

    val_probs = np.concatenate(val_probs)
    test_probs = np.concatenate(test_probs)
    print(f"[OK] BERT-Mini selesai dalam {train_time}s | Best Val F1: {best_val_f1:.4f}", flush=True)
    return {"history": history, "params": total_params, "train_time_sec": train_time}, val_probs, test_probs, train_time


# ==============================================================================
# PLOTS
# ==============================================================================
def generate_evaluation_plots(results: Dict):
    sns.set_theme(style="whitegrid")

    # 1. Training Curves (BiLSTM vs BERT-Mini)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    for row, (key, title) in enumerate([("bilstm", "BiLSTM + Self-Attention"), ("bert", "BERT-Mini Transfer Learning")]):
        h = results["models"][key]["history"]
        ep = range(1, len(h["train_loss"]) + 1)

        axes[row, 0].plot(ep, h["train_loss"], marker="o", label="Train Loss", color="#3B82F6", linewidth=2)
        axes[row, 0].plot(ep, h["val_loss"], marker="s", label="Val Loss", color="#EF4444", linewidth=2)
        axes[row, 0].set_title(f"{title} — Loss", fontsize=11, fontweight="bold")
        axes[row, 0].set_xlabel("Epoch")
        axes[row, 0].set_ylabel("Loss")
        axes[row, 0].legend()

        axes[row, 1].plot(ep, h["train_acc"], marker="o", label="Train Acc", color="#10B981", linewidth=2)
        axes[row, 1].plot(ep, h["val_acc"], marker="s", label="Val Acc", color="#F59E0B", linewidth=2)
        axes[row, 1].set_title(f"{title} — Accuracy", fontsize=11, fontweight="bold")
        axes[row, 1].set_xlabel("Epoch")
        axes[row, 1].set_ylabel("Accuracy")
        axes[row, 1].legend()

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "training_curves.png", bbox_inches="tight")
    plt.close()

    # 2. Side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    specs = [
        ("bilstm", "BiLSTM + Attention", "Blues"),
        ("bert", "BERT-Mini (Transfer Learning)", "Purples"),
        ("ensemble", "Soft-Voting Ensemble", "Greens"),
    ]
    for ax, (k, title, cmap) in zip(axes, specs):
        cm = np.array(results["models"][k]["test_metrics"]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=["Safe (0)", "Phishing (1)"],
            yticklabels=["Safe (0)", "Phishing (1)"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        acc = results["models"][k]["test_metrics"]["accuracy"] * 100
        f1 = results["models"][k]["test_metrics"]["f1_score"] * 100
        ax.set_title(f"{title}\nAcc: {acc:.2f}% | F1: {f1:.2f}%", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "confusion_matrices.png", bbox_inches="tight")
    plt.close()

    # 3. Model Comparison Bar Chart + ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=140)
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metric_names))
    w = 0.25

    for idx, (k, name, color) in enumerate([
        ("bilstm", "BiLSTM + Attention", "#3B82F6"),
        ("bert", "BERT-Mini", "#8B5CF6"),
        ("ensemble", "Ensemble", "#10B981"),
    ]):
        vals = [results["models"][k]["test_metrics"][m] * 100 for m in metric_names]
        bars = axes[0].bar(x + (idx - 1) * w, vals, width=w, label=name, color=color)
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_ylim(85, 101.5)
    axes[0].set_ylabel("Skor (%)")
    axes[0].set_title("Perbandingan Metrik Evaluasi pada Test Set", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower right")

    for k, name, color in [
        ("bilstm", "BiLSTM + Attention", "#3B82F6"),
        ("bert", "BERT-Mini", "#8B5CF6"),
        ("ensemble", "Soft-Voting Ensemble", "#10B981"),
    ]:
        rc = results["models"][k]["test_metrics"]["roc_curve"]
        auc_v = results["models"][k]["test_metrics"]["roc_auc"]
        axes[1].plot(rc["fpr"], rc["tpr"], label=f"{name} (AUC = {auc_v:.4f})", color=color, linewidth=2.2)

    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random Classifier")
    axes[1].set_title("Kurva ROC — Perbandingan Model", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close()
    print("[OK] Semua grafik evaluasi disimpan di folder assets/", flush=True)


def main():
    set_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | CPU Threads: {torch.get_num_threads()}", flush=True)

    df = pd.read_csv(DATA_DIR / "phishing_emails.csv")
    print(f"[INFO] Dataset loaded: {len(df):,} rows", flush=True)
    generate_eda_plot(df)

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).values

    # Split 70% train / 15% val / 15% test (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )
    print(f"[INFO] Split -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}", flush=True)

    # 1. BiLSTM
    bilstm_info, bilstm_val_prob, bilstm_test_prob, _ = train_bilstm(
        X_train, X_val, X_test, y_train, y_val, y_test, device
    )

    # 2. BERT-Mini
    bert_info, bert_val_prob, bert_test_prob, _ = train_bert(
        X_train, X_val, X_test, y_train, y_val, y_test, device
    )

    # 3. Soft-Voting Ensemble (tune alpha on validation set)
    best_alpha, best_ens_f1 = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        val_blend = alpha * bert_val_prob + (1.0 - alpha) * bilstm_val_prob
        f1 = f1_score(y_val, (val_blend >= 0.5).astype(int))
        if f1 > best_ens_f1:
            best_ens_f1 = f1
            best_alpha = float(round(alpha, 2))

    ens_test_prob = best_alpha * bert_test_prob + (1.0 - best_alpha) * bilstm_test_prob
    print(
        f"\n[INFO] Optimal Ensemble Weight (tuned on Val): BERT={best_alpha:.2f}, BiLSTM={1-best_alpha:.2f} | Val F1={best_ens_f1:.4f}",
        flush=True,
    )

    bilstm_metrics = compute_metrics(y_test, bilstm_test_prob)
    bert_metrics = compute_metrics(y_test, bert_test_prob)
    ens_metrics = compute_metrics(y_test, ens_test_prob)

    # Error analysis: contoh kasus dimana BERT benar tapi BiLSTM salah (dan sebaliknya)
    bilstm_pred = (bilstm_test_prob >= 0.5).astype(int)
    bert_pred = (bert_test_prob >= 0.5).astype(int)
    ens_pred = (ens_test_prob >= 0.5).astype(int)

    diff_cases = []
    for i in range(len(X_test)):
        if bilstm_pred[i] != bert_pred[i] and len(diff_cases) < 8:
            diff_cases.append({
                "text_snippet": X_test[i][:220] + ("..." if len(X_test[i]) > 220 else ""),
                "true_label": int(y_test[i]),
                "bilstm_pred": int(bilstm_pred[i]),
                "bilstm_prob": round(float(bilstm_test_prob[i]), 4),
                "bert_pred": int(bert_pred[i]),
                "bert_prob": round(float(bert_test_prob[i]), 4),
                "ensemble_pred": int(ens_pred[i]),
                "ensemble_prob": round(float(ens_test_prob[i]), 4),
            })

    with open(DATA_DIR / "dataset_meta.json", "r", encoding="utf-8") as f:
        ds_meta = json.load(f)

    results = {
        "dataset": ds_meta,
        "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "ensemble_weights": {"bert": best_alpha, "bilstm": round(1.0 - best_alpha, 2)},
        "models": {
            "bilstm": {
                "name": "BiLSTM + Self-Attention",
                "architecture": "2-Layer Bidirectional LSTM (128 hidden) + Self-Attention Pooling",
                **bilstm_info,
                "test_metrics": bilstm_metrics,
            },
            "bert": {
                "name": "BERT-Mini (Transfer Learning)",
                "architecture": "google/bert_uncased_L-4_H-256_A-4 (4 Transformer Layers, 256 hidden, 4 heads)",
                **bert_info,
                "test_metrics": bert_metrics,
            },
            "ensemble": {
                "name": "Weighted Soft-Voting Ensemble",
                "architecture": f"{int(best_alpha*100)}% BERT-Mini + {int((1-best_alpha)*100)}% BiLSTM",
                "test_metrics": ens_metrics,
            },
        },
        "disagreement_samples": diff_cases,
    }

    with open(MODELS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    generate_evaluation_plots(results)

    print("\n" + "=" * 65, flush=True)
    print("RINGKASAN HASIL EVALUASI PADA TEST SET (n=3,750)", flush=True)
    print("=" * 65, flush=True)
    for k in ["bilstm", "bert", "ensemble"]:
        m = results["models"][k]["test_metrics"]
        print(
            f"{results['models'][k]['name']:32s} | "
            f"Acc: {m['accuracy']*100:6.2f}% | Prec: {m['precision']*100:6.2f}% | "
            f"Rec: {m['recall']*100:6.2f}% | F1: {m['f1_score']*100:6.2f}% | AUC: {m['roc_auc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
