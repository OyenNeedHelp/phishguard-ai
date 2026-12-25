"""
PhishGuard AI — Dataset & Pretrained Model Downloader
Mengunduh dataset email phishing (>= 20.000 data) dari HuggingFace Hub
dan bobot pre-trained BERT (prajjwal1/bert-mini) untuk pelatihan lokal.
"""

import json
import os
import re
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, BertForSequenceClassification

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_DATASETS = [
    "cybersectony/PhishingEmailDetectionv2.0",
    "puyang2025/seven-phishing-email-datasets",
    "it4lia/PhishingEmailCuratedDatasets_Cleaned",
    "zefang-liu/phishing-email-dataset",
]


def basic_clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame | None:
    cols_lower = {c.lower(): c for c in df.columns}
    print("  Columns:", list(df.columns), "| Shape:", df.shape)

    # Cari kolom teks
    text_col = None
    subject_col = None
    body_col = None
    for k in ["subject"]:
        if k in cols_lower:
            subject_col = cols_lower[k]
    for k in ["body", "email text", "email_text", "text", "content", "message", "email"]:
        if k in cols_lower:
            body_col = cols_lower[k]
            break

    if subject_col and body_col and subject_col != body_col:
        texts = (
            df[subject_col].fillna("").astype(str)
            + " "
            + df[body_col].fillna("").astype(str)
        )
    elif body_col:
        texts = df[body_col].fillna("").astype(str)
    else:
        # fallback: ambil kolom string terpanjang
        str_cols = [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype) == "str"]
        if not str_cols:
            return None
        text_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())
        texts = df[text_col].fillna("").astype(str)

    # Cari kolom label
    label_col = None
    for k in ["label", "email type", "email_type", "class", "target", "is_phishing", "spam", "category"]:
        if k in cols_lower:
            label_col = cols_lower[k]
            break
    if label_col is None:
        return None

    raw_labels = df[label_col]
    print("  Raw label counts:", raw_labels.value_counts(dropna=False).head(10).to_dict())

    def map_label(val):
        if pd.isna(val):
            return None
        s = str(val).strip().lower()
        if s in {"1", "1.0", "true", "phishing", "phishing email", "spam", "malicious", "phish", "fraud"}:
            return 1
        if s in {"0", "0.0", "false", "safe", "safe email", "ham", "legitimate", "benign", "normal", "not phishing"}:
            return 0
        return None

    labels = raw_labels.map(map_label)
    out = pd.DataFrame({"text": texts.map(basic_clean_text), "label": labels})
    out = out.dropna(subset=["label"])
    out["label"] = out["label"].astype(int)
    # Buang teks terlalu pendek (< 15 karakter) dan duplikat
    out = out[out["text"].str.len() >= 15].drop_duplicates(subset=["text"]).reset_index(drop=True)
    return out


def download_best_dataset():
    for repo_id in CANDIDATE_DATASETS:
        print(f"\n[INFO] Mencoba mengunduh dataset: {repo_id} ...")
        try:
            ds = load_dataset(repo_id)
            frames = []
            for split_name in ds.keys():
                frames.append(ds[split_name].to_pandas())
            raw_df = pd.concat(frames, ignore_index=True)
            orig_count = len(raw_df)
            clean_df = normalize_dataframe(raw_df)
            if clean_df is None or len(clean_df) < 20000:
                print(f"  [SKIP] Data bersih hanya {0 if clean_df is None else len(clean_df)} baris (< 20.000).")
                continue

            class_counts = clean_df["label"].value_counts().to_dict()
            if 0 not in class_counts or 1 not in class_counts:
                print("  [SKIP] Tidak memiliki kedua kelas (0 dan 1).")
                continue

            # Jika terlalu besar (> 30.000), ambil stratified sample 25.000 baris agar tetap >= 20.000
            # namun pelatihan lokal BiLSTM + BERT efisien dan cepat
            final_df = clean_df
            sampled = False
            if len(clean_df) > 25000:
                from sklearn.model_selection import train_test_split
                final_df, _ = train_test_split(
                    clean_df,
                    train_size=25000,
                    stratify=clean_df["label"],
                    random_state=42,
                )
                final_df = final_df.reset_index(drop=True)
                sampled = True

            csv_path = DATA_DIR / "phishing_emails.csv"
            final_df.to_csv(csv_path, index=False)

            # Simpan juga 20 contoh email (10 aman, 10 phishing) untuk demo di Streamlit
            sample_safe = final_df[final_df["label"] == 0].sample(10, random_state=42)
            sample_phish = final_df[final_df["label"] == 1].sample(10, random_state=42)
            sample_df = pd.concat([sample_safe, sample_phish]).sample(frac=1, random_state=42).reset_index(drop=True)
            sample_df.to_csv(DATA_DIR / "sample_emails.csv", index=False)

            meta = {
                "source_platform": "HuggingFace Hub",
                "dataset_id": repo_id,
                "dataset_url": f"https://huggingface.co/datasets/{repo_id}",
                "original_rows": int(orig_count),
                "cleaned_unique_rows": int(len(clean_df)),
                "used_rows": int(len(final_df)),
                "stratified_sampled": sampled,
                "class_distribution": {
                    "safe_0": int((final_df["label"] == 0).sum()),
                    "phishing_1": int((final_df["label"] == 1).sum()),
                },
            }
            with open(DATA_DIR / "dataset_meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            print(f"[OK] Berhasil menyimpan {len(final_df)} baris ke {csv_path}")
            print(f"     Distribusi kelas: {meta['class_distribution']}")
            return meta
        except Exception as e:
            print(f"  [WARN] Gagal memuat {repo_id}: {e}")
    raise RuntimeError("Tidak ada dataset kandidat yang memenuhi syarat >= 20.000 data.")


def download_pretrained_bert():
    model_name = "google/bert_uncased_L-4_H-256_A-4"
    save_dir = MODELS_DIR / "bert_mini_pretrained"
    print(f"\n[INFO] Mengunduh pre-trained BERT-Mini ({model_name}) ke {save_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    tokenizer.save_pretrained(save_dir)
    model.save_pretrained(save_dir)
    print(f"[OK] Pre-trained {model_name} berhasil disimpan lokal.")


if __name__ == "__main__":
    download_best_dataset()
    download_pretrained_bert()
