"""
PhishGuard AI — Web Application (Streamlit)
Deteksi Email Phishing berbasis Deep Learning:
  - Model 1: BiLSTM + Self-Attention
  - Model 2: BERT-Mini Transfer Learning (google/bert_uncased_L-4_H-256_A-4)
  - Model 3: Weighted Soft-Voting Ensemble
"""

import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import PhishGuardEngine
from preprocessing import URGENCY_KEYWORDS

st.set_page_config(
    page_title="PhishGuard AI — Deteksi Email Phishing",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM CSS (Cyber-Security Dark UI)
# ==============================================================================
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #0C4A6E 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 1rem;
        margin: 0 0 0.9rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.45rem;
        margin-bottom: 0.3rem;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC;
    }
    .verdict-danger {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.65), rgba(153, 27, 27, 0.35));
        border: 1px solid #EF4444;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .verdict-safe {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.65), rgba(6, 95, 70, 0.35));
        border: 1px solid #10B981;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .highlight-box {
        background: #0F172A;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        line-height: 1.7;
        font-size: 0.94rem;
        color: #E2E8F0;
        max-height: 260px;
        overflow-y: auto;
    }
    .kw-hit {
        background: rgba(239, 68, 68, 0.28);
        border-bottom: 2px solid #EF4444;
        color: #FECACA;
        padding: 0.05rem 0.28rem;
        border-radius: 4px;
        font-weight: 600;
    }
    .url-hit {
        background: rgba(245, 158, 11, 0.25);
        border-bottom: 2px solid #F59E0B;
        color: #FDE68A;
        padding: 0.05rem 0.28rem;
        border-radius: 4px;
        font-weight: 600;
    }
    .metric-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model Deep Learning (BiLSTM + BERT-Mini)...")
def load_engine() -> PhishGuardEngine:
    return PhishGuardEngine()


def highlight_suspicious_text(raw_text: str) -> str:
    safe_text = html.escape(raw_text)
    # Highlight URLs
    safe_text = re.sub(
        r"(https?://\S+|www\.\S+)",
        r'<span class="url-hit">\1</span>',
        safe_text,
        flags=re.IGNORECASE,
    )
    # Highlight urgency keywords
    for kw in sorted(URGENCY_KEYWORDS, key=len, reverse=True):
        safe_text = re.sub(
            rf"(?i)\b({re.escape(kw)})\b",
            r'<span class="kw-hit">\1</span>',
            safe_text,
        )
    return safe_text.replace("\n", "<br>")


def render_gauge(prob: float, threshold: float):
    score_pct = prob * 100
    bar_color = "#EF4444" if prob >= threshold else "#10B981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score_pct,
            number={"suffix": "%", "font": {"size": 36, "color": "#F8FAFC"}},
            title={"text": "Probabilitas Phishing", "font": {"size": 15, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color},
                "bgcolor": "#1E293B",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, threshold * 100], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#F59E0B", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F1F5F9"},
    )
    return fig


PRESET_EMAILS = {
    "🚨 Phishing — Verifikasi Akun Bank Mendesak": (
        "URGENT: Your Bank Account Has Been Suspended!",
        "Dear Valued Customer,\n\nWe detected unauthorized login activity on your online banking account. "
        "Your account will be permanently locked within 24 hours unless you verify your identity immediately.\n\n"
        "Please click here to confirm your password and billing details:\n"
        "http://secure-bank-verify-login.bit.ly/update-account\n\n"
        "Action required immediately!\nSecurity Department",
    ),
    "🚨 Phishing — Klaim Hadiah / Undian": (
        "CONGRATULATIONS! You are our $500,000 Lottery Winner!!!",
        "Dear Lucky Winner,\n\nYour email address has been selected to receive a $500,000 cash prize! "
        "Claim now before this limited time offer expires. Reply kindly with your full name, bank account, "
        "and credit card number or sign in at http://192.168.45.10/claim-prize to complete your wire transfer.",
    ),
    "✅ Aman — Undangan Rapat Tim Internal": (
        "Agenda Rapat Evaluasi Sprint Minggu Ini",
        "Halo tim,\n\nMengingatkan jadwal rapat evaluasi sprint besok hari Kamis pukul 10.00 WIB di ruang meeting lantai 3. "
        "Silakan siapkan progres masing-masing modul dan kendala yang dihadapi selama pengerjaan minggu ini.\n\n"
        "Terima kasih,\nBudi - Project Manager",
    ),
    "✅ Aman — Konfirmasi Jadwal Bimbingan Akademik": (
        "Re: Jadwal Diskusi Proyek Pembelajaran Mesin",
        "Hi Sarah,\n\nThanks for sending over the draft notebook and evaluation summary. "
        "The preprocessing pipeline looks clean and the F1-score comparison is clear. "
        "Let us meet at the lab tomorrow afternoon around 2 PM to review the final slides together.\n\nBest regards,\nDr. Hendra",
    ),
}


def main():
    engine = load_engine()
    eval_data = engine.eval_results

    # ==========================================================================
    # SIDEBAR
    # ==========================================================================
    with st.sidebar:
        st.markdown("## 🛡️ PhishGuard AI")
        st.caption("Deep Learning Phishing Email Detector")
        st.divider()

        model_label = st.radio(
            "Model Aktif untuk Deteksi:",
            [
                "Soft-Voting Ensemble (Rekomendasi)",
                "BERT-Mini (Transfer Learning)",
                "BiLSTM + Self-Attention",
            ],
            index=0,
        )
        model_map = {
            "Soft-Voting Ensemble (Rekomendasi)": "ensemble",
            "BERT-Mini (Transfer Learning)": "bert",
            "BiLSTM + Self-Attention": "bilstm",
        }
        model_choice = model_map[model_label]

        threshold = st.slider(
            "Ambang Batas Keputusan (Threshold)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Email dengan probabilitas >= threshold akan diklasifikasikan sebagai Phishing.",
        )

        st.divider()
        st.markdown("### 📌 Ringkasan Proyek")
        ds_rows = eval_data.get("dataset", {}).get("used_rows", 25000)
        st.markdown(
            f"""
            - **Tipe Data:** Teks Email (`{ds_rows:,}` data)
            - **Model 1:** BiLSTM + Self-Attention
            - **Model 2:** BERT-Mini (Transfer Learning)
            - **Ensemble:** `{int(engine.w_bert*100)}%` BERT + `{int(engine.w_bilstm*100)}%` BiLSTM
            """
        )
        if eval_data:
            ens_m = eval_data["models"]["ensemble"]["test_metrics"]
            st.success(
                f"**Test Accuracy (Ensemble):** {ens_m['accuracy']*100:.2f}%\n\n"
                f"**Test F1-Score:** {ens_m['f1_score']*100:.2f}% | **AUC:** {ens_m['roc_auc']:.4f}"
            )
        st.markdown(
            "[🔗 Repositori GitHub](https://github.com/OyenNeedHelp/phishguard-ai)"
        )

    # ==========================================================================
    # HERO BANNER
    # ==========================================================================
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">🛡️ PhishGuard AI — Deteksi Email Phishing</div>
            <div class="hero-sub">
                Sistem analisis keamanan email berbasis <b>Deep Learning</b> yang menggabungkan arsitektur
                <b>BiLSTM + Self-Attention</b> dan <b>BERT-Mini Transfer Learning</b> melalui <b>Weighted Soft-Voting Ensemble</b>.
            </div>
            <span class="badge">📄 Data Teks (25.000 Email)</span>
            <span class="badge">🧠 BiLSTM + Self-Attention</span>
            <span class="badge">🤖 BERT-Mini Transformer</span>
            <span class="badge">⚡ Soft-Voting Ensemble</span>
            <span class="badge">🔎 Explainable Risk Indicators</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Deteksi Email (Single Scan)",
        "📂 Batch Scan (Upload CSV)",
        "📊 Evaluasi & Perbandingan Model",
        "🧠 Arsitektur & Dokumentasi",
    ])

    # ==========================================================================
    # TAB 1: SINGLE EMAIL SCAN
    # ==========================================================================
    with tab1:
        st.subheader("Analisis Keamanan Email secara Real-Time")
        st.caption("Pilih contoh email preset atau tempelkan isi email yang ingin dianalisis.")

        preset_col, _ = st.columns([2, 1])
        with preset_col:
            preset_choice = st.selectbox(
                "Muat Contoh Email (Opsional):",
                ["-- Input Manual --"] + list(PRESET_EMAILS.keys()),
            )

        default_subj, default_body = ("", "")
        if preset_choice != "-- Input Manual --":
            default_subj, default_body = PRESET_EMAILS[preset_choice]

        subject_input = st.text_input("Subject Email (Opsional):", value=default_subj, placeholder="Contoh: URGENT: Verify your account immediately")
        body_input = st.text_area(
            "Isi / Body Email:",
            value=default_body,
            height=190,
            placeholder="Tempelkan isi email lengkap di sini...",
        )

        analyze_btn = st.button("🛡️ Analisis Email Sekarang", type="primary", use_container_width=True)

        if analyze_btn:
            full_text = f"{subject_input} {body_input}".strip()
            if len(full_text) < 5:
                st.warning("Silakan masukkan teks email minimal 5 karakter untuk dianalisis.")
            else:
                with st.spinner("Menjalankan inferensi BiLSTM + BERT-Mini..."):
                    res = engine.analyze_email(full_text, model_choice=model_choice, threshold=threshold)

                # Verdict Card
                if res["is_phishing"]:
                    st.markdown(
                        f"""
                        <div class="verdict-danger">
                            <h3 style="margin:0;color:#FCA5A5;">🚨 TERDETEKSI PHISHING — {res['risk_level']}</h3>
                            <p style="margin:0.4rem 0 0 0;color:#FEE2E2;">
                                Model aktif (<b>{model_label}</b>) menilai email ini memiliki probabilitas phishing
                                sebesar <b>{res['active_prob']*100:.2f}%</b> (ambang batas: {threshold*100:.0f}%).
                                Hindari mengklik tautan atau memberikan informasi sensitif!
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="verdict-safe">
                            <h3 style="margin:0;color:#6EE7B7;">✅ EMAIL AMAN (LEGITIMATE) — {res['risk_level']}</h3>
                            <p style="margin:0.4rem 0 0 0;color:#D1FAE5;">
                                Model aktif (<b>{model_label}</b>) menilai probabilitas phishing hanya
                                sebesar <b>{res['active_prob']*100:.2f}%</b> (di bawah ambang batas {threshold*100:.0f}%).
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                col_g, col_m = st.columns([1, 1.35])
                with col_g:
                    st.plotly_chart(render_gauge(res["active_prob"], threshold), use_container_width=True)

                with col_m:
                    st.markdown("#### Perbandingan Probabilitas Antar Model")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("BiLSTM + Attn", f"{res['bilstm_prob']*100:.2f}%", "Phishing" if res["bilstm_prob"] >= threshold else "Safe")
                    c2.metric("BERT-Mini", f"{res['bert_prob']*100:.2f}%", "Phishing" if res["bert_prob"] >= threshold else "Safe")
                    c3.metric("Ensemble", f"{res['ensemble_prob']*100:.2f}%", "Phishing" if res["ensemble_prob"] >= threshold else "Safe")

                    bar_fig = go.Figure(
                        go.Bar(
                            x=["BiLSTM + Attention", "BERT-Mini", "Soft-Voting Ensemble"],
                            y=[res["bilstm_prob"] * 100, res["bert_prob"] * 100, res["ensemble_prob"] * 100],
                            marker_color=["#3B82F6", "#8B5CF6", "#10B981"],
                            text=[f"{res['bilstm_prob']*100:.1f}%", f"{res['bert_prob']*100:.1f}%", f"{res['ensemble_prob']*100:.1f}%"],
                            textposition="auto",
                        )
                    )
                    bar_fig.add_hline(y=threshold * 100, line_dash="dash", line_color="#F59E0B", annotation_text="Threshold")
                    bar_fig.update_layout(
                        height=190,
                        yaxis=dict(range=[0, 108], title="Prob (%)"),
                        margin=dict(l=10, r=10, t=15, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "#E2E8F0"},
                    )
                    st.plotly_chart(bar_fig, use_container_width=True)

                # Explainability Section
                st.divider()
                st.markdown("#### 🔎 Explainable Phishing Indicators")
                ind = res["indicators"]
                ic1, ic2, ic3, ic4 = st.columns(4)
                ic1.metric("Jumlah Tautan (URL)", ind["url_count"])
                ic2.metric("Frasa Pemicu Urgensi", len(ind["matched_keywords"]))
                ic3.metric("Rasio Huruf Kapital", f"{ind['upper_ratio']*100:.1f}%")
                ic4.metric("Jumlah Kata", ind["word_count"])

                exp_c1, exp_c2 = st.columns([1, 1.3])
                with exp_c1:
                    st.markdown("**Sinyal Risiko Terdeteksi:**")
                    if ind["risk_flags"]:
                        for flag in ind["risk_flags"]:
                            st.markdown(f"- ⚠️ {flag}")
                    else:
                        st.markdown("- ✅ Tidak ditemukan pola heuristik phishing mencolok.")
                    if ind["matched_keywords"]:
                        st.markdown("**Kata Kunci Terdeteksi:** " + ", ".join(f"`{k}`" for k in ind["matched_keywords"][:12]))

                with exp_c2:
                    st.markdown("**Sorotan Teks (Merah = Frasa Urgensi, Kuning = Tautan):**")
                    st.markdown(
                        f'<div class="highlight-box">{highlight_suspicious_text(full_text)}</div>',
                        unsafe_allow_html=True,
                    )

    # ==========================================================================
    # TAB 2: BATCH SCAN
    # ==========================================================================
    with tab2:
        st.subheader("Deteksi Massal Email dari File CSV")
        st.caption("Unggah file CSV berisi kumpulan email, atau gunakan 20 sampel email bawaan dari dataset.")

        bcol1, bcol2 = st.columns([2, 1])
        with bcol1:
            uploaded_file = st.file_uploader("Unggah File CSV:", type=["csv"])
        with bcol2:
            st.write("")
            st.write("")
            use_sample = st.button("📋 Gunakan 20 Sampel Dataset", use_container_width=True)

        batch_df = None
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
        elif use_sample and (DATA_DIR / "sample_emails.csv").exists():
            batch_df = pd.read_csv(DATA_DIR / "sample_emails.csv")

        if batch_df is not None:
            text_cols = [c for c in batch_df.columns if batch_df[c].dtype == "object" or str(batch_df[c].dtype) == "str"]
            if not text_cols:
                st.error("File CSV tidak memiliki kolom teks.")
            else:
                default_idx = text_cols.index("text") if "text" in text_cols else 0
                selected_col = st.selectbox("Pilih Kolom Teks Email:", text_cols, index=default_idx)
                max_rows = min(len(batch_df), 200)
                if len(batch_df) > 200:
                    st.info(f"Menampilkan dan memindai {max_rows} baris pertama agar tetap responsif.")
                scan_df = batch_df.head(max_rows).copy()

                with st.spinner(f"Memindai {len(scan_df)} email dengan BiLSTM & BERT-Mini..."):
                    preds = engine.predict_batch(scan_df[selected_col].fillna("").astype(str).tolist())

                scan_df["BiLSTM_Prob"] = [round(p["bilstm_prob"], 4) for p in preds]
                scan_df["BERT_Prob"] = [round(p["bert_prob"], 4) for p in preds]
                scan_df["Ensemble_Prob"] = [round(p["ensemble_prob"], 4) for p in preds]
                active_key = {"ensemble": "Ensemble_Prob", "bert": "BERT_Prob", "bilstm": "BiLSTM_Prob"}[model_choice]
                scan_df["Prediksi"] = scan_df[active_key].apply(lambda x: "Phishing" if x >= threshold else "Safe")

                n_phish = int((scan_df["Prediksi"] == "Phishing").sum())
                n_safe = int((scan_df["Prediksi"] == "Safe").sum())

                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Total Email Dipindai", len(scan_df))
                mc2.metric("Phishing Terdeteksi", n_phish)
                mc3.metric("Email Aman", n_safe)
                mc4.metric("Rasio Ancaman", f"{(n_phish / len(scan_df) * 100):.1f}%")

                st.dataframe(scan_df, use_container_width=True, height=340)
                st.download_button(
                    "⬇️ Unduh Hasil Batch Scan (.csv)",
                    data=scan_df.to_csv(index=False).encode("utf-8"),
                    file_name="phishguard_batch_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # ==========================================================================
    # TAB 3: EVALUASI & PERBANDINGAN MODEL
    # ==========================================================================
    with tab3:
        st.subheader("Evaluasi & Perbandingan Performa Model Deep Learning")
        if not eval_data:
            st.warning("File `models/evaluation_results.json` belum ditemukan. Jalankan `python src/train_models.py`.")
        else:
            split = eval_data["split"]
            st.info(
                f"**Sumber Dataset:** `{eval_data['dataset']['dataset_id']}` ({eval_data['dataset']['source_platform']}) — "
                f"Total digunakan: **{eval_data['dataset']['used_rows']:,} email** "
                f"(Train: {split['train']:,} | Validation: {split['val']:,} | Test: {split['test']:,})"
            )

            # Summary Table
            rows = []
            for k in ["bilstm", "bert", "ensemble"]:
                m_obj = eval_data["models"][k]
                tm = m_obj["test_metrics"]
                rows.append({
                    "Model": m_obj["name"],
                    "Accuracy (%)": round(tm["accuracy"] * 100, 2),
                    "Precision (%)": round(tm["precision"] * 100, 2),
                    "Recall (%)": round(tm["recall"] * 100, 2),
                    "F1-Score (%)": round(tm["f1_score"] * 100, 2),
                    "ROC-AUC": round(tm["roc_auc"], 4),
                    "Parameter": f"{m_obj.get('params', '-'):,}" if isinstance(m_obj.get("params"), int) else "Gabungan",
                    "Waktu Latih": f"{m_obj['train_time_sec']:.1f} s" if isinstance(m_obj.get("train_time_sec"), (int, float)) else "Gabungan",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Interactive Plotly Comparison + ROC
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                metrics_keys = ["accuracy", "precision", "recall", "f1_score"]
                metrics_lbl = ["Accuracy", "Precision", "Recall", "F1-Score"]
                fig_bar = go.Figure()
                for k, color in [("bilstm", "#3B82F6"), ("bert", "#8B5CF6"), ("ensemble", "#10B981")]:
                    fig_bar.add_trace(
                        go.Bar(
                            name=eval_data["models"][k]["name"],
                            x=metrics_lbl,
                            y=[eval_data["models"][k]["test_metrics"][mk] * 100 for mk in metrics_keys],
                            marker_color=color,
                        )
                    )
                fig_bar.update_layout(
                    title="Perbandingan Metrik pada Test Set (%)",
                    barmode="group",
                    yaxis=dict(range=[85, 101]),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#E2E8F0"},
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with pcol2:
                fig_roc = go.Figure()
                for k, color in [("bilstm", "#3B82F6"), ("bert", "#8B5CF6"), ("ensemble", "#10B981")]:
                    rc = eval_data["models"][k]["test_metrics"]["roc_curve"]
                    auc_v = eval_data["models"][k]["test_metrics"]["roc_auc"]
                    fig_roc.add_trace(
                        go.Scatter(
                            x=rc["fpr"],
                            y=rc["tpr"],
                            mode="lines",
                            name=f"{eval_data['models'][k]['name']} (AUC={auc_v:.4f})",
                            line=dict(color=color, width=2.5),
                        )
                    )
                fig_roc.add_trace(
                    go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#64748B"))
                )
                fig_roc.update_layout(
                    title="Kurva ROC (Receiver Operating Characteristic)",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#E2E8F0"},
                    legend=dict(orientation="h", yanchor="bottom", y=-0.3),
                )
                st.plotly_chart(fig_roc, use_container_width=True)

            # Static high-res plots from assets
            st.markdown("#### Confusion Matrix & Kurva Pelatihan")
            g1, g2 = st.columns(2)
            if (ASSETS_DIR / "confusion_matrices.png").exists():
                g1.image(str(ASSETS_DIR / "confusion_matrices.png"), caption="Confusion Matrix pada Test Set", use_container_width=True)
            if (ASSETS_DIR / "training_curves.png").exists():
                g2.image(str(ASSETS_DIR / "training_curves.png"), caption="Kurva Loss & Accuracy selama Pelatihan", use_container_width=True)

            # Disagreement Analysis
            diffs = eval_data.get("disagreement_samples", [])
            if diffs:
                st.markdown("#### 🔬 Analisis Kasus Perbedaan Prediksi (BiLSTM vs BERT-Mini)")
                st.caption("Contoh email dari Test Set di mana BiLSTM dan BERT-Mini menghasilkan prediksi berbeda:")
                diff_df = pd.DataFrame(diffs)
                diff_df["true_label"] = diff_df["true_label"].map({0: "Safe", 1: "Phishing"})
                diff_df["bilstm_pred"] = diff_df["bilstm_pred"].map({0: "Safe", 1: "Phishing"})
                diff_df["bert_pred"] = diff_df["bert_pred"].map({0: "Safe", 1: "Phishing"})
                diff_df["ensemble_pred"] = diff_df["ensemble_pred"].map({0: "Safe", 1: "Phishing"})
                st.dataframe(diff_df, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 4: ARSITEKTUR & DOKUMENTASI
    # ==========================================================================
    with tab4:
        st.subheader("Arsitektur Sistem & Metodologi PhishGuard AI")
        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            st.markdown(
                """
                #### 1. BiLSTM + Self-Attention
                - **Tipe:** Recurrent Neural Network (Deep Learning dari awal)
                - **Tokenisasi:** Word-level Tokenizer (`max_vocab=20.000`, `max_len=160`)
                - **Arsitektur:** Embedding (128d) → 2-Layer Bidirectional LSTM (128 hidden × 2) → Self-Attention Pooling → Dense Classifier
                - **Keunggulan:** Cepat, ringan, menangkap pola urutan kata dan frasa khas phishing secara dua arah.
                """
            )
        with ac2:
            st.markdown(
                """
                #### 2. BERT-Mini (Transfer Learning)
                - **Tipe:** Pre-trained Transformer (`google/bert_uncased_L-4_H-256_A-4`)
                - **Tokenisasi:** WordPiece Subword Tokenizer (`max_len=128`)
                - **Arsitektur:** 4 Transformer Encoder Layers, 256 hidden size, 4 Multi-Head Self-Attention heads + Classification Head
                - **Keunggulan:** Memahami konteks semantik mendalam dan variasi ejaan/kata baru (*out-of-vocabulary*) berkat *subword tokenization*.
                """
            )
        with ac3:
            st.markdown(
                """
                #### 3. Weighted Soft-Voting Ensemble
                - **Strategi:** Menggabungkan probabilitas terkalibrasi dari BERT-Mini dan BiLSTM:
                  $$P_{\\text{ens}} = \\alpha \\cdot P_{\\text{BERT}} + (1 - \\alpha) \\cdot P_{\\text{BiLSTM}}$$
                - **Tuning Bobot:** $\\alpha$ dioptimalkan pada **Validation Set** untuk memaksimalkan F1-Score tanpa kebocoran data (*data leakage*).
                - **Keunggulan:** Mengurangi *variance* kesalahan individu model dan meningkatkan stabilitas prediksi.
                """
            )

        if (ASSETS_DIR / "eda_distribution.png").exists():
            st.markdown("#### Exploratory Data Analysis (EDA)")
            st.image(str(ASSETS_DIR / "eda_distribution.png"), caption="Distribusi Kelas & Panjang Kata Dataset", use_container_width=True)


if __name__ == "__main__":
    main()
