import streamlit as st
import pandas as pd
import plotly.express as px
import os
import json

st.set_page_config(
    page_title="Evaluasi Model",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS_PATH = os.path.join(BASE_DIR, "assets", "style.css")
EVAL_PATH = os.path.join(BASE_DIR, "assets", "evaluation_results.json")


def load_css(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.error(f"File CSS tidak ditemukan: {path}")


@st.cache_data
def load_evaluation_results(file_path, modified_time):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_classification_report_df(report_dict):
    rows = []

    for cls_name in ["Legitimate", "Phishing"]:
        if cls_name in report_dict:
            rows.append({
                "Kelas": cls_name,
                "Precision": f"{report_dict[cls_name]['precision']:.6f}",
                "Recall": f"{report_dict[cls_name]['recall']:.6f}",
                "F1-Score": f"{report_dict[cls_name]['f1-score']:.6f}",
                "Support": f"{int(report_dict[cls_name]['support'])}",
            })

    rows.append({
        "Kelas": "",
        "Precision": "",
        "Recall": "",
        "F1-Score": "",
        "Support": "",
    })

    if "accuracy" in report_dict:
        support_acc = int(report_dict["macro avg"]["support"]) if "macro avg" in report_dict else ""
        rows.append({
            "Kelas": "accuracy",
            "Precision": "",
            "Recall": "",
            "F1-Score": f"{report_dict['accuracy']:.6f}",
            "Support": f"{support_acc}",
        })

    if "macro avg" in report_dict:
        rows.append({
            "Kelas": "macro avg",
            "Precision": f"{report_dict['macro avg']['precision']:.6f}",
            "Recall": f"{report_dict['macro avg']['recall']:.6f}",
            "F1-Score": f"{report_dict['macro avg']['f1-score']:.6f}",
            "Support": f"{int(report_dict['macro avg']['support'])}",
        })

    if "weighted avg" in report_dict:
        rows.append({
            "Kelas": "weighted avg",
            "Precision": f"{report_dict['weighted avg']['precision']:.6f}",
            "Recall": f"{report_dict['weighted avg']['recall']:.6f}",
            "F1-Score": f"{report_dict['weighted avg']['f1-score']:.6f}",
            "Support": f"{int(report_dict['weighted avg']['support'])}",
        })

    return pd.DataFrame(rows)


def plot_confusion_matrix(cm, model_name):
    df_cm = pd.DataFrame(
        cm,
        index=["Actual Legitimate", "Actual Phishing"],
        columns=["Pred Legitimate", "Pred Phishing"]
    )

    fig = px.imshow(
        df_cm,
        text_auto=".0f",
        aspect="auto",
        title=f"Confusion Matrix - {model_name}"
    )
    fig.update_traces(
        textfont_size=18,
        texttemplate="%{z:.0f}"
    )
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
        coloraxis_showscale=True
    )
    return fig


def render_model_title(title, threshold):
    left, right = st.columns([6, 2])
    with left:
        st.subheader(title)
    with right:
        st.caption(f"Threshold {threshold:.3f}")


def render_metric_native(col, title, value, is_best=False):
    label = f"🏆 {title}" if is_best else title
    help_text = "Nilai lebih tinggi dibanding model pembanding." if is_best else None
    with col:
        with st.container(border=True):
            st.metric(label=label, value=f"{value:.6f}", help=help_text)
            if is_best:
                st.success("Lebih tinggi")


load_css(CSS_PATH)

if os.path.exists(EVAL_PATH):
    eval_results = load_evaluation_results(EVAL_PATH, os.path.getmtime(EVAL_PATH))
else:
    eval_results = None


st.markdown(
    """
    <div class="header-card fade-up" style="margin-bottom:14px;">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:16px;">
        <div>
          <h1 style="margin:0; font-size:34px; font-weight:1000; letter-spacing:-0.03em;">
            Halaman Evaluasi Model
          </h1>
          <div class="muted" style="margin-top:6px;">
            Menampilkan metrik evaluasi dan confusion matrix dari model CNN1D dan XGBoost.
          </div>
        </div>
        <span class="badge">📊 Evaluation Page</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)

if eval_results is None:
    st.error("File evaluation_results.json belum ditemukan di folder assets.")
    st.info("Silakan ekspor ulang hasil evaluasi model terbaru dari notebook ke file evaluation_results.json.")
else:
    if "cnn" not in eval_results or "xgb" not in eval_results:
        st.error("Struktur evaluation_results.json tidak sesuai. Pastikan memiliki key 'cnn' dan 'xgb'.")
    else:
        cnn_data = eval_results["cnn"]
        xgb_data = eval_results["xgb"]

        cnn_report = cnn_data["classification_report"]
        xgb_report = xgb_data["classification_report"]

        cnn_threshold = float(cnn_data.get("threshold", 0.5))
        xgb_threshold = float(xgb_data.get("threshold", 0.5))

        with st.sidebar:
            st.markdown("## 📊 Evaluasi Model")
            st.caption("Halaman ini menampilkan hasil evaluasi model hasil training terbaru.")

            st.markdown("## Threshold Model")
            st.caption(f"• CNN 1D: {cnn_threshold:.3f}")
            st.caption(f"• XGBoost: {xgb_threshold:.3f}")

            st.markdown("## Metrik yang ditampilkan")
            st.caption("• Accuracy")
            st.caption("• Precision Phishing")
            st.caption("• Recall Phishing")
            st.caption("• F1-Score Phishing")
            st.caption("• Confusion Matrix")

        st.success("Hasil evaluasi berhasil dimuat dari evaluation_results.json.")

        st.markdown("## Ringkasan Metrik Utama")

        cnn_acc = float(cnn_data["accuracy"])
        cnn_prec = float(cnn_report["Phishing"]["precision"])
        cnn_rec = float(cnn_report["Phishing"]["recall"])
        cnn_f1 = float(cnn_report["Phishing"]["f1-score"])

        xgb_acc = float(xgb_data["accuracy"])
        xgb_prec = float(xgb_report["Phishing"]["precision"])
        xgb_rec = float(xgb_report["Phishing"]["recall"])
        xgb_f1 = float(xgb_report["Phishing"]["f1-score"])

        # CNN block
        render_model_title("CNN 1D", cnn_threshold)
        c1, c2, c3, c4 = st.columns(4, gap="large")
        render_metric_native(c1, "Accuracy", cnn_acc, cnn_acc > xgb_acc)
        render_metric_native(c2, "Precision Phishing", cnn_prec, cnn_prec > xgb_prec)
        render_metric_native(c3, "Recall Phishing", cnn_rec, cnn_rec > xgb_rec)
        render_metric_native(c4, "F1-Score Phishing", cnn_f1, cnn_f1 > xgb_f1)

        st.write("")

        # XGB block
        render_model_title("XGBoost", xgb_threshold)
        c5, c6, c7, c8 = st.columns(4, gap="large")
        render_metric_native(c5, "Accuracy", xgb_acc, xgb_acc > cnn_acc)
        render_metric_native(c6, "Precision Phishing", xgb_prec, xgb_prec > cnn_prec)
        render_metric_native(c7, "Recall Phishing", xgb_rec, xgb_rec > cnn_rec)
        render_metric_native(c8, "F1-Score Phishing", xgb_f1, xgb_f1 > cnn_f1)

        winners = []
        winners.append("Accuracy: XGBoost" if xgb_acc > cnn_acc else "Accuracy: CNN 1D")
        winners.append("Precision Phishing: XGBoost" if xgb_prec > cnn_prec else "Precision Phishing: CNN 1D")
        winners.append("Recall Phishing: XGBoost" if xgb_rec > cnn_rec else "Recall Phishing: CNN 1D")
        winners.append("F1-Score Phishing: XGBoost" if xgb_f1 > cnn_f1 else "F1-Score Phishing: CNN 1D")

        st.info("Perbandingan singkat: " + " | ".join(winners))

        st.divider()

        info1, info2 = st.columns(2)
        with info1:
            st.markdown("### Informasi Threshold")
            st.caption(f"Threshold CNN 1D yang digunakan: {cnn_threshold:.3f}")
            st.caption(f"Threshold XGBoost yang digunakan: {xgb_threshold:.3f}")

        with info2:
            st.markdown("### Sumber Evaluasi")
            st.caption(f"Data evaluasi dibaca dari file `{EVAL_PATH}`.")

        tab1, tab2 = st.tabs(["CNN 1D", "XGBoost"])

        with tab1:
            st.markdown("### Classification Report - CNN 1D")
            df_report_cnn = build_classification_report_df(cnn_report)
            st.dataframe(df_report_cnn, use_container_width=True, hide_index=True)

            st.markdown("### Confusion Matrix - CNN 1D")
            fig_cm_cnn = plot_confusion_matrix(
                cnn_data["confusion_matrix"],
                "CNN 1D"
            )
            st.plotly_chart(fig_cm_cnn, use_container_width=True)

        with tab2:
            st.markdown("### Classification Report - XGBoost")
            df_report_xgb = build_classification_report_df(xgb_report)
            st.dataframe(df_report_xgb, use_container_width=True, hide_index=True)

            st.markdown("### Confusion Matrix - XGBoost")
            fig_cm_xgb = plot_confusion_matrix(
                xgb_data["confusion_matrix"],
                "XGBoost"
            )
            st.plotly_chart(fig_cm_xgb, use_container_width=True)