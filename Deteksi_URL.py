import os
import re
from urllib.parse import urlparse

import pandas as pd
import plotly.express as px
import streamlit as st

from pipeline_impl import predict_both_models


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Deteksi URL",
    page_icon="🔎",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(BASE_DIR, "assets", "style.css")

# =========================================================
# THRESHOLD TERBARU
# =========================================================
CNN_THRESHOLD = 0.436
XGB_THRESHOLD = 0.298


# =========================================================
# LOAD CSS
# =========================================================
def load_css(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.error(f"File CSS tidak ditemukan: {path}")


load_css(CSS_PATH)


# =========================================================
# SESSION STATE
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "saved_result" not in st.session_state:
    st.session_state.saved_result = None

if "url_prefill" not in st.session_state:
    st.session_state.url_prefill = ""

if "saved_url" not in st.session_state:
    st.session_state.saved_url = ""

if "is_detecting" not in st.session_state:
    st.session_state.is_detecting = False

if "view_mode" not in st.session_state:
    st.session_state.view_mode = "form"


# =========================================================
# HELPERS
# =========================================================
def is_valid_url_input(raw_url: str):
    value = raw_url.strip()

    if not value:
        return False, "", "URL tidak boleh kosong."

    if " " in value:
        return False, "", "Input tidak valid. Masukkan URL lengkap, bukan kata atau kalimat biasa."

    if value.isdigit():
        return False, "", "Input tidak valid. Masukkan URL lengkap, bukan hanya angka."

    if not re.match(r"^https?://", value, flags=re.IGNORECASE):
        return False, "", "Input harus berupa URL lengkap dan diawali http:// atau https://"

    if re.search(r"[<>{}\"'|\\^`]", value):
        return False, "", "Input tidak valid. URL mengandung karakter yang tidak diperbolehkan."

    parsed = urlparse(value)

    if parsed.scheme.lower() not in ("http", "https"):
        return False, "", "URL hanya boleh menggunakan protokol http atau https."

    host = parsed.netloc.strip().lower()
    if not host:
        return False, "", "Input tidak valid. Host/domain URL tidak ditemukan."

    host_no_port = host.split(":")[0]

    if host_no_port in ("", "localhost"):
        return False, "", "Input tidak valid. Masukkan URL website yang benar."

    ip_pattern = r"^(?:\d{1,3}\.){3}\d{1,3}$"
    if re.fullmatch(ip_pattern, host_no_port):
        parts = host_no_port.split(".")
        if all(part.isdigit() and 0 <= int(part) <= 255 for part in parts):
            return True, value, ""
        return False, "", "Input tidak valid. Format alamat IP tidak benar."

    domain_pattern = r"^(?=.{1,253}$)(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,63}$"
    if not re.fullmatch(domain_pattern, host_no_port):
        return False, "", "Input tidak valid. Masukkan URL lengkap yang benar, misalnya https://example.com"

    return True, value, ""


def go_to_form():
    st.session_state.view_mode = "form"
    st.session_state.url_prefill = ""


def go_to_result():
    if st.session_state.saved_result is not None:
        st.session_state.last_result = st.session_state.saved_result
        st.session_state.url_prefill = st.session_state.saved_url
        st.session_state.view_mode = "result"


def verdict_html(model_name: str, prob: float, thr: float, label: str) -> str:
    is_phish = label.lower() == "phishing"
    verdict_cls = "verdict-high" if is_phish else "verdict-low"
    badge_text = "HIGH RISK" if is_phish else "LOW RISK"

    badge_style = (
        "background: rgba(239,68,68,.18); border:1px solid rgba(239,68,68,.45); color:#7F1D1D;"
        if is_phish else
        "background: rgba(34,197,94,.18); border:1px solid rgba(34,197,94,.45); color:#166534;"
    )

    return f"""
    <div class="card fade-up">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:12px;">
        <div>
          <div class="muted">Model</div>
          <div style="font-size:18px; font-weight:900;">{model_name}</div>
        </div>
        <span class="badge" style="{badge_style}">{badge_text}</span>
      </div>

      <div style="margin-top:10px;">
        <div class="muted">Skor Probabilitas Kelas Phishing</div>
        <div class="big">{prob:.6f}</div>
      </div>

      <div style="display:flex; gap:10px; margin-top:8px; align-items:center;">
        <div class="muted">Threshold:</div>
        <span class="badge">{thr:.3f}</span>
      </div>

      <div style="margin-top:12px;" class="{verdict_cls}">
        {label}
      </div>
    </div>
    """


def plot_horizontal_bar(df_plot, x_col, y_col, title):
    fig = px.bar(
        df_plot,
        x=x_col,
        y=y_col,
        orientation="h",
        title=title,
        labels={x_col: x_col, y_col: "feature"}
    )
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
        yaxis=dict(categoryorder="total ascending")
    )
    return fig


def rename_columns_for_display(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "rank": "Peringkat",
        "feature": "Nama Fitur",
        "spearman_corr": "Korelasi Spearman",
        "abs_weight": "Bobot Absolut",
        "p_value": "P-Value",
        "selected": "Terpilih",
        "value": "Nilai Fitur",
        "direction": "Arah Kecenderungan",
        "local_contribution_score": "Skor Kontribusi Lokal",
    }
    return df.rename(columns=rename_map)


def prepare_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    existing_cols = [c for c in cols if c in df.columns]
    df_show = df[existing_cols].copy()

    if "selected" in df_show.columns:
        df_show["selected"] = df_show["selected"].map(
            lambda x: "Ya" if str(x).lower() in ("true", "1", "yes") else "Tidak"
        )

    return rename_columns_for_display(df_show)


def get_model_summary_text(cnn_label: str, xgb_label: str) -> tuple[str, str]:
    cnn_label = str(cnn_label).strip().lower()
    xgb_label = str(xgb_label).strip().lower()

    if cnn_label == "legitimate" and xgb_label == "legitimate":
        return (
            "success",
            "Kedua model memberikan prediksi yang sama, yaitu **legitimate**. "
            "Hal ini menunjukkan bahwa secara umum karakteristik URL lebih dominan menyerupai pola legitimate."
        )

    if cnn_label == "phishing" and xgb_label == "phishing":
        return (
            "error",
            "Kedua model memberikan prediksi yang sama, yaitu **phishing**. "
            "Hal ini menunjukkan bahwa secara umum karakteristik URL lebih dominan menyerupai pola phishing."
        )

    if cnn_label == "legitimate" and xgb_label == "phishing":
        return (
            "warning",
            "CNN 1D dan XGBoost memberikan keputusan yang berbeda. "
            "Hal ini menunjukkan bahwa URL memiliki **karakteristik campuran**, "
            "di mana sebagian fitur memberi sinyal ke arah legitimate, "
            "sementara sebagian fitur lain memberi sinyal ke arah phishing."
        )

    if cnn_label == "phishing" and xgb_label == "legitimate":
        return (
            "warning",
            "CNN 1D dan XGBoost memberikan keputusan yang berbeda. "
            "Hal ini menunjukkan bahwa URL memiliki **karakteristik campuran**, "
            "sehingga masing-masing model menangkap pola fitur yang berbeda."
        )

    return (
        "info",
        "Hasil model telah diperoleh. Silakan lanjutkan ke analisis fitur untuk melihat pola yang paling dominan."
    )


def get_local_feature_summary_text(feature: str, value, abs_weight, direction: str, local_score) -> str:
    direction_raw = str(direction).strip().lower()

    if "legitimate" in direction_raw:
        direction_text = "legitimate"
    elif "phishing" in direction_raw:
        direction_text = "phishing"
    else:
        direction_text = "kelas tertentu"

    return (
        f"Fitur dengan **skor kontribusi lokal terbesar** pada URL ini adalah **{feature}**. "
        f"Fitur ini memiliki nilai **{value:.6f}**, bobot absolut **{abs_weight:.6f}**, "
        f"dan skor kontribusi lokal **{local_score:.6f}**, serta memberi sinyal ke arah **{direction_text}**. "
        f"Namun, keputusan akhir model **tidak ditentukan oleh satu fitur saja**, "
        f"melainkan oleh kombinasi seluruh fitur yang diproses model."
    )


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    nav1, nav2, _ = st.columns([1, 1, 4])

    with nav1:
        if st.session_state.view_mode == "result":
            if st.button("←", key="to_form_btn", help="Kembali ke form deteksi"):
                go_to_form()
                st.rerun()

    with nav2:
        if st.session_state.view_mode == "form" and st.session_state.saved_result is not None:
            if st.button("→", key="to_result_btn", help="Kembali ke hasil deteksi"):
                go_to_result()
                st.rerun()

    st.markdown("## ℹ️ Model Information")

    st.markdown("## CNN 1D")
    st.markdown(
        f'Threshold: <span class="sidebar-threshold">{CNN_THRESHOLD:.3f}</span>',
        unsafe_allow_html=True
    )
    st.caption("Deep learning dengan arsitektur CNN 1D")

    st.markdown("## XGBoost")
    st.markdown(
        f'Threshold: <span class="sidebar-threshold">{XGB_THRESHOLD:.3f}</span>',
        unsafe_allow_html=True
    )
    st.caption("Machine learning dengan gradient boosting decision trees")

    st.markdown("## ⚙️ Catatan")
    st.caption("• Selenium bisa lambat pada beberapa website")
    st.caption("• Website tertentu dapat memblokir crawling")
    st.caption("• Model dilatih pada dataset StealthPhisher2025")


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="header-card fade-up" style="margin-bottom:14px;">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:16px;">
        <div>
          <h1 style="margin:0; font-size:34px; font-weight:1000; letter-spacing:-0.03em;">
            Phishing URL Detector
          </h1>
          <div class="muted" style="margin-top:6px;">
            Pipeline: Selenium feature extraction → preprocessing (scaler + OHE) → select 39 → CNN1D & XGBoost
          </div>
        </div>
        <span class="badge">🔎 Detection Page</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# INPUT AREA
# =========================================================
url = st.text_input(
    "Masukkan URL",
    value=st.session_state.url_prefill,
    placeholder="https://example.com"
)

st.caption(
    "Catatan: Input harus berupa URL lengkap dengan awalan http:// atau https://, misalnya https://example.com"
)

colA, colB = st.columns([1, 1])
with colA:
    run_btn = st.button("Deteksi", type="primary")
with colB:
    show_tables = st.checkbox("Tampilkan tabel fitur", value=True)


# =========================================================
# RUN DETECTION
# =========================================================
if run_btn:
    is_valid, cleaned_url, error_msg = is_valid_url_input(url)

    if not is_valid:
        st.session_state.is_detecting = False
        st.error(error_msg)
    else:
        st.session_state.is_detecting = True

        with st.spinner("Ekstraksi fitur & inferensi... (Selenium bisa agak lama)"):
            res = predict_both_models(cleaned_url)
            st.session_state.last_result = res
            st.session_state.saved_result = res
            st.session_state.url_prefill = cleaned_url
            st.session_state.saved_url = cleaned_url

        st.session_state.is_detecting = False
        st.session_state.view_mode = "result"
        st.toast("Prediksi selesai ✅", icon="✅")

        st.session_state.history.insert(0, {
            "url": cleaned_url,
            "cnn_prob": res["cnn"]["prob"],
            "cnn_label": res["cnn"]["label"],
            "xgb_prob": res["xgb"]["prob"],
            "xgb_label": res["xgb"]["label"],
        })
        st.session_state.history = st.session_state.history[:20]

if st.session_state.is_detecting:
    st.warning("Proses deteksi terhenti karena anda pindah halaman. Silahkan deteksi ulang!")


# =========================================================
# HERO / INTRO
# =========================================================
if st.session_state.view_mode == "form":
    st.markdown(
        """
        <div class="hero-card fade-up" style="padding:22px; margin-bottom:16px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:16px;">
            <div>
              <div style="font-size:20px; font-weight:1000;">🛡️ Siap mendeteksi phishing</div>
              <div class="muted" style="margin-top:6px;">
                Masukkan URL lalu klik <b>Deteksi</b>. Sistem akan melakukan scraping halaman,
                mengekstraksi 65 fitur, melakukan preprocessing dan seleksi 39 fitur,
                lalu menjalankan model <b>CNN1D</b> dan <b>XGBoost</b>.
              </div>
            </div>
            <span class="badge">Earthy Theme</span>
          </div>

          <div style="margin-top:14px; display:grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap:12px;">
            <div class="card" style="box-shadow:none; background: rgba(248,243,225,.55);">
              <div class="muted">Apa yang dicek?</div>
              <div style="font-weight:900; margin-top:4px;">URL, DOM, Redirect, Keywords</div>
            </div>
            <div class="card" style="box-shadow:none; background: rgba(248,243,225,.55);">
              <div class="muted">Output</div>
              <div style="font-weight:900; margin-top:4px;">Probabilitas + Label + Threshold</div>
            </div>
            <div class="card" style="box-shadow:none; background: rgba(248,243,225,.55);">
              <div class="muted">Tujuan</div>
              <div style="font-weight:900; margin-top:4px;">Membantu identifikasi URL phishing</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# QUICK EXAMPLES
# =========================================================
if st.session_state.view_mode == "form":
    st.markdown("### Contoh URL cepat")
    e1, e2, e3 = st.columns(3)

    with e1:
        if st.button("Pakai contoh: YouTube"):
            st.session_state.url_prefill = "https://www.youtube.com"
            st.rerun()

    with e2:
        if st.button("Pakai contoh: Google"):
            st.session_state.url_prefill = "https://www.google.com"
            st.rerun()

    with e3:
        if st.button("Pakai contoh: URL panjang (uji fitur)"):
            st.session_state.url_prefill = "https://example.com/login?session=abc123&redirect=home"
            st.rerun()

    st.markdown("---")


# =========================================================
# RESULT AREA
# =========================================================
if st.session_state.view_mode == "result" and st.session_state.last_result is not None:
    res = st.session_state.last_result
    cnn = res["cnn"]
    xgb_ = res["xgb"]

    st.markdown("### Hasil Deteksi")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            verdict_html("CNN 1D", cnn["prob"], cnn["threshold"], cnn["label"]),
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            verdict_html("XGBoost", xgb_["prob"], xgb_["threshold"], xgb_["label"]),
            unsafe_allow_html=True
        )

    st.divider()

    summary_type, summary_text = get_model_summary_text(cnn["label"], xgb_["label"])

    if summary_type == "success":
        st.success(summary_text)
    elif summary_type == "warning":
        st.warning(summary_text)
    elif summary_type == "error":
        st.error(summary_text)
    else:
        st.info(summary_text)

    # =========================================================
    # PERBANDINGAN BOBOT & NILAI FITUR
    # =========================================================
    if (
        "display_weights_before_selection" in res
        and "display_weights_after_selection" in res
        and "display_local_contributors" in res
    ):
        st.subheader("📊 Perbandingan Bobot dan Nilai Fitur")

        main_tab1, main_tab2, main_tab3, main_tab4 = st.tabs([
            "Sebelum Seleksi",
            "Setelah Seleksi",
            "Nilai Fitur URL Uji",
            "Kontributor URL Uji"
        ])

        # -----------------------------------------------------
        # TAB 1 - SEBELUM SELEKSI
        # -----------------------------------------------------
        with main_tab1:
            st.caption(
                "Menampilkan ranking bobot fitur sebelum proses seleksi fitur. "
                "Tahap ini menunjukkan fitur-fitur yang secara statistik paling kuat sebelum dipilih menjadi fitur final."
            )

            df_before = res["display_weights_before_selection"].copy()

            df_before_show = prepare_table(
                df_before,
                ["rank", "feature", "spearman_corr", "abs_weight", "p_value", "selected"]
            )

            st.dataframe(
                df_before_show,
                use_container_width=True,
                height=400
            )

            if not df_before.empty:
                fig_before = plot_horizontal_bar(
                    df_before.head(10).sort_values("abs_weight"),
                    x_col="abs_weight",
                    y_col="feature",
                    title="Top 10 Bobot Fitur Sebelum Seleksi"
                )
                st.plotly_chart(fig_before, use_container_width=True)

            csv_before = df_before.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download bobot fitur sebelum seleksi",
                data=csv_before,
                file_name="weights_before_selection.csv",
                mime="text/csv"
            )

        # -----------------------------------------------------
        # TAB 2 - SETELAH SELEKSI
        # -----------------------------------------------------
        with main_tab2:
            st.caption(
                "Menampilkan ranking bobot fitur setelah seleksi fitur. "
                "Tahap ini menunjukkan fitur final yang benar-benar digunakan pada proses inferensi model."
            )

            df_after = res["display_weights_after_selection"].copy()

            df_after_show = prepare_table(
                df_after,
                ["rank", "feature", "spearman_corr", "abs_weight"]
            )

            st.dataframe(
                df_after_show,
                use_container_width=True,
                height=400
            )

            if not df_after.empty:
                fig_after = plot_horizontal_bar(
                    df_after.head(10).sort_values("abs_weight"),
                    x_col="abs_weight",
                    y_col="feature",
                    title="Top 10 Bobot Fitur Setelah Seleksi"
                )
                st.plotly_chart(fig_after, use_container_width=True)

            csv_after = df_after.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download bobot fitur setelah seleksi",
                data=csv_after,
                file_name="weights_after_selection.csv",
                mime="text/csv"
            )

        # -----------------------------------------------------
        # TAB 3 - NILAI FITUR URL UJI
        # -----------------------------------------------------
        with main_tab3:
            st.caption(
                "Menampilkan nilai fitur hasil ekstraksi pada URL yang sedang diuji, mulai dari RAW 65, "
                "TRAIN 62, hingga FINAL 39. Nilai pada FINAL 39 inilah yang menjadi dasar pembentukan "
                "kontributor lokal pada tab berikutnya."
            )

            sub_t1, sub_t2, sub_t3 = st.tabs(["RAW 65", "TRAIN 62", "FINAL 39"])

            with sub_t1:
                df_65_show = res["df_65"].T.rename(columns={0: "Nilai"})
                st.dataframe(
                    df_65_show,
                    use_container_width=True
                )

                csv_65 = res["df_65"].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download RAW 65",
                    data=csv_65,
                    file_name="raw_65_url_test.csv",
                    mime="text/csv"
                )

            with sub_t2:
                df_62_show = res["df_62"].T.rename(columns={0: "Nilai"})
                st.dataframe(
                    df_62_show,
                    use_container_width=True
                )

                csv_62 = res["df_62"].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download TRAIN 62",
                    data=csv_62,
                    file_name="train_62_url_test.csv",
                    mime="text/csv"
                )

            with sub_t3:
                df_39_show = res["df_39"].T.rename(columns={0: "Nilai"})
                st.dataframe(
                    df_39_show,
                    use_container_width=True
                )

                csv_39 = res["df_39"].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download FINAL 39",
                    data=csv_39,
                    file_name="final_39_url_test.csv",
                    mime="text/csv"
                )

        # -----------------------------------------------------
        # TAB 4 - KONTRIBUTOR URL UJI
        # -----------------------------------------------------
        with main_tab4:
            st.caption(
                "Menampilkan fitur-fitur yang paling dominan pada URL yang sedang diuji. "
                "Skor kontribusi lokal diperoleh dari kombinasi antara bobot fitur hasil seleksi "
                "dan nilai fitur aktual pada URL uji."
            )

            df_local = res["display_local_contributors"].copy()

            df_local_show = prepare_table(
                df_local,
                ["feature", "value", "abs_weight", "direction", "local_contribution_score"]
            )

            st.dataframe(
                df_local_show,
                use_container_width=True,
                height=400
            )

            if not df_local.empty:
                fig_local = plot_horizontal_bar(
                    df_local.head(10).sort_values("local_contribution_score"),
                    x_col="local_contribution_score",
                    y_col="feature",
                    title="Top 10 Kontributor Lokal pada URL Uji"
                )
                st.plotly_chart(fig_local, use_container_width=True)

                top1 = df_local.iloc[0]
                st.info(
                    get_local_feature_summary_text(
                        feature=top1["feature"],
                        value=float(top1["value"]),
                        abs_weight=float(top1["abs_weight"]),
                        direction=str(top1["direction"]),
                        local_score=float(top1["local_contribution_score"])
                    )
                )

            csv_local = df_local.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download kontributor lokal URL uji",
                data=csv_local,
                file_name="local_contributors_url_test.csv",
                mime="text/csv"
            )

            st.caption(
                "Interpretasi: kontributor lokal dihitung dari bobot fitur yang telah diseleksi dan nilai fitur "
                "pada URL yang sedang diuji, sehingga urutannya dapat berbeda dari ranking bobot global."
            )
            st.caption(
                "Catatan: arah kecenderungan pada tabel menunjukkan sinyal per fitur, "
                "bukan keputusan akhir model. Oleh karena itu, sebuah fitur dapat memberi sinyal ke arah legitimate "
                "sementara hasil akhir model tetap phishing, atau sebaliknya."
            )

    # =========================================================
    # HTML SCRAPING
    # =========================================================
    if show_tables and "html" in res:
        with st.expander("Lihat hasil scraping HTML"):
            html_text = res["html"] if res["html"] else "(HTML kosong / gagal diambil)"
            st.markdown("**Preview 5000 karakter pertama**")
            st.code(html_text[:5000], language="html")

            st.download_button(
                label="Download HTML hasil scraping",
                data=html_text,
                file_name="scraped_page.html",
                mime="text/html"
            )

    # =========================================================
    # HISTORY
    # =========================================================
    if st.session_state.history:
        st.divider()
        st.subheader("📌 Riwayat Deteksi (20 terakhir)")

        df_hist = pd.DataFrame(st.session_state.history)
        df_hist_show = df_hist.rename(columns={
            "url": "URL",
            "cnn_prob": "Prob CNN",
            "cnn_label": "Label CNN",
            "xgb_prob": "Prob XGBoost",
            "xgb_label": "Label XGBoost",
        })

        st.dataframe(df_hist_show, use_container_width=True, height=250)

        df_plot = df_hist.copy()
        df_plot["url_short"] = df_plot["url"].apply(
            lambda s: (s[:35] + "…") if len(s) > 38 else s
        )

        fig = px.bar(
            df_plot,
            x="url_short",
            y=["cnn_prob", "xgb_prob"],
            barmode="group",
            title="Perbandingan Probabilitas Phishing (CNN vs XGBoost)",
            labels={"value": "Probabilitas", "url_short": "URL"}
        )
        fig.update_layout(
            yaxis=dict(range=[0, 1]),
            xaxis_tickangle=-15,
            legend_title_text="Model",
            height=420,
            margin=dict(l=20, r=20, t=60, b=40),
        )
        fig.add_hline(
            y=CNN_THRESHOLD,
            line_dash="dash",
            annotation_text=f"Thr CNN={CNN_THRESHOLD:.3f}",
            annotation_position="top left"
        )
        fig.add_hline(
            y=XGB_THRESHOLD,
            line_dash="dash",
            annotation_text=f"Thr XGB={XGB_THRESHOLD:.3f}",
            annotation_position="bottom left"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Sumbu X dipersingkat. URL lengkap dapat dilihat pada tabel riwayat.")