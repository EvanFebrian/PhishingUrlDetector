# pipeline_impl.py
import os
import time
import re
import math
import zlib
import socket
import base64
from functools import lru_cache
from urllib.parse import urlparse, urljoin
from string import ascii_lowercase, digits

from lxml import html
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import xgboost as xgb
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import WebDriverException

ASSETS = os.path.join(os.path.dirname(__file__), "assets")

CNN_MODEL_PATH = os.path.join(ASSETS, "cnn1d_phishing.keras")
PREPROCESSOR_PATH = os.path.join(ASSETS, "preprocessor.joblib")
XGB_MODEL_PATH = os.path.join(ASSETS, "xgb_phishing.json")
DATASET_PATH = os.path.join(ASSETS, "StealthPhisher2025.csv")
TOP_DOMAINS_PATH = os.path.join(ASSETS, "top10milliondomains.csv")
FEATURE_WEIGHTS_ALL_PATH = os.path.join(ASSETS, "feature_weights_all_spearman.csv")
FEATURE_WEIGHTS_SELECTED_PATH = os.path.join(ASSETS, "feature_weights_selected_spearman.csv")

THRESHOLD_CNN = 0.436
THRESHOLD_XGB = 0.298

# ===== load artifacts (sekali) =====
_preprocessor = joblib.load(PREPROCESSOR_PATH)
_numeric_cols = list(_preprocessor.transformers_[0][2])
_cat_cols     = list(_preprocessor.transformers_[1][2])
_encoder = _preprocessor.named_transformers_.get("cat")
if _encoder is None:
    raise ValueError("Preprocessor tidak punya named transformer 'cat'. Cek nama transformer saat training.")

cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
xgb_model = xgb.Booster()
xgb_model.load_model(XGB_MODEL_PATH)

if os.path.exists(FEATURE_WEIGHTS_ALL_PATH):
    feature_weights_all_df = pd.read_csv(FEATURE_WEIGHTS_ALL_PATH)
else:
    feature_weights_all_df = pd.DataFrame(columns=["feature", "spearman_corr", "abs_weight"])

if os.path.exists(FEATURE_WEIGHTS_SELECTED_PATH):
    feature_weights_selected_df = pd.read_csv(FEATURE_WEIGHTS_SELECTED_PATH)
else:
    feature_weights_selected_df = pd.DataFrame(columns=["feature", "spearman_corr", "abs_weight"])

# === 61 fitur numerik (SAMA) ===
TRAIN_NUMERIC_61 = [
    "LengthOfURL","URLComplexity","CharacterComplexity","DomainLengthOfURL",
    "IsDomainIP","TLDLength","LetterCntInURL","URLLetterRatio","DigitCntInURL",
    "URLDigitRatio","EqualCharCntInURL","QuesMarkCntInURL","AmpCharCntInURL",
    "OtherSpclCharCntInURL","URLOtherSpclCharRatio","NumberOfHashtags",
    "NumberOfSubdomains","HavingPath","PathLength","HavingQuery","HavingFragment",
    "HavingAnchor","HasSSL","IsUnreachable","LineOfCode","LongestLineLength",
    "HasTitle","HasFavicon","HasRobotsBlocked","IsResponsive","IsURLRedirects",
    "IsSelfRedirects","HasDescription","HasPopup","HasIFrame","IsFormSubmitExternal",
    "HasSocialMediaPage","HasSubmitButton","HasHiddenFields","HasPasswordFields",
    "HasBankingKey","HasPaymentKey","HasCryptoKey","HasCopyrightInfoKey",
    "CntImages","CntFilesCSS","CntFilesJS","CntSelfHRef","CntEmptyRef","CntExternalRef",
    "CntPopup","CntIFrame","UniqueFeatureCnt","WAPLegitimate","WAPPhishing",
    "ShannonEntropy","FractalDimension","KolmogorovComplexity","HexPatternCnt",
    "Base64PatternCnt","LikelinessIndex"
]

# === 1 fitur kategorikal (SAMA) ===
TRAIN_CATEGORICAL = ["TLD_clean"]                        # fitur kategori (di-OHE)

# === total input training 62 (SAMA) ===
TRAIN_INPUT_62 = TRAIN_NUMERIC_61 + TRAIN_CATEGORICAL    # gabung jadi 62 kolom

# =========================================================
# 🔒 FEATURE ORDER 39 (SAMA — jangan diubah)
# =========================================================
CNN_XGB_FEATURE_ORDER_39 = [
    "PathLength","OtherSpclCharCntInURL","CntExternalRef","CntSelfHRef","HavingPath",
    "CntImages","CntFilesCSS","IsSelfRedirects","CntFilesJS","UniqueFeatureCnt",
    "WAPLegitimate","DigitCntInURL","URLDigitRatio","URLOtherSpclCharRatio",
    "HasRobotsBlocked","HasFavicon","HasCopyrightInfoKey","HasSubmitButton",
    "LineOfCode","HasDescription","LengthOfURL","CntEmptyRef","CntIFrame",
    "FractalDimension","LetterCntInURL","HasSSL","Base64PatternCnt","HexPatternCnt",
    "HasPaymentKey","ShannonEntropy","IsResponsive","LikelinessIndex","HavingAnchor",
    "LongestLineLength","KolmogorovComplexity","WAPPhishing","CharacterComplexity",
    "URLComplexity","URLLetterRatio",
]

# ======================
# LAZY INIT: TOP DOMAINS
# ======================
@lru_cache(maxsize=1)
def get_top_domains(top_n: int = 200000):
    df = pd.read_csv(TOP_DOMAINS_PATH, usecols=["Domain"])
    doms = df["Domain"].astype(str).str.lower().str.strip()
    doms = doms[doms != ""].head(top_n)
    return doms.tolist()

# ======================
# LAZY INIT: WAP TABLES
# ======================
# ===== WAP tables (global) - define early =====
_valid_chars = ascii_lowercase + digits + "_-"
_bRatio = None
_mRatio = None

def init_wap_tables_once():
    global _bRatio, _mRatio
    if isinstance(_bRatio, dict) and isinstance(_mRatio, dict):
        return
    # panggil build_wap_tables_repo(DATASET_PATH) milik kamu di sini
    build_wap_tables_repo(DATASET_PATH)

# ======== paste semua helper + extractor + derived dari kode kamu ========
# (fetch_page, extract_url_based_features, ... , extract_derived_features_repo, likeliness_index_from_top_domains, dst)
# =========================================================
# CELL 4 — Helper functions
# Tujuan:
# - fungsi pendukung ekstraksi fitur (host, tld_clean, popup signals, viewport, dll)
# - dipanggil oleh extractor-extractor di CELL 6 & derived di CELL 7
# =========================================================
def tld_clean_from_url(url: str, is_domain_ip: int) -> str:
    if is_domain_ip == 1:                               # jika domain adalah IP address
        return "IP"                                     # pakai label IP
    host = urlparse(url).netloc.split("@")[-1].split(":")[0].lower()  # ambil host tanpa auth/port
    if not host:                                        # jika host kosong
        return "missing"                                # default missing
    parts = [p for p in host.split(".") if p]          # split domain by dot
    tld = parts[-1] if parts else "missing"            # tld = bagian terakhir
    tld = re.sub(r"[^\x00-\x7f]", "", tld)             # hapus non-ascii
    return tld if tld.strip() else "missing"           # return tld atau missing

_BASE64_RE = re.compile(
    r"(?:[A-Za-z0-9+/]{4}){10,}"
    r"(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?"
)                                                      # regex kandidat base64 panjang

def count_valid_base64(text: str, max_checks: int = 50) -> int:
    if not text:                                       # jika text kosong
        return 0                                       # tidak ada base64
    cands = _BASE64_RE.findall(text)                   # cari kandidat base64
    cnt = 0                                            # counter valid base64
    checks = 0                                         # batasi pengecekan
    for s in cands:
        if len(s) < 60:                                # filter minimal panjang
            continue
        try:
            base64.b64decode(s, validate=True)         # cek valid base64
            cnt += 1                                   # jika valid, +1
        except Exception:
            pass
        checks += 1
        if checks >= max_checks:                       # stop jika melewati batas
            break
    return cnt

def _host_of(url: str) -> str:
    try:
        return urlparse(url).netloc.split("@")[-1].split(":")[0].lower()  # host tanpa port
    except Exception:
        return ""

def _same_domain_host(host_a: str, url_b: str) -> bool:
    try:
        host_b = _host_of(url_b)                       # host dari url_b
        return (host_a or "") == (host_b or "")       # bandingkan host persis
    except Exception:
        return False

def _count_popup_signals(html_lower: str) -> int:
    if not html_lower:                                 # jika html kosong
        return 0
    patterns = [                                       # pola js popup/modal
        r"window\.open\s*\(",
        r"alert\s*\(",
        r"confirm\s*\(",
        r"prompt\s*\(",
        r"\bpopup\b",
        r"modal"
    ]
    return sum(len(re.findall(p, html_lower)) for p in patterns)  # total match semua pola

def _has_meta_viewport(soup) -> int:
    if not soup:                                       # jika soup None
        return 0
    tag = soup.find("meta", attrs={"name": re.compile(r"viewport", re.I)})  # cek meta viewport
    return int(tag is not None)                        # 1 jika ada, else 0

# =========================================================
# CELL 6 — Fetch halaman menggunakan Selenium (Chromium headless)
# Tujuan:
# - mengambil HTML dynamic (yang sering tidak lengkap jika pakai requests)
# - menghasilkan: html string, soup (BeautifulSoup), unreachable_flag
# Catatan:
# - fungsi ini mengembalikan resp=None (sesuai kode kamu) => fitur redirect berbasis requests history akan 0
# =========================================================
def fetch_page(url: str, timeout: int = 25, wait_sec: float = 3.0, debug: bool = True):
    opt = Options()
    opt.add_argument("--headless=new")
    opt.add_argument("--disable-gpu")
    opt.add_argument("--no-sandbox")
    opt.add_argument("--disable-dev-shm-usage")
    opt.add_argument("--window-size=1366,768")
    opt.add_argument("--ignore-certificate-errors")
    opt.add_argument("--remote-debugging-port=9222")
    opt.add_argument("--log-level=3")
    opt.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    )

    html = ""
    soup = None
    success = False
    driver = None

    try:
        if debug:
            print("FETCH URL:", url)

        driver = webdriver.Chrome(options=opt)  # Selenium Manager
        driver.set_page_load_timeout(timeout)
        driver.get(url)
        time.sleep(wait_sec)

        html = driver.page_source or ""
        success = True

        if debug:
            print("FETCH OK. current_url:", driver.current_url)
            print("HTML len:", len(html))

    except Exception as e:
        if debug:
            print("FETCH ERROR:", type(e).__name__)
            print(str(e))
        success = False
        html = ""
        soup = None

    finally:
        if driver:
            try: driver.quit()
            except: pass

    unreachable_flag = 0 if success else 1
    soup = BeautifulSoup(html, "lxml") if (success and html) else None
    html = html if (success and html) else ""
    return None, html, soup, unreachable_flag

# =========================================================
# CELL 7 — Extractor functions (10 kategori)
# Tujuan:
# - menghasilkan fitur-fitur sesuai dataset
# - nanti di build_training_row_62() kita PRINT output tiap extractor (jika DEBUG_EXTRACTORS=True)
# =========================================================
# =========================
# 1️⃣ URL-Based Features
# =========================
def extract_url_based_features(url: str) -> dict:
    parsed = urlparse(url)                                # pisahkan URL → scheme, netloc, path, query, fragment
    domain = parsed.netloc.split("@")[-1].split(":")[0].lower()  # ambil host tanpa auth dan port
    raw_path = parsed.path or ""                          # path URL (contoh: "/login")
    query = parsed.query or ""                            # bagian query setelah '?'
    fragment = parsed.fragment or ""                      # bagian fragment setelah '#'

    has_real_path = bool(raw_path) and raw_path != "/"    # path "/" dianggap tidak signifikan
    path_len = len(raw_path) if has_real_path else 0      # panjang path hanya jika signifikan

    try:
        socket.inet_aton(domain)                          # validasi apakah domain berbentuk IP
        is_ip = 1                                         # 1 jika IP address
    except Exception:
        is_ip = 0                                         # 0 jika bukan IP

    length_url = len(url)                                 # panjang total string URL
    letters = len(re.findall(r"[A-Za-z]", url))           # jumlah karakter huruf
    digits_cnt = len(re.findall(r"\d", url))              # jumlah karakter angka

    other_special = url.count(".") + url.count("-") + url.count("_")  # hitung '.', '-', '_'
    other_ratio = (other_special / length_url) if length_url > 0 else 0.0  # rasio karakter spesial

    non_alnum = len(re.findall(r"[^A-Za-z0-9]", url))     # jumlah karakter non alfanumerik
    url_complexity = non_alnum                            # URLComplexity = jumlah non-alnum

    domain_len = len(domain)                              # panjang domain
    character_complexity = (1.0 / domain_len) if domain_len > 0 else 0.0  # invers panjang domain

    return {
        "LengthOfURL": int(length_url),                   # panjang total URL
        "DomainLengthOfURL": int(domain_len),             # panjang domain saja
        "URLComplexity": int(url_complexity),             # jumlah karakter non-alfanumerik
        "CharacterComplexity": float(character_complexity),  # 1/panjang domain
        "IsDomainIP": int(is_ip),                         # indikator domain berupa IP
        "TLDLength": int(len(domain.split(".")[-1]) if "." in domain else 0),  # panjang TLD
        "LetterCntInURL": int(letters),                   # jumlah huruf dalam URL
        "URLLetterRatio": float(letters / length_url) if length_url > 0 else 0.0,  # rasio huruf
        "DigitCntInURL": int(digits_cnt),                 # jumlah digit
        "URLDigitRatio": float(digits_cnt / length_url) if length_url > 0 else 0.0,  # rasio digit
        "EqualCharCntInURL": int(url.count("=")),         # jumlah karakter '='
        "QuesMarkCntInURL": int(url.count("?")),          # jumlah karakter '?'
        "AmpCharCntInURL": int(url.count("&")),           # jumlah karakter '&'
        "OtherSpclCharCntInURL": int(other_special),      # jumlah '.', '-', '_'
        "URLOtherSpclCharRatio": float(other_ratio),      # rasio '.', '-', '_'
        "NumberOfHashtags": int(url.count("#")),          # jumlah karakter '#'
        "HavingPath": int(has_real_path),                 # 1 jika memiliki path signifikan
        "PathLength": int(path_len),                      # panjang path signifikan
        "HavingQuery": int(bool(query)),                  # 1 jika ada query
        "HavingFragment": int(bool(fragment)),            # 1 jika ada fragment
        "HavingAnchor": int("#" in url),                  # 1 jika URL mengandung '#'
        "NumberOfSubdomains": int(max(len([p for p in domain.split(".") if p]) - 2, 0)),  # jumlah subdomain
        "TLD_clean": tld_clean_from_url(url, int(is_ip)),  # TLD versi dibersihkan
    }

# =========================
# 2️⃣ SSL & Reachability
# =========================
def extract_ssl_connection_features(url: str, unreachable_flag: int) -> dict:
    return {
        "HasSSL": int(urlparse(url).scheme.lower() == "https"),  # 1 jika menggunakan HTTPS
        "IsUnreachable": int(unreachable_flag),                  # 1 jika halaman gagal di-load
    }

# =========================
# 3️⃣ HTML & DOM Structure
# =========================
def extract_html_dom_features(url: str, html: str, soup) -> dict:
    html = html or ""                                          # pastikan html string
    lines = html.splitlines() if html else []                  # pisahkan html menjadi baris
    line_of_code = len(lines)                                  # jumlah baris html
    longest_line = max((len(line) for line in lines), default=0)  # panjang baris terpanjang

    has_title = int(bool(soup and soup.title and (soup.title.string or "").strip()))  # cek <title>

    has_favicon = int(bool(                                    # cek link icon/favicon
        soup and (
            soup.find("link", rel=lambda x: x and "icon" in str(x).lower()) or
            soup.find("link", href=lambda h: h and "favicon" in str(h).lower())
        )
    ))

    has_robots_blocked = int(bool(                              # cek meta robots noindex/nofollow
        soup and soup.find(
            "meta",
            attrs={
                "name": re.compile("robots", re.I),
                "content": re.compile("noindex|nofollow", re.I)
            }
        )
    ))

    is_responsive = _has_meta_viewport(soup)                    # cek meta viewport

    return {
        "LineOfCode": int(line_of_code),                        # jumlah baris HTML
        "LongestLineLength": int(longest_line),                 # panjang baris terpanjang
        "HasTitle": int(has_title),                             # indikator title
        "HasFavicon": int(has_favicon),                         # indikator favicon
        "HasRobotsBlocked": int(has_robots_blocked),            # indikator robots block
        "IsResponsive": int(is_responsive),                     # indikator responsive layout
    }

# =========================
# 4️⃣ Redirection
# =========================
def extract_redirection_navigation_features(url: str, resp) -> dict:
    is_redirects = 0                                            # default tidak redirect
    is_self_redirects = 0                                       # default bukan self-redirect

    if resp is not None:                                        # biasanya None di pipeline kamu
        try:
            hist = getattr(resp, "history", []) or []            # riwayat redirect
            is_redirects = int(len(hist) > 0)                    # 1 jika ada redirect
            if is_redirects:
                start_host = _host_of(url)                       # host awal
                end_host = _host_of(resp.url)                    # host akhir
                is_self_redirects = int(start_host == end_host)  # 1 jika redirect masih domain sama
        except Exception:
            pass                                                 # jika error, tetap default

    return {
        "IsURLRedirects": is_redirects,                          # indikator adanya redirect
        "IsSelfRedirects": is_self_redirects,                    # indikator self redirect
    }

# =========================
# 5️⃣ Content / Structure
# =========================
def extract_content_structure_features(url: str, html: str, soup) -> dict:
    html = html or ""                                 # pastikan html berupa string
    html_lower = html.lower()                         # versi lowercase untuk pencarian pola
    text_lower = soup.get_text(" ", strip=True).lower() if soup else ""  # teks halaman (tanpa tag)

    has_description = int(bool(soup and soup.find("meta", attrs={"name": "description"})))  # meta description?

    cnt_iframe = len(soup.find_all("iframe")) if soup else 0  # jumlah iframe
    has_iframe = int(cnt_iframe > 0)                          # 1 jika ada iframe

    cnt_popup = _count_popup_signals(html_lower)              # hitung sinyal popup (js/modal)
    has_popup = int(cnt_popup > 0)                            # 1 jika ada popup signal

    is_form_submit_external = 0                               # default: submit tidak eksternal
    main_host = _host_of(url)                                 # host utama halaman

    if soup:
        for form in soup.find_all("form"):                    # cek semua form di halaman
            action = (form.get("action") or "").strip()       # ambil action form
            if not action or action.startswith("#") or action.lower().startswith("javascript"):
                continue                                      # skip action kosong / anchor / javascript
            abs_action = urljoin(url, action)                 # jadikan absolute URL
            if not _same_domain_host(main_host, abs_action):  # jika beda host → eksternal
                is_form_submit_external = 1
                break

    social_domains = ["facebook.com", "twitter.com", "instagram.com", "linkedin.com", "t.me", "telegram", "youtube.com"]
    has_social_media = int(any(d in html_lower for d in social_domains))  # indikator link sosial media

    has_submit_btn = int(bool(soup and (soup.find("button") or soup.find("input", {"type": "submit"}))))  # ada tombol submit?
    has_hidden = int(bool(soup and soup.find("input", {"type": "hidden"})))      # ada input hidden?
    has_password = int(bool(soup and soup.find("input", {"type": "password"})))  # ada input password?

    return {
        "HasDescription": has_description,                   # fitur meta description
        "HasPopup": has_popup,                               # fitur popup (biner)
        "HasIFrame": has_iframe,                             # fitur iframe (biner)
        "IsFormSubmitExternal": is_form_submit_external,     # fitur submit eksternal
        "HasSocialMediaPage": has_social_media,              # fitur sosial media
        "HasSubmitButton": has_submit_btn,                   # fitur submit button
        "HasHiddenFields": has_hidden,                       # fitur hidden field
        "HasPasswordFields": has_password,                   # fitur password field

        "_CntPopup_tmp": cnt_popup,                          # tmp: count popup signals (dipakai interaction)
        "_CntIFrame_tmp": cnt_iframe,                        # tmp: count iframe (dipakai interaction)
    }

# =========================
# 6️⃣ Keyword Indicators
# =========================
def extract_keywords_features(url: str, html: str, soup) -> dict:
    html = html or ""                                       # pastikan html string
    text_lower = soup.get_text(" ", strip=True).lower() if soup else ""  # teks halaman (lowercase)

    banking_kw = ["bank", "account", "iban", "ifsc", "swift", "atm"]     # kata kunci banking
    payment_kw = ["payment", "checkout", "visa", "mastercard", "paypal", "stripe"]  # kata kunci pembayaran
    crypto_kw  = ["bitcoin", "ethereum", "crypto", "btc", "eth", "wallet"]          # kata kunci kripto

    has_banking = int(any(k in text_lower for k in banking_kw))         # 1 jika ada keyword banking
    has_payment = int(any(k in text_lower for k in payment_kw))         # 1 jika ada keyword payment
    has_crypto  = int(any(k in text_lower for k in crypto_kw))          # 1 jika ada keyword crypto

    has_copyright = int(("©" in html) or ("copyright" in text_lower) or ("all rights reserved" in text_lower))
    # 1 jika ada tanda copyright umum

    return {
        "HasBankingKey": has_banking,                     # fitur keyword banking
        "HasPaymentKey": has_payment,                     # fitur keyword payment
        "HasCryptoKey": has_crypto,                       # fitur keyword crypto
        "HasCopyrightInfoKey": has_copyright,             # fitur copyright
    }

# =========================
# 7️⃣ Media / Resource
# =========================
def extract_media_resource_features(url: str, soup) -> dict:
    if not soup:
        return {"CntImages": 0, "CntFilesCSS": 0, "CntFilesJS": 0}      # jika gagal load, semua count=0

    cnt_images = len(soup.find_all("img"))                              # jumlah tag <img>

    cnt_css = 0
    for l in soup.find_all("link"):                                     # iter tag <link>
        rel = l.get("rel") or []                                        # ambil rel
        href = (l.get("href") or "").lower()                            # ambil href
        rel_join = " ".join([str(x).lower() for x in rel])              # gabungkan rel jadi string
        if "stylesheet" in rel_join or href.endswith(".css"):           # indikasi file CSS
            cnt_css += 1

    cnt_js = len([s for s in soup.find_all("script") if (s.get("src") or "").strip()])  # jumlah <script src="...">

    return {
        "CntImages": cnt_images,                                        # count images
        "CntFilesCSS": cnt_css,                                         # count css files
        "CntFilesJS": cnt_js,                                           # count js files
    }

# =========================
# 8️⃣ Hyperlink Features
# =========================
def extract_hyperlink_features(url: str, soup) -> dict:
    if not soup:
        return {"CntSelfHRef": 0, "CntExternalRef": 0, "CntEmptyRef": 0}  # jika DOM tidak ada, semua count=0

    main_host = _host_of(url)                                           # host utama halaman

    cnt_self = 0
    cnt_ext  = 0
    cnt_empty = 0

    for a in soup.find_all("a"):                                        # iter semua anchor <a>
        href = (a.get("href") or "").strip()                            # ambil href
        if not href or href in {"#", "#!", "javascript:void(0)", "javascript:void(0);"}:
            cnt_empty += 1                                              # link kosong/placeholder
            continue

        abs_url = urljoin(url, href)                                    # ubah jadi absolute URL
        if _same_domain_host(main_host, abs_url):
            cnt_self += 1                                               # link masih di domain yang sama
        else:
            cnt_ext += 1                                                # link ke domain lain

    return {
        "CntSelfHRef": cnt_self,                                        # count internal links
        "CntExternalRef": cnt_ext,                                      # count external links
        "CntEmptyRef": cnt_empty,                                       # count empty/placeholder links
    }

# =========================
# 9️⃣ Interaction Features
# =========================
def extract_interaction_features(url: str, html: str, soup, tmp: dict) -> dict:
    cnt_popup  = int(tmp.get("_CntPopup_tmp", 0) or 0)                  # ambil count popup dari tmp
    cnt_iframe = int(tmp.get("_CntIFrame_tmp", 0) or 0)                 # ambil count iframe dari tmp
    unique_feature_cnt = len(set([t.name for t in soup.find_all(True)])) if soup else 0  # jumlah tag HTML unik

    return {
        "CntPopup": cnt_popup,                                          # jumlah popup signals
        "CntIFrame": cnt_iframe,                                        # jumlah iframe
        "UniqueFeatureCnt": unique_feature_cnt,                         # banyaknya tag unik (kompleksitas DOM)
    }

# =========================================================
# CELL 8 — Derived / Extended features
# Tujuan:
# - WAPLegitimate & WAPPhishing (butuh init build_wap_tables_repo sekali)
# - ShannonEntropy, FractalDimension, KolmogorovComplexity
# - HexPatternCnt, Base64PatternCnt
# - LikelinessIndex berdasarkan top domains (DomCop)
# =========================================================

def shannon_entropy_repo(s: str) -> float:
    s = str(s or "")                                     # pastikan input string (bukan None)
    if not s:                                            # jika string kosong
        return 0.0                                       # entropy = 0
    counts = {}                                          # dict frekuensi karakter
    for ch in s:                                         # iter tiap karakter
        counts[ch] = counts.get(ch, 0) + 1               # tambah frekuensi karakter
    n = len(s)                                           # panjang string
    H = 0.0                                              # accumulator entropy
    for c in counts.values():                            # iter tiap frekuensi
        p = c / n                                        # probabilitas karakter
        H -= p * math.log2(p)                            # Shannon entropy: -Σ p log2 p
    return float(H)                                      # pastikan tipe float

def kolmogorov_complexity_repo(s: str) -> float:
    s = str(s or "")                                     # pastikan input string
    if not s:                                            # jika kosong
        return 0.0                                       # complexity = 0
    comp = zlib.compress(s.encode("utf-8", errors="ignore"))  # kompres string sebagai aproksimasi kompleksitas
    return float(len(comp) / len(s)) if len(s) > 0 else 0.0   # rasio ukuran kompres / ukuran asli

def fractal_dimension_repo(url: str) -> float:
    tokens = str(url or "").split("/")                   # pecah URL per token '/' (repo-style)
    if not tokens:                                       # jika tidak ada token
        return 0.0                                       # fractal dim = 0
    return float(len(set(tokens)) / len(tokens))         # rasio token unik terhadap total token

def hex_pattern_cnt_repo(url: str) -> int:
    s = str(url or "")                                   # pastikan string
    return int(len(re.findall(r"\b[0-9a-fA-F]{2,}\b", s)))# hitung pola hex (2+ char) yang terdeteksi

def base64_pattern_cnt_repo(url: str) -> int:
    s = str(url or "")                                   # pastikan string
    pat = r"\b[A-Za-z0-9+/]{4,}={0,2}\b"                 # regex base64-ish (longgar, sesuai versi kamu)
    return int(len(re.findall(pat, s)))                  # hitung kandidat base64 pada URL


def build_wap_tables_repo(dataset_path: str, url_col="URL", label_col="Label"):
    global _bRatio, _mRatio                              # gunakan variabel global agar dipakai wap_repo()

    df = pd.read_csv(dataset_path, sep=None, engine="python")  # load dataset (auto-separator)
    df.columns = df.columns.astype(str).str.strip()      # rapikan nama kolom (hapus spasi pinggir)

    if url_col not in df.columns:                        # validasi kolom URL ada
        raise ValueError(f"Kolom URL '{url_col}' tidak ditemukan. Kolom tersedia: {list(df.columns)[:20]} ...")
    if label_col not in df.columns:                      # validasi kolom label ada
        raise ValueError(f"Kolom Label '{label_col}' tidak ditemukan. Kolom tersedia: {list(df.columns)[:20]} ...")

    y = df[label_col]                                    # ambil label
    if y.dtype == "object":                              # jika label berupa string
        y2 = y.astype(str).str.strip().str.lower()       # normalisasi label: lowercase & strip
        y_bin = y2.map({"phishing": 1, "legitimate": 0}) # mapping label string → biner
        if y_bin.isna().any():                           # fallback jika ada variasi label lain
            y_bin = (y2.str.contains("phish", na=False)).astype(int)  # deteksi substring "phish"
        df["_ybin"] = y_bin.astype(int)                  # simpan label biner ke kolom baru
        label_use = "_ybin"                              # pakai kolom label biner ini
    else:                                                # jika label sudah numerik
        df["_ybin"] = pd.to_numeric(y, errors="coerce").fillna(0).astype(int)  # pastikan int 0/1
        label_use = "_ybin"                              # pakai kolom biner ini

    bDF = df[df[label_use] == 1]                         # subset phishing
    mDF = df[df[label_use] == 0]                         # subset legitimate

    print("✅ rows phishing:", len(bDF), "| legit:", len(mDF))  # debug jumlah data per kelas

    bRatio = {c: 0.0 for c in _valid_chars}              # init hitungan char phishing
    mRatio = {c: 0.0 for c in _valid_chars}              # init hitungan char legit

    total = 0.0                                          # total hitungan karakter (phishing)
    s_b = bDF[url_col].astype(str).str.lower()           # URL phishing → lower-case
    for c in _valid_chars:                               # iter tiap char valid
        bRatio[c] = float(s_b.str.count(re.escape(c)).sum())  # total kemunculan char di semua URL phishing
        total += bRatio[c]                               # akumulasi total char
    total = total or 1.0                                 # hindari pembagian 0
    for c in _valid_chars:                               # normalisasi ke distribusi
        bRatio[c] /= total                               # ratio char phishing

    total = 0.0                                          # total hitungan karakter (legit)
    s_m = mDF[url_col].astype(str).str.lower()           # URL legit → lower-case
    for c in _valid_chars:                               # iter tiap char valid
        mRatio[c] = float(s_m.str.count(re.escape(c)).sum())  # total kemunculan char di semua URL legit
        total += mRatio[c]                               # akumulasi total char
    total = total or 1.0                                 # hindari pembagian 0
    for c in _valid_chars:                               # normalisasi ke distribusi
        mRatio[c] /= total                               # ratio char legit

    _bRatio, _mRatio = bRatio, mRatio                    # simpan ke global agar dipakai wap_repo()

    print("sum(_bRatio)=", round(sum(_bRatio.values()), 6),     # sanity check distribusi phishing
          "| sum(_mRatio)=", round(sum(_mRatio.values()), 6))   # sanity check distribusi legit

def wap_repo(url: str):
    u = (str(url or "")).replace(".", "")                # hapus '.' (repo-style kamu) agar fokus karakter lain
    if not u or not isinstance(_bRatio, dict) or not isinstance(_mRatio, dict):  # jika tabel belum di-init
        return 0.0, 0.0                                  # return default (legit, phish)

    bSum = 0.0; bLen = 0                                 # akumulator untuk phishing
    mSum = 0.0; mLen = 0                                 # akumulator untuk legit
    for ch in u:                                         # iter tiap karakter pada URL
        if ch in _bRatio:                                # jika char ada di tabel phishing
            bSum += _bRatio[ch]; bLen += 1               # tambah ratio & panjang efektif
        if ch in _mRatio:                                # jika char ada di tabel legit
            mSum += _mRatio[ch]; mLen += 1               # tambah ratio & panjang efektif

    wap_phish = (bSum / bLen) if bLen > 0 else 0.0        # rata-rata ratio phishing (0 jika bLen=0)
    wap_legit = (mSum / mLen) if mLen > 0 else 0.0        # rata-rata ratio legit (0 jika mLen=0)
    return float(wap_legit), float(wap_phish)             # return (WAPLegitimate, WAPPhishing)

# =========================
# 🔟 Derived Features (Kecuali LikelinessIndex yang terpisah di fitur 1️⃣1️⃣)
# =========================
# Berisi fitur turunan berbasis analisis statistik & kompleksitas string:
# - WAPLegitimate & WAPPhishing
# - ShannonEntropy
# - FractalDimension
# - KolmogorovComplexity
# - HexPatternCnt
# - Base64PatternCnt
def extract_derived_features_repo(url: str) -> dict:
    wap_leg, wap_ph = wap_repo(url)                       # hitung WAP legitimate & phishing

    return {
        "WAPLegitimate": float(wap_leg),                  # skor rata-rata distribusi karakter legit
        "WAPPhishing": float(wap_ph),                     # skor rata-rata distribusi karakter phishing
        "ShannonEntropy": float(shannon_entropy_repo(url)),  # entropy karakter URL
        "FractalDimension": float(fractal_dimension_repo(url)),  # kompleksitas token '/'
        "KolmogorovComplexity": float(kolmogorov_complexity_repo(url)),  # rasio kompresi
        "HexPatternCnt": int(hex_pattern_cnt_repo(url)),  # jumlah pola hex
        "Base64PatternCnt": int(base64_pattern_cnt_repo(url)),  # jumlah pola base64
    }
    
def extract_domain_repo(url: str) -> str:
    try:
        u = str(url or "")                                 # pastikan string
        if u.startswith("http://") or u.startswith("https://"):  # jika ada scheme
            u = u.split("//", 1)[1]                        # buang scheme
        u = u.split("/", 1)[0]                             # ambil host (sebelum '/')
        if u.startswith("www."):                           # normalisasi prefix www
            u = u[4:]                                      # buang 'www.'
        return u.lower().strip()                           # return domain normalized
    except Exception:
        return ""                                          # fallback jika parsing gagal

def likeliness_index_cpu(s1: str, s2: str) -> float:
    try:
        len1, len2 = len(s1), len(s2)                      # panjang dua string
        if len1 == 0 or len2 == 0:                         # jika ada yang kosong
            return 0.0                                     # skor 0

        match_distance = max(len1, len2) // 2 - 1          # window jarak pencocokan (gaya Jaro-like)
        matches1 = [False] * len1                          # flag match untuk s1
        matches2 = [False] * len2                          # flag match untuk s2

        m = 0                                              # jumlah karakter yang match
        for i in range(len1):                              # iter char di s1
            start = max(0, i - match_distance)             # batas awal window di s2
            end = min(len2, i + match_distance + 1)        # batas akhir window di s2
            for j in range(start, end):                    # cari match dalam window
                if (not matches2[j]) and (s1[i] == s2[j]): # jika s2[j] belum match & char sama
                    matches1[i] = True                     # tandai s1[i] match
                    matches2[j] = True                     # tandai s2[j] match
                    m += 1                                 # tambah jumlah match
                    break                                  # lanjut ke i berikutnya

        if m == 0:                                         # jika tidak ada match sama sekali
            return 0.0                                     # skor 0

        s1_m = [s1[i] for i in range(len1) if matches1[i]] # string match s1
        s2_m = [s2[j] for j in range(len2) if matches2[j]] # string match s2
        t = sum(a != b for a, b in zip(s1_m, s2_m)) // 2   # transpositions (aproksimasi)

        prefix_length = 0                                  # common prefix length (maks 4)
        for i in range(min(4, len1, len2)):                # cek prefix sampai 4 char
            if s1[i] == s2[i]:                             # jika char prefix sama
                prefix_length += 1                         # tambah prefix length
            else:
                break                                      # berhenti jika beda

        return float(                                      # skor final (versi kamu)
            (1/4) * (
                (m/len1) +                                 # komponen match relative s1
                (m/len2) +                                 # komponen match relative s2
                ((m - t)/m) +                               # komponen transposition penalty
                (prefix_length / max(len1, len2))           # komponen prefix
            )
        )
    except Exception:
        return 0.0                                         # fallback jika error

# =========================
# 1️⃣1️⃣ Likeliness Index
# =========================
# Mengukur kemiripan domain URL terhadap domain populer (Top Domains - DomCop)
# Menggunakan algoritma kemiripan berbasis karakter (Jaro-like version)
def likeliness_index_from_top_domains(url: str, top_domains: list[str], max_checks: int = 5000) -> float:
    target = extract_domain_repo(url)                       # domain target dari URL
    if not target:                                          # jika kosong
        return 0.0                                          # skor 0

    tld = target.split(".")[-1] if "." in target else ""    # ambil TLD target
    candidates = [d for d in top_domains if d.endswith("." + tld)] if tld else top_domains  # filter domain populer berdasarkan TLD yang sama (lebih efisien & relevan)

    best = 0.0                                              # skor terbaik
    checked = 0                                             # counter kandidat yang dicek
    for d in candidates:                                    # iter kandidat domain populer
        score = likeliness_index_cpu(target, d)             # hitung kemiripan target vs kandidat
        if score > best:                                    # jika lebih bagus
            best = score                                    # update best score
        checked += 1                                        # tambah jumlah yang dicek
        if checked >= max_checks or best >= 0.95:            # stop jika capai limit atau sudah sangat mirip
            break

    return float(best)                                      # return skor kemiripan terbaik

# =========================================================
# CELL 10 — Pipeline lengkap inferensi + DEBUG extractor + tabel RAW 65
# Tujuan:
# - build_raw_row_65(): ekstraksi lengkap 65 fitur (tabel untuk kamu lihat)
# - build_training_row_62_from_raw65(): schema training (62) untuk masuk preprocessor
# - preprocess_and_select(): transform + ambil 39 fitur sesuai training
# - predict_cnn/predict_xgb: prediksi probabilitas
# - predict_both_models(): tampilkan tabel 65 fitur dulu, lalu prediksi
# =========================================================

from urllib.parse import urlparse                          # parsing domain/tld (untuk RAW 65)

# Urutan kolom dataset asli (65 + Label) (SAMA seperti punya kamu)
DATASET_COL_ORDER_65 = [                                   # list urutan kolom agar output konsisten
    "URL","LengthOfURL","Domain","URLComplexity","CharacterComplexity","DomainLengthOfURL","IsDomainIP",
    "TLD","TLDLength","LetterCntInURL","URLLetterRatio","DigitCntInURL","URLDigitRatio","EqualCharCntInURL",
    "QuesMarkCntInURL","AmpCharCntInURL","OtherSpclCharCntInURL","URLOtherSpclCharRatio","NumberOfHashtags",
    "NumberOfSubdomains","HavingPath","PathLength","HavingQuery","HavingFragment","HavingAnchor","HasSSL",
    "IsUnreachable","LineOfCode","LongestLineLength","HasTitle","HasFavicon","HasRobotsBlocked","IsResponsive",
    "IsURLRedirects","IsSelfRedirects","HasDescription","HasPopup","HasIFrame","IsFormSubmitExternal",
    "HasSocialMediaPage","HasSubmitButton","HasHiddenFields","HasPasswordFields","HasBankingKey","HasPaymentKey",
    "HasCryptoKey","HasCopyrightInfoKey","CntImages","CntFilesCSS","CntFilesJS","CntSelfHRef","CntEmptyRef",
    "CntExternalRef","CntPopup","CntIFrame","UniqueFeatureCnt","WAPLegitimate","WAPPhishing","ShannonEntropy",
    "FractalDimension","KolmogorovComplexity","HexPatternCnt","Base64PatternCnt","LikelinessIndex","Label"
]

def _print_extractor_result(title: str, d: dict):
    """Helper print: tampilkan hasil extractor rapi."""    # docstring: fungsi khusus untuk print hasil extractor
    print(f"\n--- {title} ---")                             # cetak judul extractor
    for k, v in d.items():                                 # loop semua key-value hasil extractor
        if str(k).startswith("_"):                         # skip field tmp (misal _CntPopup_tmp) agar tidak ramai
            continue
        print(f"{k:25s}: {v}")                             # format rata kiri biar rapi

DEBUG_EXTRACTORS = False
def build_raw_row_65(url: str, top_domains: list[str] | None = None) -> pd.DataFrame:
    """Bangun 1-row DataFrame 65 fitur sesuai urutan dataset."""  # docstring: output DataFrame 1 baris
    original_url = str(url)                                # pastikan input URL bertipe string

    # fetch HTML via selenium                               # ambil HTML + soup dari halaman (dynamic rendering)
    resp, html, soup, unreachable_flag = fetch_page(        # panggil fetch_page() (resp=None sesuai pipeline)
        original_url, timeout=25, wait_sec=3, debug=False   # timeout & delay rendering, debug off biar tidak spam
    )

    feats = {}                                             # dict utama tempat kumpul semua fitur

    # =========================                            # pembatas visual: kategori ekstraktor
    # 1️⃣ URL-Based Features
    # =========================
    f1 = extract_url_based_features(original_url)           # ekstraksi fitur dari string URL saja
    feats.update(f1)                                       # gabungkan ke dict utama

    if DEBUG_EXTRACTORS:                                   # jika mode debug aktif
        _print_extractor_result("1) URL-based features", f1)  # print fitur & nilainya

    # Tambahkan kolom dataset: URL, Domain, TLD (khusus RAW 65)
    host = urlparse(original_url).netloc.split("@")[-1].split(":")[0].lower()  # ambil host/domain tanpa auth/port
    tld  = host.split(".")[-1] if "." in host else ""       # ambil TLD dari host
    feats["URL"] = original_url                              # simpan URL (kolom dataset)
    feats["Domain"] = host                                   # simpan Domain (kolom dataset)
    feats["TLD"] = tld                                       # simpan TLD (kolom dataset)

    # =========================                            # pembatas visual: kategori ekstraktor
    # 2️⃣ SSL & Reachability
    # =========================
    f2 = extract_ssl_connection_features(original_url, unreachable_flag)  # fitur https + unreachable
    feats.update(f2)                                       # gabungkan fitur
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("2) SSL/connection features", f2)  # tampilkan hasil

    # =========================
    # 3️⃣ HTML & DOM Structure
    # =========================
    f3 = extract_html_dom_features(original_url, html, soup)  # hitung LOC, title, favicon, robots, viewport
    feats.update(f3)                                       # gabungkan fitur
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("3) HTML/DOM features", f3)  # tampilkan hasil

    # =========================
    # 4️⃣ Redirection Features
    # =========================
    f4 = extract_redirection_navigation_features(original_url, resp)  # redirect (biasanya 0 karena resp=None)
    feats.update(f4)                                       # gabungkan fitur
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("4) Redirection/navigation features", f4)  # tampilkan hasil

    # =========================
    # 5️⃣ Content / Structure
    # =========================
    tmp = extract_content_structure_features(original_url, html, soup)
    # simpan hanya fitur "resmi", buang key temporary yang diawali underscore
    feats.update({k: v for k, v in tmp.items() if not str(k).startswith("_")})
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("5) Content/structure features", tmp)  # tampilkan termasuk tmp (nanti di-skip yg _)

    # =========================
    # 6️⃣ Keyword-based Features
    # =========================
    f6 = extract_keywords_features(original_url, html, soup)  # deteksi keyword banking/payment/crypto/copyright
    feats.update(f6)                                       # gabungkan fitur
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("6) Keyword-based features", f6)  # tampilkan hasil

    # =========================
    # 7️⃣ Media / Resource Features
    # =========================
    f7 = extract_media_resource_features(original_url, soup)  # jumlah img/css/js
    feats.update(f7)                                       # gabungkan fitur
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("7) Media/resource features", f7)  # tampilkan hasil

    # =========================
    # 8️⃣ Hyperlink Features
    # =========================
    f8 = extract_hyperlink_features(original_url, soup)     # hitung self/external/empty href
    feats.update(f8)                                       # gabungkan fitur
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("8) Hyperlink features", f8)  # tampilkan hasil

    # =========================
    # 9️⃣ Interaction Features
    # =========================
    f9 = extract_interaction_features(original_url, html, soup, tmp)  # gunakan tmp popup/iframe + unique tags
    feats.update(f9)                                       # gabungkan fitur
    if DEBUG_EXTRACTORS:                                   # debug print
        _print_extractor_result("9) Interaction features", f9)  # tampilkan hasil

    # =========================
    # 🔟 Derived Features
    # =========================
    # Berisi: WAPLegitimate, WAPPhishing, ShannonEntropy, FractalDimension,
    #         KolmogorovComplexity, HexPatternCnt, Base64PatternCnt
    f10 = extract_derived_features_repo(original_url)       # derived dasar (tanpa likeliness index)

    # =========================
    # 1️⃣1️⃣ Likeliness Index
    # =========================
    # Berisi: LikelinessIndex berdasarkan kemiripan domain terhadap Top Domains (DomCop)
    try:
        if top_domains:
            f10["LikelinessIndex"] = likeliness_index_from_top_domains(
                original_url, top_domains, max_checks=5000
            )
        else:
            f10["LikelinessIndex"] = 0.0              # fallback jika top domains belum ada
    except Exception:
        f10["LikelinessIndex"] = 0.0                         # fallback jika terjadi error runtime

    feats.update(f10)                                       # gabungkan semua derived (termasuk likeliness)
    if DEBUG_EXTRACTORS:                                    # debug print
        _print_extractor_result("10) Derived + 11) LikelinessIndex", f10)  # tampilkan hasil derived & likeliness

    feats["Label"] = None                                   # inferensi tidak punya label ground-truth

    # build df urutan dataset
    row = {c: 0 for c in DATASET_COL_ORDER_65}              # default 0 supaya semua kolom ada
    for k2, v2 in feats.items():                             # isi nilai fitur yang tersedia
        if k2 in row:                                        # hanya masukkan kolom yang dikenali dataset
            row[k2] = v2

    df_raw = pd.DataFrame([row], columns=DATASET_COL_ORDER_65)
    return df_raw, html # kembalikan DataFrame 1 baris, urutan tetap

def build_training_row_62_from_raw65(df_65: pd.DataFrame) -> pd.DataFrame:
    """Konversi RAW 65 → schema training 62 (tanpa URL/Domain/TLD/Label)."""  # docstring fungsi konversi
    row = {c: 0 for c in TRAIN_INPUT_62}                      # siapkan schema training 62 (default 0)
    for c in df_65.columns:                                   # loop kolom raw 65
        if c in row:                                          # copy yang namanya sama
            row[c] = df_65.loc[0, c]                           # ambil nilai dari baris pertama
    row["TLD_clean"] = str(row.get("TLD_clean", "missing"))   # pastikan kategori jadi string (wajib untuk encoder)
    return pd.DataFrame([row], columns=TRAIN_INPUT_62)         # output DataFrame 1 baris (62 kolom)


def preprocess_and_select(df_any: pd.DataFrame):
    expected_in = list(_numeric_cols) + list(_cat_cols)

    df_in = df_any.reindex(columns=expected_in, fill_value=0).copy()
    for c in _cat_cols:
        df_in[c] = df_in[c].astype(str)

    X_trans = _preprocessor.transform(df_in)
    feat_names = list(_numeric_cols) + list(_encoder.get_feature_names_out(_cat_cols))

    if hasattr(X_trans, "toarray"):
        X_dense = X_trans.toarray()
    else:
        X_dense = np.asarray(X_trans)

    X_encoded = pd.DataFrame(X_dense, columns=feat_names)

    X_sel = X_encoded[CNN_XGB_FEATURE_ORDER_39].values
    X_cnn = X_sel.reshape(1, X_sel.shape[1], 1)
    return X_sel, X_cnn, X_encoded

def merge_weights_with_values(weight_df: pd.DataFrame, feature_value_map: dict) -> pd.DataFrame:
    """
    Menggabungkan tabel bobot fitur dengan nilai fitur aktual dari URL yang diuji.
    """
    if weight_df is None or weight_df.empty:
        return pd.DataFrame(columns=[
            "feature", "spearman_corr", "abs_weight", "value",
            "direction", "local_contribution_score"
        ])

    df = weight_df.copy()
    df["value"] = df["feature"].map(feature_value_map)

    def get_direction(row):
        corr = row["spearman_corr"]
        val = row["value"]

        if pd.isna(val):
            return "Tidak tersedia"

        try:
            val = float(val)
        except Exception:
            return "Tidak tersedia"

        if abs(val) < 1e-12:
            return "Netral"

        if corr > 0:
            return "Cenderung phishing"
        elif corr < 0:
            return "Cenderung legitimate"
        return "Netral"

    df["direction"] = df.apply(get_direction, axis=1)

    df["local_contribution_score"] = (
        pd.to_numeric(df["abs_weight"], errors="coerce").fillna(0.0) *
        pd.to_numeric(df["value"], errors="coerce").fillna(0.0).abs()
    )

    df = df.sort_values(["abs_weight", "feature"], ascending=[False, True]).reset_index(drop=True)
    return df

def predict_both_models(url: str, enable_debug_tables: bool = True):
    init_wap_tables_once()
    top_domains = get_top_domains()

    df_65, raw_html = build_raw_row_65(url, top_domains=top_domains)
    df_62 = build_training_row_62_from_raw65(df_65)
    X_sel, X_cnn, df_encoded = preprocess_and_select(df_62)

    df_39 = pd.DataFrame(X_sel, columns=CNN_XGB_FEATURE_ORDER_39)

    # Mapping nilai fitur pada tiap tahap
    map_65 = df_65.iloc[0].to_dict()
    map_62 = df_62.iloc[0].to_dict()
    map_39 = df_39.iloc[0].to_dict()

    # Bobot sebelum seleksi -> dicocokkan ke skema training 62
    weights_before_selection = merge_weights_with_values(feature_weights_all_df, map_62)

    # Bobot setelah seleksi -> dicocokkan ke fitur final 39
    weights_after_selection = merge_weights_with_values(feature_weights_selected_df, map_39)

    # Top tabel
    display_weights_before_selection = weights_before_selection.copy()
    display_weights_after_selection = weights_after_selection.copy()

    # Kontributor lokal paling dominan pada fitur terpilih
    display_local_contributors = (
        weights_after_selection.sort_values(
            "local_contribution_score", ascending=False
        ).copy()
    )

    prob_cnn = float(cnn_model.predict(X_cnn, verbose=0)[0][0])
    prob_xgb = float(xgb_model.predict(xgb.DMatrix(X_sel))[0])

    label_cnn = "Phishing" if prob_cnn >= THRESHOLD_CNN else "Legitimate"
    label_xgb = "Phishing" if prob_xgb >= THRESHOLD_XGB else "Legitimate"

    print("\n===== DEBUG PREDICTION =====")
    print(f"URL      : {url}")
    print(f"Prob CNN : {prob_cnn:.10f}")
    print(f"Thr CNN  : {THRESHOLD_CNN}")
    print(f"Label CNN: {label_cnn}")
    print(f"Prob XGB : {prob_xgb:.10f}")
    print(f"Thr XGB  : {THRESHOLD_XGB}")
    print(f"Label XGB: {label_xgb}")
    print("============================\n")

    out = {
        "url": url,
        "cnn": {"prob": prob_cnn, "threshold": THRESHOLD_CNN, "label": label_cnn},
        "xgb": {"prob": prob_xgb, "threshold": THRESHOLD_XGB, "label": label_xgb},
        "k": len(CNN_XGB_FEATURE_ORDER_39),
        "html": raw_html,

        # Perbandingan bobot
        "weights_before_selection": weights_before_selection,
        "weights_after_selection": weights_after_selection,
        "display_weights_before_selection": display_weights_before_selection,
        "display_weights_after_selection": display_weights_after_selection,

        # Kontributor lokal pada URL yang diuji
        "display_local_contributors": display_local_contributors,
    }

    if enable_debug_tables:
        out.update({
            "df_65": df_65,
            "df_62": df_62,
            "df_39": df_39,
            "df_encoded": df_encoded,
        })

    return out


