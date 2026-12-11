"""
TraceIQ | Android APK Risk Analyzer
Streamlit front end for the TraceIQ pipeline: manifest (static) analysis with
Androguard, runtime (dynamic) analysis through automation_pipeline, Isolation
Forest anomaly results and SHAP explanations.
All detection, scoring and pipeline behaviour is unchanged from the previous
version of this file. Only the interface and its supporting helpers changed.
"""

import hashlib
import html
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from androguard.core.apk import APK


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DYNAMIC_FEATURES_FILE = BASE_DIR / "dynamic_features.csv"
DYNAMIC_RESULTS_FILE = BASE_DIR / "dynamic_anomaly_results.csv"
STATIC_FEATURES_FILE = BASE_DIR / "static_features.csv"
SHAP_IMPORTANCE_FILE = BASE_DIR / "shap_feature_importance.csv"
SHAP_EXPLANATIONS_FILE = BASE_DIR / "shap_explanations.csv"

SENSITIVE_PERMISSIONS = {
    "android.permission.READ_SMS",
    "android.permission.RECEIVE_SMS",
    "android.permission.SEND_SMS",
    "android.permission.READ_CONTACTS",
    "android.permission.WRITE_CONTACTS",
    "android.permission.READ_CALL_LOG",
    "android.permission.WRITE_CALL_LOG",
    "android.permission.CALL_PHONE",
    "android.permission.RECORD_AUDIO",
    "android.permission.CAMERA",
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.ACCESS_COARSE_LOCATION",
    "android.permission.READ_PHONE_STATE",
    "android.permission.READ_EXTERNAL_STORAGE",
    "android.permission.WRITE_EXTERNAL_STORAGE",
    "android.permission.MANAGE_EXTERNAL_STORAGE",
    "android.permission.REQUEST_INSTALL_PACKAGES",
    "android.permission.SYSTEM_ALERT_WINDOW",
    "android.permission.RECEIVE_BOOT_COMPLETED",
    "android.permission.INTERNET",
}

# Risk categories: LOW below 40, MEDIUM 40-69.99, HIGH 70 and above.
RISK_MEDIUM_THRESHOLD = 40
RISK_HIGH_THRESHOLD = 70

# (points per item, maximum points) for each part of the static score.
STATIC_SCORE_RULES = {
    "permission": (4, 40),
    "exported": (5, 30),
    "service": (2, 10),
    "receiver": (2, 10),
}

# Equal-weight combination of the static and dynamic scores.
STATIC_WEIGHT = 0.5
DYNAMIC_WEIGHT = 0.5

PAGES = [
    "Overview",
    "Static Analysis",
    "Dynamic Analysis",
    "Combined Risk",
    "SHAP Explainability",
    "Methodology & Future Scope",
]
ACCENT_HEX = "#22D3EE"

st.set_page_config(
    page_title="TraceIQ | APK Risk Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DESIGN SYSTEM (3D Live Interactive Background + Frosted UI)
# ============================================================

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --ink:#F8FAFC; --text:#CBD5E1; --muted:#94A3B8;
  --line:rgba(34,211,238,.22); --line-strong:rgba(56,189,248,.40);
  --page:#06122B; --surface:rgba(9,20,48,.76); --surface-strong:rgba(12,26,60,.90);
  --accent:#22D3EE; --accent-soft:rgba(6,182,212,.18);
  --ok:#6EE7B7; --ok-bg:rgba(16,185,129,.18);
  --warn:#FCD34D; --warn-bg:rgba(245,158,11,.18);
  --bad:#FCA5A5; --bad-bg:rgba(239,68,68,.20);
  --radius:14px; --radius-sm:10px;
  --shadow:0 4px 16px rgba(2,6,23,.45),0 10px 30px rgba(15,23,42,.35);
  --shadow-hover:0 6px 20px rgba(2,6,23,.55),0 14px 36px rgba(34,211,238,.18);
  --font:'Inter','Segoe UI',system-ui,-apple-system,Roboto,'Helvetica Neue',Arial,sans-serif;
  --mono:ui-monospace,'SF Mono','Cascadia Mono',Consolas,'Liberation Mono',monospace;
}

html, body {
  background:linear-gradient(135deg, #040B1C 0%, #06122B 52%, #081838 100%) !important;
  color:var(--text);
}

.stApp {
  background:transparent !important;
  color:var(--text);
  font-family:var(--font);
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
  background:transparent !important;
  position:relative;
  z-index:1;
}

.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp select,
.stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp summary,
.stApp th, .stApp td { font-family:var(--font); color:var(--text); }

.stApp [data-testid="stIconMaterial"] {
  font-family:'Material Symbols Rounded','Material Symbols Outlined' !important;
}

[data-testid="stHeader"] {
  background:rgba(4,11,28,.74) !important;
  backdrop-filter:blur(14px);
  -webkit-backdrop-filter:blur(14px);
}
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], .stDeployButton, footer { display:none !important; }
.block-container { max-width:1280px; padding:2.25rem 2.5rem 3rem; position:relative; z-index:2; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color:var(--ink); letter-spacing:-.01em; }
.stApp :focus-visible { outline:2px solid var(--accent); outline-offset:2px; }

/* TraceIQ Sidebar — dark frosted glass navigation (dots removed) */
[data-testid="stSidebar"] {
  background: radial-gradient(circle at 20% 15%, rgba(34,211,238,.14) 0%, transparent 55%),
              linear-gradient(180deg, rgba(15,23,42,.82) 0%, rgba(17,24,39,.78) 100%) !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border-right: 1px solid rgba(56,189,248,.22);
  z-index: 3 !important;
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.15rem;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: 0.45rem;
}
.tq-brand {
  display:flex;
  align-items:center;
  gap:12px;
  padding:8px 4px 20px;
  margin-bottom:18px;
  border-bottom:1px solid rgba(56,189,248,.18);
}
.tq-brand-mark {
  flex:0 0 44px;
  width:44px;
  height:44px;
  border-radius:12px;
  background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6l7-3z'/%3E%3Cpath d='M9 12l2 2 4-4'/%3E%3C/svg%3E") center/24px 24px no-repeat, linear-gradient(135deg, #0284C7 0%, #06B6D4 100%);
  box-shadow:0 4px 14px rgba(34,211,238,.28);
}
.tq-brand-name {
  color:#F8FAFC;
  font-size:22px;
  font-weight:750;
  letter-spacing:-.5px;
  line-height:1.2;
}
.tq-brand-sub {
  color:#94A3B8;
  font-size:12px;
  margin-top:4px;
}
[data-testid="stSidebar"] .tq-eyebrow {
  color:#67E8F9;
  font-size:11px;
  font-weight:700;
  letter-spacing:1.2px;
  margin:4px 0 9px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"],
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > div {
  display:flex !important;
  flex-direction:column !important;
  align-items:stretch !important;
  width:100% !important;
  gap:6px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
  position:relative !important;
  display:flex !important;
  align-items:center !important;
  width:100% !important;
  min-height:44px !important;
  box-sizing:border-box !important;
  padding:10px 12px 10px 14px !important;
  margin:0 !important;
  border:1px solid transparent !important;
  border-radius:10px !important;
  background:transparent !important;
  cursor:pointer !important;
  transition:background-color .15s ease,border-color .15s ease !important;
}
/* Hide ONLY the radio circle/input without ever hiding the label text container */
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label input[type="radio"],
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label svg,
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label div:not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"]) {
  display:none !important;
  width:0 !important;
  height:0 !important;
  opacity:0 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label p {
  color:#CBD5E1 !important;
  font-size:13.5px !important;
  font-weight:500 !important;
  line-height:1.4 !important;
  margin:0 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
  background:rgba(34,211,238,.12) !important;
  border-color:rgba(56,189,248,.28) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked),
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label[data-checked="true"] {
  background:linear-gradient(90deg, rgba(6,182,212,.26) 0%, rgba(14,165,233,.20) 100%) !important;
  border-color:rgba(103,232,249,.45) !important;
  box-shadow:inset 3px 0 0 #22D3EE !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p,
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label[data-checked="true"] p {
  color:#F8FAFC !important;
  font-weight:700 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:focus-visible) {
  outline:2px solid #22D3EE !important;
  outline-offset:2px !important;
}
.tq-sidebar-divider {
  height:1px;
  background:rgba(56,189,248,.18);
  margin:15px 0 12px;
}
.tq-side-status {
  border:1px solid rgba(56,189,248,.24);
  border-radius:12px;
  background:rgba(15,23,42,.72);
  padding:14px;
  margin:4px 0 14px;
  overflow:hidden;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  margin-top:8px !important;
  padding-top:4px !important;
}
.tq-side-status .tq-k {
  color:#94A3B8;
  font-size:10px;
  font-weight:700;
  letter-spacing:.8px;
  text-transform:uppercase;
}
.tq-side-status .tq-v {
  color:#F8FAFC;
  font-size:12px;
  font-weight:600;
  line-height:1.5;
  white-space:normal;
  overflow-wrap:anywhere;
  margin-top:5px;
}
.tq-side-status .tq-mono { font-size:11px; }
.tq-side-status .tq-pill { margin-top:12px; }
.tq-side-empty {
  color:#94A3B8;
  font-size:12px;
  line-height:1.6;
}

/* Typography */
.tq-eyebrow {
  color:#67E8F9; font-size:12px; font-weight:600;
  letter-spacing:.08em; text-transform:uppercase; margin-bottom:6px;
}
.tq-title { color:var(--ink); font-size:28px; line-height:1.25; font-weight:700; letter-spacing:-.02em; }
.tq-lede { color:var(--muted); font-size:15px; line-height:1.65; max-width:820px; margin-top:8px; }
.tq-section { margin:26px 0 12px; }
.tq-section-title { color:var(--ink); font-size:18px; font-weight:600; letter-spacing:-.01em; }
.tq-section-lede { color:var(--muted); font-size:14px; line-height:1.6; margin-top:3px; }
.tq-k { color:var(--muted); font-size:12px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }
.tq-v {
  color:var(--ink); font-size:14px; font-weight:500; margin-top:4px;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
}
.tq-mono { font-family:var(--mono); font-size:13px; }

/* Cards, grids, pills (dark glassmorphism over 3D canvas) */
.tq-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; margin:4px 0 8px; }
.tq-card {
  background:var(--surface);
  backdrop-filter:blur(14px);
  -webkit-backdrop-filter:blur(14px);
  border:1px solid var(--line); border-radius:var(--radius);
  padding:20px 22px; box-shadow:var(--shadow); box-sizing:border-box; height:100%;
  transition:border-color .15s ease, box-shadow .15s ease, transform .15s ease;
}
.tq-card:hover { border-color:var(--line-strong); box-shadow:var(--shadow-hover); transform:translateY(-1px); }
.tq-label { color:var(--muted); font-size:12px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }
.tq-value {
  color:var(--ink); font-size:30px; font-weight:700; letter-spacing:-.02em;
  line-height:1.15; margin-top:8px; overflow-wrap:anywhere;
}
.tq-value-sm { font-size:20px; letter-spacing:-.01em; }
.tq-value-xl { font-size:44px; }
.tq-unit { color:var(--muted); font-size:14px; font-weight:500; margin-left:6px; letter-spacing:0; }
.tq-note { color:var(--muted); font-size:13px; line-height:1.6; margin-top:10px; }
.tq-pill {
  display:inline-flex; align-items:center; gap:6px; margin-top:10px;
  border-radius:999px; padding:4px 11px; font-size:12px; font-weight:600; line-height:1.4;
}
.tq-pill::before { content:""; width:6px; height:6px; border-radius:50%; background:currentColor; }
.tq-ok { background:var(--ok-bg); color:var(--ok); }
.tq-warn { background:var(--warn-bg); color:var(--warn); }
.tq-bad { background:var(--bad-bg); color:var(--bad); }
.tq-info { background:var(--accent-soft); color:var(--accent); }
.tq-neutral { background:rgba(148,163,184,.16); color:#CBD5E1; }

/* APK context bar */
.tq-context {
  display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:16px 24px;
  align-items:center; background:var(--surface);
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1px solid var(--line);
  border-radius:var(--radius); padding:16px 22px; box-shadow:var(--shadow); margin:6px 0 4px;
}
.tq-context .tq-pill { margin-top:0; justify-self:start; }

/* Risk meter */
.tq-meter { margin-top:20px; }
.tq-meter-track { position:relative; display:flex; height:10px; }
.tq-meter-track span { display:block; height:100%; }
.tq-z-low { width:40%; background:#10B981; border-radius:6px 0 0 6px; }
.tq-z-med { width:30%; background:#F59E0B; }
.tq-z-high { width:30%; background:#EF4444; border-radius:0 6px 6px 0; }
.tq-meter-marker {
  position:absolute; top:-5px; width:4px; height:20px; margin-left:-2px;
  border-radius:2px; background:#F8FAFC; box-shadow:0 0 0 2px #0F172A;
}
.tq-meter-scale { position:relative; height:18px; margin-top:8px; color:var(--muted); font-size:12px; }
.tq-meter-scale span { position:absolute; transform:translateX(-50%); }

/* Steps, hero, lists, notices */
.tq-steps { grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); }
.tq-step {
  background:var(--surface);
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1px solid var(--line); border-radius:var(--radius);
  padding:18px 20px; box-sizing:border-box;
  box-shadow:var(--shadow);
}
.tq-step-num { color:#67E8F9; font-size:12px; font-weight:600; letter-spacing:.08em; text-transform:uppercase; }
.tq-step-title { color:var(--ink); font-size:15px; font-weight:600; margin-top:8px; }
.tq-step-copy { color:var(--muted); font-size:13.5px; line-height:1.6; margin-top:6px; }

.tq-hero {
  background:linear-gradient(135deg, rgba(8,24,58,.90) 0%, rgba(12,42,84,.88) 100%);
  backdrop-filter:blur(16px);
  -webkit-backdrop-filter:blur(16px);
  border:1px solid rgba(34,211,238,.32);
  border-radius:var(--radius);
  padding:38px 42px;
  margin-bottom:20px;
  box-shadow:0 16px 40px rgba(2,6,23,.55);
}
.tq-hero .tq-eyebrow { color:#67E8F9; }
.tq-hero-title { color:#FFFFFF; font-size:34px; line-height:1.2; font-weight:700; letter-spacing:-.025em; max-width:700px; }
.tq-hero-copy { color:#CFE7F5; font-size:15.5px; line-height:1.7; max-width:720px; margin-top:12px; }

.tq-dl { margin:12px 0 0; }
.tq-dl-row { display:flex; justify-content:space-between; gap:18px; padding:10px 0; border-top:1px solid var(--line); }
.tq-dl-row:first-child { border-top:0; }
.tq-dl dt { color:var(--muted); font-size:13px; flex:0 0 auto; }
.tq-dl dd { margin:0; color:var(--ink); font-size:13.5px; font-weight:500; text-align:right; overflow-wrap:anywhere; }

.tq-empty {
  background:var(--surface);
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1px dashed var(--line-strong);
  border-radius:var(--radius); padding:28px; text-align:center;
}
.tq-empty-title { color:var(--ink); font-size:16px; font-weight:600; }
.tq-empty-copy { color:var(--muted); font-size:14px; line-height:1.6; margin:6px auto 0; max-width:560px; }

.tq-notice {
  border-left:3px solid #22D3EE; background:rgba(9,24,56,.88);
  backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px);
  color:#E2E8F0;
  font-size:13.5px; line-height:1.6; padding:12px 16px; border-radius:0 var(--radius-sm) var(--radius-sm) 0;
}

.tq-limit-title { color:var(--ink); font-size:15px; font-weight:600; }
.tq-limit-copy { color:var(--muted); font-size:13.5px; line-height:1.6; margin-top:6px; }
.tq-footer {
  margin-top:40px; padding-top:18px; border-top:1px solid var(--line);
  color:var(--muted); font-size:12.5px; line-height:1.7;
}
.tq-footer strong { color:var(--ink); }

/* Streamlit widgets (dark glass) */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
  background:rgba(9,20,48,.80) !important;
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1.5px dashed var(--line-strong) !important; border-radius:var(--radius);
  color:var(--text) !important;
  transition:border-color .15s ease, background-color .15s ease;
}
[data-testid="stFileUploader"] section:hover, [data-testid="stFileUploaderDropzone"]:hover {
  border-color:#22D3EE !important; background:rgba(6,182,212,.20) !important;
}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color:var(--muted) !important; }
[data-testid="stFileUploader"] button {
  background:linear-gradient(135deg, #0284C7 0%, #06B6D4 100%) !important;
  color:#FFFFFF !important;
  border:1px solid rgba(167,139,250,.45) !important;
}
[data-testid="stFileUploader"] button:hover {
  background:linear-gradient(135deg, #0EA5E9 0%, #22D3EE 100%) !important;
  color:#FFFFFF !important;
}
[data-testid="stDataFrame"] {
  border:1px solid var(--line); border-radius:var(--radius-sm); overflow:hidden; background:var(--surface-strong);
}
[data-testid="stExpander"],
[data-testid="stExpander"] details {
  background:var(--surface) !important;
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1px solid var(--line) !important;
  border-radius:var(--radius-sm) !important; box-shadow:var(--shadow);
}
[data-testid="stExpander"] summary {
  background:rgba(12,26,60,.90) !important;
  font-weight:500;
  color:var(--ink) !important;
  border-radius:var(--radius-sm) !important;
}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {
  color:var(--ink) !important;
  fill:var(--ink) !important;
}
[data-testid="stExpander"] summary:hover { color:#67E8F9 !important; }
[data-testid="stAlert"], [data-testid="stStatus"] { border-radius:var(--radius-sm); }
[data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
button[data-baseweb="tab"] { font-weight:500; padding:.6rem 1rem; color:var(--muted) !important; transition:color .15s ease; }
button[data-baseweb="tab"][aria-selected="true"] { color:#67E8F9 !important; }

.stButton > button, .stDownloadButton > button {
  min-height:42px; padding:0 1.15rem; border-radius:var(--radius-sm); font-weight:600;
  transition:background-color .15s ease, border-color .15s ease, color .15s ease;
}
.stButton > button { background:linear-gradient(135deg, #0284C7 0%, #06B6D4 100%); color:#FFFFFF; border:1px solid rgba(103,232,249,.4); }
.stButton > button:hover { background:linear-gradient(135deg, #0EA5E9 0%, #22D3EE 100%); border-color:#A5F3FC; color:#FFFFFF; }
.stButton > button p, .stDownloadButton > button p { color:inherit !important; }
.stDownloadButton > button { background:var(--surface-strong); color:var(--ink); border:1px solid var(--line-strong); }
.stDownloadButton > button:hover { background:var(--accent-soft); border-color:var(--accent); color:#FFFFFF; }
hr { border-color:var(--line); }

@media (max-width:768px) {
  .block-container { padding:1.25rem 1rem 2.5rem; }
  .tq-title { font-size:24px; }
  .tq-hero { padding:26px 22px; }
  .tq-hero-title { font-size:26px; }
  .tq-value-xl { font-size:36px; }
}
@media (prefers-reduced-motion:reduce) {
  * { transition:none !important; animation:none !important; }
}
"""

st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)


def inject_3d_background():
    """Mount a persistent Three.js interactive 3D security-mesh background on the
    parent document behind Streamlit's transparent containers."""
    components.html(
        """
        <script>
        (function () {
          try {
            var parentWin = window.parent;
            var parentDoc = parentWin.document;
            if (!parentDoc || !parentDoc.body) return;

            var existing = parentDoc.getElementById("traceiq-3d-bg-canvas");
            if (existing) return;

            var canvas = parentDoc.createElement("canvas");
            canvas.id = "traceiq-3d-bg-canvas";
            canvas.setAttribute("aria-hidden", "true");
            canvas.style.position = "fixed";
            canvas.style.top = "0";
            canvas.style.left = "0";
            canvas.style.width = "100vw";
            canvas.style.height = "100vh";
            canvas.style.zIndex = "0";
            canvas.style.pointerEvents = "none";
            canvas.style.background = "linear-gradient(135deg, #040B1C 0%, #06122B 52%, #081838 100%)";
            parentDoc.body.insertBefore(canvas, parentDoc.body.firstChild);

            var reducedMotion = parentWin.matchMedia &&
              parentWin.matchMedia("(prefers-reduced-motion: reduce)").matches;

            function start2DFallback() {
              var ctx = canvas.getContext("2d");
              if (!ctx) return;
              var w = 0, h = 0;
              var mouse = { x: 0.5, y: 0.5 };
              var nodes = [];
              for (var i = 0; i < 42; i++) {
                nodes.push({
                  x: Math.random(),
                  y: Math.random(),
                  vx: (Math.random() - 0.5) * 0.0008,
                  vy: (Math.random() - 0.5) * 0.0008,
                  r: 2 + Math.random() * 2.5
                });
              }
              function resize() {
                w = canvas.width = parentWin.innerWidth;
                h = canvas.height = parentWin.innerHeight;
              }
              resize();
              parentWin.addEventListener("resize", resize);
              parentWin.addEventListener("mousemove", function (e) {
                mouse.x = e.clientX / Math.max(1, w);
                mouse.y = e.clientY / Math.max(1, h);
              });
              function frame() {
                ctx.clearRect(0, 0, w, h);
                for (var i = 0; i < nodes.length; i++) {
                  var n = nodes[i];
                  if (!reducedMotion) {
                    n.x += n.vx;
                    n.y += n.vy;
                    if (n.x < 0 || n.x > 1) n.vx *= -1;
                    if (n.y < 0 || n.y > 1) n.vy *= -1;
                  }
                  var px = n.x * w + (mouse.x - 0.5) * 28;
                  var py = n.y * h + (mouse.y - 0.5) * 28;
                  ctx.fillStyle = "rgba(34, 211, 238, 0.38)";
                  ctx.beginPath();
                  ctx.arc(px, py, n.r, 0, Math.PI * 2);
                  ctx.fill();
                }
                if (!reducedMotion) parentWin.requestAnimationFrame(frame);
              }
              frame();
            }

            function startThreeScene() {
              var THREE = parentWin.THREE;
              if (!THREE) {
                start2DFallback();
                return;
              }
              var renderer;
              try {
                renderer = new THREE.WebGLRenderer({
                  canvas: canvas,
                  alpha: true,
                  antialias: true,
                  powerPreference: "high-performance"
                });
              } catch (e) {
                start2DFallback();
                return;
              }

              var scene = new THREE.Scene();
              var camera = new THREE.PerspectiveCamera(
                52,
                parentWin.innerWidth / Math.max(1, parentWin.innerHeight),
                0.1,
                1000
              );
              camera.position.z = 36;

              renderer.setPixelRatio(Math.min(parentWin.devicePixelRatio || 1, 2));
              renderer.setSize(parentWin.innerWidth, parentWin.innerHeight);

              var rootGroup = new THREE.Group();
              scene.add(rootGroup);

              // Central 3D wireframe telemetry lattice (icosahedron + outer shell)
              var coreGeo = new THREE.IcosahedronGeometry(9.5, 1);
              var coreWire = new THREE.WireframeGeometry(coreGeo);
              var coreMat = new THREE.LineBasicMaterial({
                color: 0x22D3EE,
                transparent: true,
                opacity: 0.34
              });
              var coreMesh = new THREE.LineSegments(coreWire, coreMat);
              coreMesh.position.set(8, 1, -4);
              rootGroup.add(coreMesh);

              var shellGeo = new THREE.IcosahedronGeometry(13.5, 0);
              var shellWire = new THREE.WireframeGeometry(shellGeo);
              var shellMat = new THREE.LineBasicMaterial({
                color: 0x0284C7,
                transparent: true,
                opacity: 0.24
              });
              var shellMesh = new THREE.LineSegments(shellWire, shellMat);
              shellMesh.position.copy(coreMesh.position);
              rootGroup.add(shellMesh);

              var orbitGeo = new THREE.TorusGeometry(16.5, 0.08, 12, 96);
              var orbitMat = new THREE.MeshBasicMaterial({
                color: 0x06B6D4,
                transparent: true,
                opacity: 0.26
              });
              var orbitRing = new THREE.Mesh(orbitGeo, orbitMat);
              orbitRing.position.set(-4, 0, -6);
              orbitRing.rotation.x = Math.PI / 3;
              orbitRing.rotation.y = Math.PI / 6;
              rootGroup.add(orbitRing);

              // Interactive 3D node cloud + dynamic connecting edges
              var NODE_COUNT = 58;
              var MAX_DIST = 11.5;
              var positions = new Float32Array(NODE_COUNT * 3);
              var velocities = [];
              for (var i = 0; i < NODE_COUNT; i++) {
                positions[i * 3] = (Math.random() - 0.5) * 52;
                positions[i * 3 + 1] = (Math.random() - 0.5) * 32;
                positions[i * 3 + 2] = (Math.random() - 0.5) * 22;
                velocities.push({
                  x: (Math.random() - 0.5) * 0.025,
                  y: (Math.random() - 0.5) * 0.025,
                  z: (Math.random() - 0.5) * 0.018
                });
              }

              var pointGeo = new THREE.BufferGeometry();
              pointGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
              var pointMat = new THREE.PointsMaterial({
                color: 0x38BDF8,
                size: 0.52,
                transparent: true,
                opacity: 0.85
              });
              var points = new THREE.Points(pointGeo, pointMat);
              rootGroup.add(points);

              var maxSegments = NODE_COUNT * NODE_COUNT;
              var linePositions = new Float32Array(maxSegments * 6);
              var lineGeo = new THREE.BufferGeometry();
              lineGeo.setAttribute(
                "position",
                new THREE.BufferAttribute(linePositions, 3)
              );
              var lineMat = new THREE.LineBasicMaterial({
                color: 0x0EA5E9,
                transparent: true,
                opacity: 0.25
              });
              var lines = new THREE.LineSegments(lineGeo, lineMat);
              rootGroup.add(lines);

              // Click pulse ring
              var pulseGeo = new THREE.RingGeometry(0.6, 0.85, 48);
              var pulseMat = new THREE.MeshBasicMaterial({
                color: 0x22D3EE,
                side: THREE.DoubleSide,
                transparent: true,
                opacity: 0
              });
              var pulseRing = new THREE.Mesh(pulseGeo, pulseMat);
              rootGroup.add(pulseRing);
              var pulseLife = 0;

              var targetMouseX = 0;
              var targetMouseY = 0;
              var smoothMouseX = 0;
              var smoothMouseY = 0;

              parentWin.addEventListener("mousemove", function (e) {
                targetMouseX = (e.clientX / Math.max(1, parentWin.innerWidth)) * 2 - 1;
                targetMouseY = -((e.clientY / Math.max(1, parentWin.innerHeight)) * 2 - 1);
              });

              parentWin.addEventListener("mousedown", function (e) {
                var nx = (e.clientX / Math.max(1, parentWin.innerWidth)) * 2 - 1;
                var ny = -((e.clientY / Math.max(1, parentWin.innerHeight)) * 2 - 1);
                pulseRing.position.set(nx * 22, ny * 14, 2);
                pulseRing.scale.set(1, 1, 1);
                pulseLife = 1.0;
              });

              parentWin.addEventListener("resize", function () {
                var w = parentWin.innerWidth;
                var h = Math.max(1, parentWin.innerHeight);
                camera.aspect = w / h;
                camera.updateProjectionMatrix();
                renderer.setSize(w, h);
              });

              function animate() {
                if (!reducedMotion) {
                  parentWin.requestAnimationFrame(animate);
                }

                smoothMouseX += (targetMouseX - smoothMouseX) * 0.05;
                smoothMouseY += (targetMouseY - smoothMouseY) * 0.05;

                rootGroup.rotation.y = smoothMouseX * 0.22;
                rootGroup.rotation.x = -smoothMouseY * 0.14;
                camera.position.x = smoothMouseX * 2.4;
                camera.position.y = smoothMouseY * 1.6;
                camera.lookAt(0, 0, 0);

                if (!reducedMotion) {
                  coreMesh.rotation.y += 0.0022;
                  coreMesh.rotation.x += 0.0011;
                  shellMesh.rotation.y -= 0.0014;
                  shellMesh.rotation.z += 0.0009;
                  orbitRing.rotation.z += 0.0016;
                  orbitRing.rotation.y += 0.0008;
                }

                var posAttr = pointGeo.attributes.position.array;
                for (var i = 0; i < NODE_COUNT; i++) {
                  if (!reducedMotion) {
                    posAttr[i * 3] += velocities[i].x;
                    posAttr[i * 3 + 1] += velocities[i].y;
                    posAttr[i * 3 + 2] += velocities[i].z;

                    if (posAttr[i * 3] > 26 || posAttr[i * 3] < -26) velocities[i].x *= -1;
                    if (posAttr[i * 3 + 1] > 16 || posAttr[i * 3 + 1] < -16) velocities[i].y *= -1;
                    if (posAttr[i * 3 + 2] > 11 || posAttr[i * 3 + 2] < -11) velocities[i].z *= -1;
                  }
                }
                pointGeo.attributes.position.needsUpdate = true;

                var segIdx = 0;
                for (var a = 0; a < NODE_COUNT; a++) {
                  var ax = posAttr[a * 3], ay = posAttr[a * 3 + 1], az = posAttr[a * 3 + 2];
                  for (var b = a + 1; b < NODE_COUNT; b++) {
                    var dx = ax - posAttr[b * 3];
                    var dy = ay - posAttr[b * 3 + 1];
                    var dz = az - posAttr[b * 3 + 2];
                    var d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < MAX_DIST * MAX_DIST) {
                      linePositions[segIdx++] = ax;
                      linePositions[segIdx++] = ay;
                      linePositions[segIdx++] = az;
                      linePositions[segIdx++] = posAttr[b * 3];
                      linePositions[segIdx++] = posAttr[b * 3 + 1];
                      linePositions[segIdx++] = posAttr[b * 3 + 2];
                    }
                  }
                }
                lineGeo.setDrawRange(0, segIdx / 3);
                lineGeo.attributes.position.needsUpdate = true;

                if (pulseLife > 0) {
                  pulseLife -= 0.025;
                  var s = 1 + (1 - pulseLife) * 14;
                  pulseRing.scale.set(s, s, 1);
                  pulseMat.opacity = Math.max(0, pulseLife * 0.45);
                } else {
                  pulseMat.opacity = 0;
                }

                renderer.render(scene, camera);
              }

              animate();
            }

            if (parentWin.THREE) {
              startThreeScene();
            } else {
              var script = parentDoc.createElement("script");
              script.src = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js";
              script.async = true;
              script.onload = startThreeScene;
              script.onerror = start2DFallback;
              parentDoc.head.appendChild(script);
            }
          } catch (err) {
            // Fail silently so Streamlit UI is never interrupted.
          }
        })();
        </script>
        """,
        height=0,
        width=0,
    )


inject_3d_background()


# ============================================================
# RENDERING HELPERS
# ============================================================

def esc(value):
    """Escape untrusted text (file names, package names) before it enters HTML."""
    return html.escape(str(value), quote=True).replace("$", "&#36;")


def render_html(markup, target=None):
    """Render trusted markup. Line indentation is removed so Markdown never
    mistakes the HTML for a code block."""
    compact = "".join(line.strip() for line in markup.strip().splitlines())
    if target is None:
        target = st
    target.markdown(compact, unsafe_allow_html=True)


def risk_tone(level):
    return {"LOW": "ok", "MEDIUM": "warn", "HIGH": "bad"}.get(level, "neutral")


def pill(text, tone="neutral"):
    return f'<span class="tq-pill tq-{tone}">{esc(text)}</span>'


def score_badge(score):
    if pd.isna(score):
        return ""
    level = calculate_risk_level(score)
    return pill(f"{level.title()} risk", risk_tone(level))


def page_header(eyebrow, title, description):
    render_html(
        f'<div class="tq-eyebrow">{esc(eyebrow)}</div>'
        f'<div class="tq-title" role="heading" aria-level="1">{esc(title)}</div>'
        f'<div class="tq-lede">{esc(description)}</div>'
    )


def section_heading(title, subtitle=""):
    lede = f'<div class="tq-section-lede">{esc(subtitle)}</div>' if subtitle else ""
    render_html(
        f'<div class="tq-section"><div class="tq-section-title" role="heading" '
        f'aria-level="2">{esc(title)}</div>{lede}</div>'
    )


def kpi_grid(items):
    """Responsive row of summary cards. Each item: label, value, optional
    unit, badge (trusted HTML pill) and note."""
    cards = []
    for item in items:
        value = str(item["value"])
        value_class = "tq-value tq-value-sm" if value == "Unavailable" else "tq-value"
        unit = (
            f'<span class="tq-unit">{esc(item["unit"])}</span>'
            if item.get("unit") else ""
        )
        note = (
            f'<div class="tq-note">{esc(item["note"])}</div>'
            if item.get("note") else ""
        )
        cards.append(
            f'<div class="tq-card"><div class="tq-label">{esc(item["label"])}</div>'
            f'<div class="{value_class}">{esc(value)}{unit}</div>'
            f'{item.get("badge", "")}{note}</div>'
        )
    render_html(f'<div class="tq-grid">{"".join(cards)}</div>')


def info_card(label, value, note="", badge="", mono=False):
    mono_class = " tq-mono" if mono else ""
    note_html = f'<div class="tq-note">{esc(note)}</div>' if note else ""
    render_html(
        f'<div class="tq-card"><div class="tq-label">{esc(label)}</div>'
        f'<div class="tq-value tq-value-sm{mono_class}">{esc(value)}</div>'
        f'{badge}{note_html}</div>'
    )


def empty_state(title, message):
    render_html(
        f'<div class="tq-empty"><div class="tq-empty-title">{esc(title)}</div>'
        f'<div class="tq-empty-copy">{esc(message)}</div></div>'
    )


def notice(message):
    render_html(f'<div class="tq-notice">{esc(message)}</div>')


def workflow_steps(steps):
    items = "".join(
        f'<div class="tq-step"><div class="tq-step-num">Stage {esc(number)}</div>'
        f'<div class="tq-step-title">{esc(title)}</div>'
        f'<div class="tq-step-copy">{esc(copy)}</div></div>'
        for number, title, copy in steps
    )
    render_html(f'<div class="tq-grid tq-steps">{items}</div>')


def risk_meter_markup(score, label):
    position = max(0.0, min(100.0, float(score)))
    return (
        f'<div class="tq-meter" role="meter" aria-label="{esc(label)}" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{position:.1f}">'
        '<div class="tq-meter-track">'
        '<span class="tq-z-low"></span><span class="tq-z-med"></span><span class="tq-z-high"></span>'
        f'<i class="tq-meter-marker" style="left:{position:.1f}%"></i></div>'
        '<div class="tq-meter-scale">'
        '<span style="left:0;transform:none">0</span>'
        f'<span style="left:{RISK_MEDIUM_THRESHOLD}%">{RISK_MEDIUM_THRESHOLD}</span>'
        f'<span style="left:{RISK_HIGH_THRESHOLD}%">{RISK_HIGH_THRESHOLD}</span>'
        '<span style="right:0;left:auto;transform:none">100</span></div>'
        '<div class="tq-meter-scale">'
        '<span style="left:20%">Low</span><span style="left:55%">Medium</span>'
        '<span style="left:85%">High</span></div></div>'
    )


def combined_risk_card(score, level, decimals=1):
    badge = pill(f"{level.title()} indicator", risk_tone(level))
    meter = risk_meter_markup(score, "Combined risk score")
    render_html(
        '<div class="tq-card"><div class="tq-label">Combined heuristic score</div>'
        f'<div class="tq-value tq-value-xl">{score:.{decimals}f}<span class="tq-unit">/ 100</span></div>'
        f'{badge}{meter}'
        '<div class="tq-note">This score is a prototype heuristic, not a calibrated probability of malware.</div></div>'
    )


def detail_card(rows):
    items = "".join(
        f'<div class="tq-dl-row"><dt>{esc(key)}</dt><dd>{esc(value)}</dd></div>'
        for key, value in rows
    )
    render_html(f'<div class="tq-card"><dl class="tq-dl">{items}</dl></div>')


def render_apk_context(slot, file_name, package, size_mb, sha256, status):
    status_text, status_tone = status
    render_html(
        '<div class="tq-context">'
        f'<div><div class="tq-k">APK file</div><div class="tq-v" title="{esc(file_name)}">{esc(file_name)}</div></div>'
        f'<div><div class="tq-k">Package</div><div class="tq-v tq-mono" title="{esc(package)}">{esc(package)}</div></div>'
        f'<div><div class="tq-k">File size</div><div class="tq-v">{size_mb:.2f} MB</div></div>'
        f'<div><div class="tq-k">SHA-256</div><div class="tq-v tq-mono" title="{esc(sha256)}">{esc(sha256[:16])}…</div></div>'
        f'{pill(status_text, status_tone)}</div>',
        target=slot,
    )


def render_sidebar_status(slot, file_name=None, package=None, status=None):
    if file_name is None:
        body = '<div class="tq-side-empty">No APK loaded. Upload a package to begin an investigation.</div>'
    else:
        status_text, status_tone = status
        body = (
            '<div class="tq-k">Current APK</div>'
            f'<div class="tq-v" title="{esc(file_name)}">{esc(file_name)}</div>'
            '<div class="tq-k" style="margin-top:12px">Package</div>'
            f'<div class="tq-v tq-mono" title="{esc(package)}">{esc(package)}</div>'
            f'{pill(status_text, status_tone)}'
        )
    render_html(f'<div class="tq-side-status">{body}</div>', target=slot)


def render_footer():
    render_html(
        '<div class="tq-footer"><strong>TraceIQ · Android APK Risk Analyzer</strong><br>'
        'Static inspection · Runtime behaviour analysis · Isolation Forest · SHAP explainability<br>'
        'Risk scores are indicators for review, not definitive malware verdicts. '
        'Academic prototype.</div>'
    )


def show_table(frame, height=None):
    options = {"use_container_width": True, "hide_index": True}
    if height is not None:
        options["height"] = height
    st.dataframe(frame, **options)


def bar_chart(frame, height=280):
    try:
        st.bar_chart(frame, height=height, color=ACCENT_HEX)
    except Exception:
        st.bar_chart(frame, height=height)


def line_chart(frame, height=280):
    try:
        st.line_chart(frame, height=height, color=ACCENT_HEX)
    except Exception:
        st.line_chart(frame, height=height)


def downloadable_csv(frame, filename, label):
    st.download_button(
        label,
        frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


# ============================================================
# DATA AND ANALYSIS HELPERS (logic unchanged)
# ============================================================

def calculate_risk_level(score):
    if pd.isna(score):
        return "Unavailable"
    if score >= RISK_HIGH_THRESHOLD:
        return "HIGH"
    if score >= RISK_MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def read_csv_safely(path):
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
    return pd.DataFrame()


def get_apk_hash(apk_bytes):
    return hashlib.sha256(apk_bytes).hexdigest()


def to_number(value):
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def package_rows(frame, package_name):
    if frame.empty or "package_name" not in frame.columns:
        return pd.DataFrame()
    rows = frame[
        frame["package_name"].astype(str).str.strip().eq(package_name)
    ].copy()
    if "timestamp" in rows.columns and not rows.empty:
        timestamps = pd.to_datetime(rows["timestamp"], errors="coerce")
        if timestamps.notna().any():
            rows["_parsed_timestamp"] = timestamps
            rows = rows.sort_values("_parsed_timestamp")
    return rows


def extract_static_features(apk_path):
    """Extract manifest features and calculate the existing heuristic score."""
    apk = APK(str(apk_path))
    package_name = apk.get_package()
    if not package_name:
        raise ValueError("Could not identify the APK package name.")

    permissions = sorted(set(apk.get_permissions() or []))
    activities = list(apk.get_activities() or [])
    services = list(apk.get_services() or [])
    receivers = list(apk.get_receivers() or [])
    providers = list(apk.get_providers() or [])
    sensitive_permissions = [
        p for p in permissions if p in SENSITIVE_PERMISSIONS
    ]

    exported_components = []
    manifest = apk.get_android_manifest_xml()
    if manifest is not None:
        android_ns = "{http://schemas.android.com/apk/res/android}"
        for component_type in (
            "activity", "activity-alias", "service", "receiver", "provider"
        ):
            for component in manifest.iter(component_type):
                if str(
                    component.get(android_ns + "exported")
                ).lower() == "true":
                    name = component.get(android_ns + "name", "Unknown")
                    exported_components.append(f"{component_type}: {name}")

    weight, cap = STATIC_SCORE_RULES["permission"]
    permission_score = min(len(sensitive_permissions) * weight, cap)
    weight, cap = STATIC_SCORE_RULES["exported"]
    exported_score = min(len(exported_components) * weight, cap)
    weight, cap = STATIC_SCORE_RULES["service"]
    service_score = min(len(services) * weight, cap)
    weight, cap = STATIC_SCORE_RULES["receiver"]
    receiver_score = min(len(receivers) * weight, cap)
    static_score = min(
        permission_score + exported_score + service_score + receiver_score,
        100,
    )

    features = {
        "package_name": package_name,
        "total_permissions": len(permissions),
        "sensitive_permissions": len(sensitive_permissions),
        "activities": len(activities),
        "services": len(services),
        "receivers": len(receivers),
        "providers": len(providers),
        "exported_components": len(exported_components),
        "permission_score": permission_score,
        "exported_component_score": exported_score,
        "service_score": service_score,
        "receiver_score": receiver_score,
        "static_risk_score": static_score,
        "static_risk_level": calculate_risk_level(static_score),
    }

    return {
        "package_name": package_name,
        "permissions": permissions,
        "sensitive_permissions": sensitive_permissions,
        "activities": activities,
        "services": services,
        "receivers": receivers,
        "providers": providers,
        "exported_components": exported_components,
        "features": features,
    }


@st.cache_data(show_spinner=False, max_entries=8)
def analyze_manifest(_apk_bytes, apk_hash):
    """Parse the manifest once per APK instead of on every widget interaction.
    The leading underscore keeps the raw bytes out of Streamlit's cache key;
    the SHA-256 identifies the file."""
    temporary_apk = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".apk") as temp_file:
            temp_file.write(_apk_bytes)
            temporary_apk = Path(temp_file.name)
        return extract_static_features(temporary_apk)
    finally:
        if temporary_apk and temporary_apk.exists():
            try:
                temporary_apk.unlink()
            except OSError:
                pass


def run_automatic_analysis(apk_bytes, apk_hash, expected_package):
    """Run the existing TraceIQ pipeline; no detection logic is replaced."""
    import automation_pipeline

    temporary_apk = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".apk", dir=str(BASE_DIR)
        ) as temp_file:
            temp_file.write(apk_bytes)
            temporary_apk = Path(temp_file.name)

        with st.status("Analyzing the uploaded APK…", expanded=True) as status:
            status.write(
                "Starting the analysis pipeline. This needs a running emulator "
                "and a ready ADB device, and can take several minutes."
            )

            def progress(message):
                status.write(message)

            try:
                result = automation_pipeline.run_pipeline(
                    temporary_apk, progress=progress
                )
                if not isinstance(result, dict) or not result.get("package_name"):
                    raise ValueError(
                        "The pipeline did not return its expected package result."
                    )
                if result["package_name"] != expected_package:
                    raise ValueError(
                        f"The pipeline reported package '{result['package_name']}' but the "
                        f"uploaded APK is '{expected_package}'. Review the pipeline "
                        "before interpreting results."
                    )
            except Exception:
                status.update(label="Analysis failed", state="error", expanded=True)
                raise

            st.session_state["traceiq_analyzed_hash"] = apk_hash
            st.session_state["traceiq_analyzed_package"] = result["package_name"]
            st.session_state["traceiq_pipeline_result"] = result
            status.update(label="Analysis complete", state="complete", expanded=False)

        return result
    finally:
        if temporary_apk and temporary_apk.exists():
            try:
                temporary_apk.unlink()
            except OSError:
                pass


def render_analysis_failure(message):
    st.error(
        "Dynamic analysis could not be completed. Static results remain available "
        "on the Static Analysis page."
    )
    with st.expander("Technical details"):
        st.code(message)
        st.markdown(
            "Check the emulator, ADB connection, APK launch, and terminal output "
            "before retrying."
        )
    if st.button("Retry analysis", key="traceiq_retry"):
        st.session_state.pop("traceiq_failure", None)
        st.rerun()


def format_score(value, decimals=1):
    return f"{value:.{decimals}f}" if pd.notna(value) else "Unavailable"


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    render_html(
        '<div class="tq-brand"><div class="tq-brand-mark" aria-hidden="true"></div><div>'
        '<div class="tq-brand-name">TraceIQ</div>'
        '<div class="tq-brand-sub">Android security analytics</div></div></div>'
    )
    render_html('<div class="tq-eyebrow">Workspace</div>')
    page_icons = {
        "Overview": "◆",
        "Static Analysis": "▤",
        "Dynamic Analysis": "◉",
        "Combined Risk": "⬡",
        "SHAP Explainability": "✳",
        "Methodology & Future Scope": "ⓘ",
    }
    selected_page = st.radio(
        "Navigate to",
        PAGES,
        format_func=lambda page: f"{page_icons.get(page, '•')}  {page}",
        label_visibility="collapsed",
        key="traceiq_navigation",
    )
    st.markdown('<div class="tq-sidebar-divider"></div>', unsafe_allow_html=True)
    sidebar_status = st.empty()
    st.caption("TraceIQ · Academic prototype")


# ============================================================
# APK UPLOAD
# ============================================================

has_file = st.session_state.get("traceiq_apk") is not None

if not has_file:
    render_html(
        '<div class="tq-hero"><div class="tq-eyebrow">Android application security</div>'
        '<div class="tq-hero-title" role="heading" aria-level="1">Understand the signals behind an APK.</div>'
        '<div class="tq-hero-copy">Inspect manifest characteristics, review runtime observations, '
        'identify unusual patterns and examine model explanations in one structured '
        'assessment workspace.</div></div>'
    )

with st.expander(
    "Analyze a different APK" if has_file else "Select an APK to analyze",
    expanded=not has_file,
):
    uploaded_file = st.file_uploader(
        "Upload Android APK",
        type=["apk"],
        key="traceiq_apk",
        help=(
            "Dynamic analysis requires a running, fully booted Android emulator "
            "and a ready ADB device."
        ),
    )

if uploaded_file is None:
    render_sidebar_status(sidebar_status)
    notice(
        "Static inspection reads the APK manifest. Dynamic analysis additionally needs "
        "a fully booted Android emulator and a ready ADB connection."
    )
    section_heading(
        "Assessment workflow",
        "Four stages take an APK from raw input to an explained risk indicator.",
    )
    workflow_steps([
        ("01", "Static inspection", "Inspect permissions and manifest components."),
        ("02", "Runtime collection", "Collect observable behaviour in an emulator."),
        ("03", "Anomaly detection", "Compare observations with the baseline model."),
        ("04", "Explainability", "Review available SHAP contributions."),
    ])
    render_footer()
    st.stop()


# ============================================================
# STATIC ANALYSIS (runs once per APK) AND PIPELINE
# ============================================================

apk_bytes = uploaded_file.getvalue()
current_hash = get_apk_hash(apk_bytes)
apk_size_mb = len(apk_bytes) / (1024 * 1024)

try:
    static_report = analyze_manifest(apk_bytes, current_hash)
except Exception as error:
    render_sidebar_status(sidebar_status)
    st.error(f"Static analysis failed: {error}")
    st.caption("Confirm that the selected file is a valid, unencrypted Android APK.")
    st.stop()

package_name = static_report["package_name"]
static_features = static_report["features"]
static_score = float(static_features["static_risk_score"])

try:
    pd.DataFrame([static_features]).to_csv(STATIC_FEATURES_FILE, index=False)
except Exception as error:
    render_sidebar_status(sidebar_status)
    st.error(f"Could not save static analysis results: {error}")
    st.stop()

analysis_ok = (
    st.session_state.get("traceiq_analyzed_hash") == current_hash
    and st.session_state.get("traceiq_analyzed_package") == package_name
)
failure = st.session_state.get("traceiq_failure")
failure_message = (
    failure["message"] if failure and failure.get("hash") == current_hash else None
)
needs_analysis = not analysis_ok and failure_message is None

STATUS_RUNNING = ("Analysis running", "info")
STATUS_COMPLETE = ("Analysis complete", "ok")
STATUS_FAILED = ("Dynamic analysis unavailable", "warn")

context_slot = st.empty()
initial_status = (
    STATUS_RUNNING if needs_analysis
    else STATUS_COMPLETE if analysis_ok
    else STATUS_FAILED
)
render_apk_context(
    context_slot, uploaded_file.name, package_name, apk_size_mb,
    current_hash, initial_status,
)
render_sidebar_status(sidebar_status, uploaded_file.name, package_name, initial_status)

if needs_analysis:
    try:
        run_automatic_analysis(apk_bytes, current_hash, package_name)
    except Exception as error:
        failure_message = str(error) or error.__class__.__name__
        st.session_state["traceiq_failure"] = {
            "hash": current_hash,
            "message": failure_message,
        }
        analysis_ok = False
        render_apk_context(
            context_slot, uploaded_file.name, package_name, apk_size_mb,
            current_hash, STATUS_FAILED,
        )
        render_sidebar_status(
            sidebar_status, uploaded_file.name, package_name, STATUS_FAILED
        )
    else:
        st.session_state.pop("traceiq_failure", None)
        st.rerun()


# ============================================================
# RESULT DATA FOR THE CURRENT APK
# ============================================================

if analysis_ok:
    dynamic_results = read_csv_safely(DYNAMIC_RESULTS_FILE)
    dynamic_features = read_csv_safely(DYNAMIC_FEATURES_FILE)
    shap_importance_all = read_csv_safely(SHAP_IMPORTANCE_FILE)
    shap_explanations_all = read_csv_safely(SHAP_EXPLANATIONS_FILE)
else:
    # Never show results left over from an earlier APK or run.
    dynamic_results = pd.DataFrame()
    dynamic_features = pd.DataFrame()
    shap_importance_all = pd.DataFrame()
    shap_explanations_all = pd.DataFrame()

matching_dynamic = package_rows(dynamic_results, package_name)
matching_features = package_rows(dynamic_features, package_name)
matching_explanations = package_rows(shap_explanations_all, package_name)

dynamic_match = not matching_dynamic.empty
latest_dynamic = matching_dynamic.iloc[-1] if dynamic_match else None
dynamic_score = (
    to_number(latest_dynamic.get("dynamic_risk_score"))
    if dynamic_match else float("nan")
)
anomaly_label = (
    to_number(latest_dynamic.get("anomaly_label"))
    if dynamic_match else float("nan")
)
anomaly_score = (
    to_number(latest_dynamic.get("anomaly_score"))
    if dynamic_match else float("nan")
)

combined_score = (
    static_score * STATIC_WEIGHT + float(dynamic_score) * DYNAMIC_WEIGHT
    if dynamic_match and pd.notna(dynamic_score)
    else float("nan")
)
combined_level = calculate_risk_level(combined_score)

importance_is_package_specific = False
if (
    not shap_importance_all.empty
    and "feature" in shap_importance_all.columns
):
    if "package_name" in shap_importance_all.columns:
        matching_importance = package_rows(shap_importance_all, package_name)
        importance_is_package_specific = True
    else:
        matching_importance = shap_importance_all.copy()
else:
    matching_importance = pd.DataFrame()


# ============================================================
# PAGE: OVERVIEW
# ============================================================

if selected_page == "Overview":
    page_header(
        "01 / Overview",
        "Investigation overview",
        "A concise summary of the selected APK, the available analysis results, "
        "and the main signals produced by TraceIQ.",
    )
    if failure_message:
        render_analysis_failure(failure_message)

    kpi_grid([
        {
            "label": "Static risk score",
            "value": f"{static_score:.0f}",
            "unit": "/ 100",
            "badge": score_badge(static_score),
        },
        {
            "label": "Dynamic risk score",
            "value": format_score(dynamic_score),
            "unit": "/ 100" if pd.notna(dynamic_score) else "",
            "badge": score_badge(dynamic_score),
            "note": "" if pd.notna(dynamic_score) else "No matching dynamic result.",
        },
        {
            "label": "Combined indicator",
            "value": format_score(combined_score),
            "unit": "/ 100" if pd.notna(combined_score) else "",
            "badge": score_badge(combined_score),
            "note": "" if pd.notna(combined_score) else "Needs a dynamic result.",
        },
        {
            "label": "Sensitive permissions",
            "value": static_features["sensitive_permissions"],
            "note": f"of {static_features['total_permissions']} declared",
        },
    ])

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        section_heading(
            "Combined risk indicator",
            "The prototype averages the static and dynamic scores with equal weight.",
        )
        if pd.notna(combined_score):
            combined_risk_card(combined_score, combined_level, decimals=1)
        else:
            empty_state(
                "Combined score unavailable",
                "A combined score requires a valid dynamic result for this package.",
            )

        section_heading("Score comparison", "Score inputs on the same 0–100 scale.")
        score_data = {"Score": [static_score], "Analysis": ["Static"]}
        if pd.notna(dynamic_score):
            score_data["Score"].append(float(dynamic_score))
            score_data["Analysis"].append("Dynamic")
        bar_chart(pd.DataFrame(score_data).set_index("Analysis"), height=240)

    with right:
        section_heading(
            "Anomaly signal",
            "Latest Isolation Forest classification for this package.",
        )
        if dynamic_match:
            if anomaly_label == -1:
                label_text, label_tone = "Anomaly flagged", "bad"
            elif anomaly_label == 1:
                label_text, label_tone = "Not flagged", "ok"
            else:
                label_text, label_tone = "Label unavailable", "neutral"
            shown_score = (
                f"{anomaly_score:.5f}" if pd.notna(anomaly_score) else "Unavailable"
            )
            info_card(
                "Isolation Forest anomaly score",
                shown_score,
                "Interpret the score using the pipeline model's convention. "
                "A label is not a malware verdict.",
                badge=pill(label_text, label_tone),
            )
        else:
            empty_state(
                "No anomaly result",
                "No matching dynamic result was found in the results CSV.",
            )

        section_heading("Sample details", "Identifiers for the analyzed file.")
        detail_card([
            ("File", uploaded_file.name),
            ("Package", package_name),
            ("Size", f"{apk_size_mb:.2f} MB"),
            ("SHA-256", current_hash),
        ])


# ============================================================
# PAGE: STATIC ANALYSIS
# ============================================================

elif selected_page == "Static Analysis":
    page_header(
        "02 / Static intelligence",
        "Inspect the APK manifest",
        "Review declared permissions, component counts, and components explicitly "
        "marked as exported in the manifest.",
    )
    kpi_grid([
        {
            "label": "Static score",
            "value": f"{static_score:.0f}",
            "unit": "/ 100",
            "badge": score_badge(static_score),
        },
        {"label": "Permissions", "value": static_features["total_permissions"]},
        {
            "label": "Sensitive permissions",
            "value": static_features["sensitive_permissions"],
        },
        {
            "label": "Exported components",
            "value": static_features["exported_components"],
        },
    ])

    left, right = st.columns(2, gap="large")
    with left:
        section_heading(
            "Manifest feature profile",
            "Counts extracted from the uploaded APK.",
        )
        summary = pd.DataFrame([
            {"Feature": "Total permissions", "Value": static_features["total_permissions"]},
            {"Feature": "Sensitive permissions", "Value": static_features["sensitive_permissions"]},
            {"Feature": "Activities", "Value": static_features["activities"]},
            {"Feature": "Services", "Value": static_features["services"]},
            {"Feature": "Receivers", "Value": static_features["receivers"]},
            {"Feature": "Providers", "Value": static_features["providers"]},
            {"Feature": "Exported components", "Value": static_features["exported_components"]},
        ])
        show_table(summary)

    with right:
        section_heading(
            "Heuristic score components",
            "Points each component contributes to the static score.",
        )
        breakdown = pd.DataFrame([
            {"Component": "Sensitive permissions", "Points": static_features["permission_score"]},
            {"Component": "Exported components", "Points": static_features["exported_component_score"]},
            {"Component": "Services", "Points": static_features["service_score"]},
            {"Component": "Receivers", "Points": static_features["receiver_score"]},
        ]).set_index("Component")
        bar_chart(breakdown, height=280)
        st.caption(
            "Maximum points: sensitive permissions "
            f"{STATIC_SCORE_RULES['permission'][1]}, exported components "
            f"{STATIC_SCORE_RULES['exported'][1]}, services "
            f"{STATIC_SCORE_RULES['service'][1]}, receivers "
            f"{STATIC_SCORE_RULES['receiver'][1]}. This is a limited manifest-based "
            "heuristic, not a validated security score."
        )

    section_heading(
        "Declared components",
        "Permissions and exported components found in the manifest.",
    )
    all_tab, sensitive_tab, exported_tab = st.tabs([
        "All permissions", "Sensitive permissions", "Exported components"
    ])
    with all_tab:
        permission_frame = pd.DataFrame({"Permission": static_report["permissions"]})
        show_table(permission_frame, height=360)
        downloadable_csv(
            permission_frame, "traceiq_permissions.csv", "Export permissions CSV"
        )
    with sensitive_tab:
        if static_report["sensitive_permissions"]:
            sensitive_frame = pd.DataFrame({
                "Sensitive permission": static_report["sensitive_permissions"]
            })
            show_table(sensitive_frame, height=360)
        else:
            st.success(
                "No permissions from the configured sensitive-permission list were found."
            )
    with exported_tab:
        if static_report["exported_components"]:
            exported_frame = pd.DataFrame({
                "Exported component": static_report["exported_components"]
            })
            show_table(exported_frame, height=360)
        else:
            st.info("No components explicitly marked exported=true were found.")

    with st.expander("How to interpret static findings"):
        st.markdown(
            "- A declared permission is not proof of misuse.\n"
            "- Exported components may be accessible to other applications depending on their configuration.\n"
            "- Counts provide context but do not independently establish malicious behaviour.\n"
            "- This score uses a limited set of manifest-based heuristics."
        )


# ============================================================
# PAGE: DYNAMIC ANALYSIS
# ============================================================

elif selected_page == "Dynamic Analysis":
    page_header(
        "03 / Runtime analysis",
        "Observe application behaviour",
        "Review runtime observations and the latest available anomaly result "
        "for the selected package.",
    )
    if failure_message:
        render_analysis_failure(failure_message)
    elif not dynamic_match:
        st.warning(
            "No matching dynamic anomaly results were found for this package. "
            "Check the pipeline output and CSV files."
        )

    if dynamic_match:
        label_text = (
            "Anomaly" if anomaly_label == -1
            else "Not flagged" if anomaly_label == 1
            else "Unavailable"
        )
        label_tone = (
            "bad" if anomaly_label == -1
            else "ok" if anomaly_label == 1
            else "neutral"
        )
        kpi_grid([
            {
                "label": "Dynamic risk score",
                "value": format_score(dynamic_score, 2),
                "unit": "/ 100" if pd.notna(dynamic_score) else "",
                "badge": score_badge(dynamic_score),
            },
            {
                "label": "Anomaly classification",
                "value": label_text,
                "badge": (
                    pill(f"Label {int(anomaly_label)}", label_tone)
                    if pd.notna(anomaly_label) else ""
                ),
            },
            {
                "label": "Isolation Forest score",
                "value": format_score(anomaly_score, 5),
            },
        ])
        st.caption(
            "Label -1 means flagged as anomalous; label 1 means not flagged. "
            "Neither confirms whether an APK is malware."
        )
        section_heading(
            "Dynamic result records",
            "Rows available for this package in the anomaly results CSV.",
        )
        result_frame = matching_dynamic.drop(
            columns=["_parsed_timestamp"], errors="ignore"
        )
        show_table(result_frame)
        downloadable_csv(
            result_frame, "traceiq_dynamic_results.csv", "Export dynamic results CSV"
        )

    section_heading(
        "Collected runtime features",
        "Feature values recorded by the dynamic collector for this package.",
    )
    if matching_features.empty:
        empty_state(
            "No runtime features available",
            "No matching rows were found in the dynamic feature CSV for this package.",
        )
    else:
        feature_frame = matching_features.drop(
            columns=["_parsed_timestamp"], errors="ignore"
        )
        show_table(feature_frame)
        numeric_columns = [
            column for column in feature_frame.columns
            if column != "package_name"
            and pd.api.types.is_numeric_dtype(feature_frame[column])
        ]
        if numeric_columns:
            selected_feature = st.selectbox(
                "Explore a runtime feature",
                numeric_columns,
                key="traceiq_runtime_feature",
            )
            chart_frame = feature_frame.copy()
            chart_frame[selected_feature] = pd.to_numeric(
                chart_frame[selected_feature], errors="coerce"
            )
            if "timestamp" in chart_frame.columns:
                chart_frame = chart_frame.set_index("timestamp")
            else:
                chart_frame.index = range(1, len(chart_frame) + 1)
                chart_frame.index.name = "Sample"
            line_chart(chart_frame[[selected_feature]], height=280)

    with st.expander("Runtime interpretation and caveats"):
        st.markdown(
            "- Results depend on emulator state, observation duration, application execution, and user interaction.\n"
            "- Some memory, process, or network measurements may describe the emulator rather than only the APK.\n"
            "- Missing measurements and imputation should be considered when interpreting model outputs.\n"
            "- An unusual runtime pattern is a signal for review, not a definitive malware verdict."
        )


# ============================================================
# PAGE: COMBINED RISK
# ============================================================

elif selected_page == "Combined Risk":
    page_header(
        "04 / Risk assessment",
        "Bring the signals together",
        "Compare static and dynamic indicators and inspect the equal-weight "
        "combined-score calculation.",
    )
    if failure_message:
        render_analysis_failure(failure_message)

    if not dynamic_match or pd.isna(dynamic_score):
        if not failure_message:
            st.warning(
                "A combined score cannot be calculated because a valid dynamic "
                "score for this package is unavailable."
            )
        kpi_grid([{
            "label": "Static score",
            "value": f"{static_score:.2f}",
            "unit": "/ 100",
            "badge": score_badge(static_score),
        }])
    else:
        combined_risk_card(combined_score, combined_level, decimals=2)
        section_heading(
            "Score contributions",
            "Each input contributes half of the combined score.",
        )
        kpi_grid([
            {
                "label": "Static contribution",
                "value": f"{static_score * STATIC_WEIGHT:.2f}",
                "unit": "points",
                "note": f"Static score {static_score:.2f} × {STATIC_WEIGHT}",
            },
            {
                "label": "Dynamic contribution",
                "value": f"{float(dynamic_score) * DYNAMIC_WEIGHT:.2f}",
                "unit": "points",
                "note": f"Dynamic score {float(dynamic_score):.2f} × {DYNAMIC_WEIGHT}",
            },
            {
                "label": "Combined indicator",
                "value": f"{combined_score:.2f}",
                "unit": "/ 100",
                "badge": score_badge(combined_score),
            },
        ])

        left, right = st.columns([1.1, 0.9], gap="large")
        with left:
            section_heading("Score comparison", "Inputs and combined result.")
            comparison = pd.DataFrame(
                {"Score": [static_score, float(dynamic_score), combined_score]},
                index=["Static", "Dynamic", "Combined"],
            )
            bar_chart(comparison, height=300)
        with right:
            section_heading("Formula used", "The existing prototype calculation.")
            st.latex(
                r"\text{Combined Score} = "
                r"0.5 \times \text{Static Score} + "
                r"0.5 \times \text{Dynamic Score}"
            )
            notice(
                "Equal weighting is a prototype choice. The formula and thresholds "
                "have not been validated as a malware probability."
            )

        report = pd.DataFrame([
            {"Metric": "Package name", "Value": package_name},
            {"Metric": "Static score", "Value": static_score},
            {"Metric": "Dynamic score", "Value": float(dynamic_score)},
            {"Metric": "Combined score", "Value": combined_score},
            {"Metric": "Combined category", "Value": combined_level},
            {"Metric": "Anomaly label", "Value": anomaly_label},
            {"Metric": "Isolation Forest score", "Value": anomaly_score},
        ])
        downloadable_csv(
            report, "traceiq_assessment_summary.csv", "Export assessment summary"
        )


# ============================================================
# PAGE: SHAP EXPLAINABILITY
# ============================================================

elif selected_page == "SHAP Explainability":
    page_header(
        "05 / Explainable AI",
        "Inspect what influenced the model",
        "Review available SHAP feature importance and per-package explanation "
        "records produced by the pipeline.",
    )
    if failure_message:
        render_analysis_failure(failure_message)
    elif not dynamic_match:
        st.warning(
            "Dynamic results for this package are unavailable. Interpret SHAP data "
            "only in the context of the model output it explains."
        )

    section_heading(
        "Feature importance",
        "Mean absolute SHAP values show the average contribution magnitude for the "
        "explained model output.",
    )
    if (
        not matching_importance.empty
        and {"feature", "mean_absolute_shap_value"}.issubset(matching_importance.columns)
    ):
        importance = matching_importance[
            ["feature", "mean_absolute_shap_value"]
        ].copy()
        importance["mean_absolute_shap_value"] = pd.to_numeric(
            importance["mean_absolute_shap_value"], errors="coerce"
        )
        importance = importance.dropna().sort_values(
            "mean_absolute_shap_value", ascending=False
        )
        if not importance.empty:
            left, right = st.columns([1.1, 0.9], gap="large")
            with left:
                st.markdown("**Relative feature importance**")
                bar_chart(
                    importance.set_index("feature")[["mean_absolute_shap_value"]],
                    height=340,
                )
            with right:
                st.markdown("**Importance values**")
                show_table(importance, height=340)
            if not importance_is_package_specific:
                st.caption(
                    "This importance file has no package column, so the values "
                    "describe the model as a whole rather than only this APK."
                )
            downloadable_csv(
                importance, "traceiq_shap_importance.csv", "Export importance CSV"
            )
        else:
            empty_state(
                "No usable importance values",
                "The importance file contains no usable numeric values.",
            )
    else:
        empty_state(
            "Feature importance unavailable",
            "The SHAP importance CSV is missing or does not contain the expected columns.",
        )

    section_heading(
        "Individual APK explanation",
        "Choose one runtime observation to see which features pushed the model "
        "toward an anomalous or more normal decision.",
    )
    if matching_explanations.empty:
        empty_state(
            "No explanation records",
            "No matching per-package SHAP explanation rows were found.",
        )
    else:
        explanation_data = matching_explanations.copy()
        explanation_data["shap_value"] = pd.to_numeric(
            explanation_data["shap_value"], errors="coerce"
        )
        if "feature_value" in explanation_data.columns:
            explanation_data["feature_value"] = pd.to_numeric(
                explanation_data["feature_value"], errors="coerce"
            )

        # The analyzer writes one row per feature for each runtime timestamp.
        if "timestamp" in explanation_data.columns:
            sample_values = explanation_data["timestamp"].fillna("").astype(str)
            sample_options = list(dict.fromkeys(sample_values.tolist()))
            selected_sample = st.selectbox(
                "Select runtime observation",
                sample_options,
                format_func=lambda value: value if value else "Timestamp unavailable",
                key="traceiq_shap_sample",
            )
            selected_explanation = explanation_data.loc[
                sample_values.eq(selected_sample)
            ].copy()
        else:
            selected_explanation = explanation_data.copy()

        selected_explanation = selected_explanation.dropna(
            subset=["shap_value"]
        ).copy()
        selected_explanation["Direction"] = selected_explanation[
            "shap_value"
        ].apply(
            lambda value: (
                "Pushes toward anomaly" if value < 0
                else "Pushes toward normal" if value > 0
                else "Very little directional influence"
            )
        )
        selected_explanation["Absolute contribution"] = (
            selected_explanation["shap_value"].abs()
        )
        selected_explanation = selected_explanation.sort_values(
            "Absolute contribution", ascending=False
        )

        if not selected_explanation.empty:
            first = selected_explanation.iloc[0]
            st.info(
                f"**Largest contribution in this observation:** "
                f"{first['feature']} (SHAP {first['shap_value']:+.5f}) — "
                f"{first['Direction'].lower()}."
            )
            st.markdown("**How each feature influenced this observation**")
            st.caption(
                "Negative values lower the Isolation Forest decision score "
                "(toward anomaly); positive values raise it (toward normal)."
            )
            chart_frame = selected_explanation[
                ["feature", "shap_value"]
            ].set_index("feature")
            bar_chart(chart_frame, height=320)

            display_columns = [
                column for column in [
                    "feature", "feature_value", "shap_value", "Direction",
                    "anomaly_label", "anomaly_score",
                ]
                if column in selected_explanation.columns
            ]
            st.markdown("**Feature-by-feature explanation**")
            show_table(selected_explanation[display_columns])
        else:
            empty_state(
                "No usable SHAP values",
                "The selected observation does not contain numeric SHAP values.",
            )

        export_columns = [
            column for column in [
                "package_name", "timestamp", "feature", "feature_value",
                "shap_value", "anomaly_label", "anomaly_score",
                "dynamic_risk_score", "shap_expected_value", "explained_output",
            ]
            if column in explanation_data.columns
        ]
        downloadable_csv(
            explanation_data[export_columns],
            "traceiq_shap_explanations.csv",
            "Export all SHAP explanations",
        )

    with st.expander("How to understand SHAP — plain-language guide", expanded=True):
        st.markdown(
            "**What SHAP tells us**\\n"
            "SHAP estimates how much each measured feature contributed to the "
            "Isolation Forest decision score for an observation. It explains the "
            "model's output; it does not identify malicious intent.\\n\\n"
            "**How to read the sign in TraceIQ**\\n"
            "- **Negative SHAP value:** lowers the Isolation Forest decision score, "
            "pushing the result toward an anomaly.\\n"
            "- **Positive SHAP value:** raises the decision score, pushing the result "
            "toward a more normal observation.\\n"
            "- **Value near zero:** has little influence on that particular decision.\\n\\n"
            "**How to read global importance**\\n"
            "Mean absolute SHAP is the average size of a feature's contribution, "
            "ignoring whether it is positive or negative. A larger value means the "
            "feature had more influence on model outputs across the explained samples; "
            "it does not mean the feature is inherently dangerous.\\n\\n"
            "**Important:** SHAP values are not percentages, malware probabilities, "
            "or proof that an APK is malicious or safe. Their direction here applies "
            "to the Isolation Forest `decision_function` output."
        )



# ============================================================
# PAGE: METHODOLOGY & FUTURE SCOPE
# ============================================================

elif selected_page == "Methodology & Future Scope":
    page_header(
        "06 / Methodology & Future Scope",
        "Understand the assessment and what comes next",
        "A transparent overview of the analysis stages, scoring rules, and "
        "planned enhancements for future versions of TraceIQ.",
    )
    section_heading(
        "Analysis workflow",
        "Each stage has a distinct role in the TraceIQ pipeline.",
    )
    workflow_steps([
        ("01", "Static inspection", "Androguard extracts manifest permissions and component information."),
        ("02", "Dynamic collection", "ADB and the Android emulator support runtime feature collection."),
        ("03", "Anomaly detection", "Isolation Forest identifies observations that differ from its baseline."),
        ("04", "Explainability", "SHAP attributes contributions to features for the explained output."),
    ])

    section_heading(
        "Scoring rules",
        "These rules reflect the current app implementation.",
    )
    show_table(pd.DataFrame([
        {
            "Element": "Static score",
            "Current behaviour": (
                f"Sensitive permissions ×{STATIC_SCORE_RULES['permission'][0]} "
                f"(max {STATIC_SCORE_RULES['permission'][1]}), exported components "
                f"×{STATIC_SCORE_RULES['exported'][0]} (max {STATIC_SCORE_RULES['exported'][1]}), "
                f"services ×{STATIC_SCORE_RULES['service'][0]} (max {STATIC_SCORE_RULES['service'][1]}), "
                f"receivers ×{STATIC_SCORE_RULES['receiver'][0]} (max {STATIC_SCORE_RULES['receiver'][1]}); "
                "total capped at 100"
            ),
        },
        {"Element": "Dynamic score", "Current behaviour": "Read from dynamic_anomaly_results.csv"},
        {"Element": "Combined score", "Current behaviour": "50% static score + 50% dynamic score"},
        {
            "Element": "Risk categories",
            "Current behaviour": (
                f"LOW below {RISK_MEDIUM_THRESHOLD}; MEDIUM {RISK_MEDIUM_THRESHOLD}–"
                f"{RISK_HIGH_THRESHOLD - 0.01:g}; HIGH {RISK_HIGH_THRESHOLD} or above"
            ),
        },
        {"Element": "Isolation Forest", "Current behaviour": "-1 means flagged; 1 means not flagged"},
        {"Element": "SHAP", "Current behaviour": "Explains contributions to the model output being explained"},
    ]))

    section_heading(
        "Future scope",
        "Planned enhancements that can extend the current TraceIQ prototype.",
    )
    future_scope = [
        ("Expanded baseline dataset", "Add a larger, independently validated collection of benign and malicious APKs to broaden baseline coverage and support more rigorous evaluation."),
        ("Real-device testing", "Extend runtime experiments to physical Android devices and compare their observations with emulator-based results."),
        ("Advanced behavioural monitoring", "Explore additional runtime indicators and controlled interaction scenarios to increase behavioural coverage."),
        ("Model evaluation and calibration", "Evaluate against independently labelled APKs using precision, recall, F1-score, and false-positive rate; investigate calibration of the heuristic risk indicator."),
        ("Enhanced explainability", "Further improve SHAP visualizations and provide clearer per-observation explanations of the features influencing model outputs."),
    ]
    cards = "".join(
        f'<div class="tq-card"><div class="tq-limit-title">{esc(title)}</div>'
        f'<div class="tq-limit-copy">{esc(description)}</div></div>'
        for title, description in future_scope
    )
    render_html(
        f'<div class="tq-grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))">{cards}</div>'
    )
    notice(
        "The items above are proposed future enhancements, not capabilities claimed "
        "as already implemented in the current TraceIQ prototype."
    )


# ============================================================
# FOOTER
# ============================================================

render_footer()
