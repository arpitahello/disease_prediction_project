import os
import re
import base64
import pickle
import sqlite3
import hashlib
from datetime import datetime
from urllib.parse import quote

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
# heart.csv from Kaggle: check the dataset description for what target = 1 means.
#   True  -> target 1 = "has heart disease"  (what the old app assumed)
#   False -> target 1 = "no heart disease"   (set this if your test cases look reversed)
HEART_TARGET_1_MEANS_DISEASE = True

# Shown on the dashboard. Edit these to match the accuracy your notebooks report.
MODEL_ACCURACY = {"Diabetes": 97, "Heart disease": 83, "Parkinson's": 91}

st.set_page_config(page_title="MediPredict | Multiple Disease Prediction",
                   layout="wide",
                   page_icon="🩺")

working_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# BACKGROUND
#   Option 1: put a photo named  background.jpg  (or .jpeg / .png / .webp) next to app.py
#             -> it is used automatically as the page background inside the app.
#   Option 2: if there is no photo, a built-in blurred artwork is used.
# ---------------------------------------------------------------------------
BUILTIN_BG_SVG = """<svg xmlns='http://www.w3.org/2000/svg' width='1600' height='1000' viewBox='0 0 1600 1000'>
<defs>
<linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>
<stop offset='0' stop-color='#DDF3F0'/><stop offset='.5' stop-color='#E6EEFB'/><stop offset='1' stop-color='#EFE6FA'/>
</linearGradient>
<filter id='b' x='-50%' y='-50%' width='200%' height='200%'><feGaussianBlur stdDeviation='70'/></filter>
</defs>
<rect width='1600' height='1000' fill='url(#g)'/>
<g filter='url(#b)'>
<circle cx='220' cy='180' r='260' fill='#2DD4BF' opacity='.55'/>
<circle cx='1380' cy='160' r='290' fill='#60A5FA' opacity='.50'/>
<circle cx='1180' cy='860' r='300' fill='#A78BFA' opacity='.45'/>
<circle cx='330' cy='880' r='240' fill='#F9A8D4' opacity='.40'/>
</g>
<g fill='none' stroke='#0E9F8E' stroke-opacity='.18' stroke-width='5' stroke-linecap='round' stroke-linejoin='round'>
<polyline points='0,560 300,560 350,560 390,470 440,690 490,420 540,600 575,560 900,560 950,560 990,490 1040,650 1085,560 1600,560'/>
</g>
<g fill='#0B2545' fill-opacity='.07'>
<rect x='140' y='470' width='16' height='56' rx='4'/><rect x='120' y='490' width='56' height='16' rx='4'/>
<rect x='1300' y='640' width='16' height='56' rx='4'/><rect x='1280' y='660' width='56' height='16' rx='4'/>
<rect x='760' y='110' width='12' height='42' rx='3'/><rect x='745' y='125' width='42' height='12' rx='3'/>
<rect x='1010' y='830' width='12' height='42' rx='3'/><rect x='995' y='845' width='42' height='12' rx='3'/>
</g>
</svg>"""


def get_background_css_value():
    for ext in ("jpg", "jpeg", "png", "webp"):
        path = os.path.join(working_dir, f"background.{ext}")
        if os.path.exists(path):
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
            with open(path, "rb") as f:
                data = base64.b64encode(f.read()).decode()
            return f"url('data:image/{mime};base64,{data}')", True
    return f"url(\"data:image/svg+xml;utf8,{quote(BUILTIN_BG_SVG)}\")", False


BG_URL, HAS_PHOTO = get_background_css_value()
BG_WASH = "linear-gradient(rgba(244,248,252,.58), rgba(244,248,252,.70))," if HAS_PHOTO else ""

# ---------------------------------------------------------------------------
# THEME (CSS)
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Inter:wght@400;500;600&display=swap');

:root {
  --navy: #0B2545;
  --navy-2: #13315C;
  --teal: #0E9F8E;
  --teal-dark: #0A7C70;
  --ink: #12263F;
  --muted: #5B6B7F;
  --danger: #D64545;
  --ok: #138A5B;
}

html, body, .stApp, button, input, textarea, select, p, label, h1, h2, h3, div {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}
h1, h2, h3, .brand-name, .login-title, .section-title, .banner h2, .stat-num {
  font-family: 'Poppins', 'Segoe UI', system-ui, sans-serif;
}
/* never override the icon font */
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded,
span[class*="material"] { font-family: 'Material Symbols Rounded', 'Material Icons' !important; }

.stApp {
  background: __WASH__ __BG__;
  background-size: cover;
  background-position: center;
  background-attachment: fixed;
  color: var(--ink);
}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; }

/* ---------- sidebar (dark glass) ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(11,37,69,.95) 0%, rgba(19,49,92,.93) 100%);
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
  border-right: 1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] .stButton > button {
  background: rgba(255,255,255,0.10); color: #fff; border: 1px solid rgba(255,255,255,0.25);
}
[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,0.22); border-color: #fff; color: #fff; }
[data-testid="stSidebar"] .stButton > button p { color: #fff; }

.brand { display:flex; align-items:center; gap:.7rem; padding:.4rem .2rem 1rem .2rem; }
.brand-logo { width:44px; height:44px; border-radius:13px; background: linear-gradient(135deg,#14B8A6,#0E9F8E);
  display:flex; align-items:center; justify-content:center; font-size:1.45rem; box-shadow:0 6px 16px rgba(20,184,166,.45); }
.brand-name { font-weight:700; font-size:1.2rem; color:#fff; line-height:1.1; }
.brand-sub { font-size:.72rem; color:#9FB3CE; }

/* navigation = st.radio styled as menu */
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  width: 100%; padding: .7rem .95rem; border-radius: 12px; cursor: pointer;
  border: 1px solid transparent; transition: background .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #D7E2F0; font-weight: 500; font-size: .95rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,.10); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background: linear-gradient(135deg, #14B8A6 0%, #0A7C70 100%);
  box-shadow: 0 8px 18px rgba(20,184,166,.35);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color: #fff; font-weight: 700; }

.user-chip { display:flex; align-items:center; gap:.7rem; background: rgba(255,255,255,0.08);
  border:1px solid rgba(255,255,255,0.16); border-radius:14px; padding:.7rem .8rem; margin:1.2rem 0 .6rem 0; }
.avatar-sm { width:38px; height:38px; border-radius:50%; background:linear-gradient(135deg,#14B8A6,#6366F1);
  color:#fff; font-weight:700; display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.user-chip b { color:#fff; font-size:.92rem; display:block; line-height:1.2; }
.user-chip span { color:#9FB3CE; font-size:.76rem; }

/* ---------- headings ---------- */
.page-head { margin-bottom: 1.1rem; padding: 1.2rem 1.5rem; border-radius: 18px;
  background: rgba(255,255,255,.55); border: 1px solid rgba(255,255,255,.75);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 8px 28px rgba(16,42,67,.08); }
.page-head h1 { font-size: 1.8rem; font-weight: 700; color: var(--navy); margin: 0 0 .2rem 0; padding: 0; }
.page-head p { color: var(--muted); margin: 0; font-size: 1rem; }
.section-title { font-weight: 600; color: var(--navy); font-size: 1.05rem; margin: 1.1rem 0 .3rem 0;
  padding-left: .7rem; border-left: 4px solid var(--teal); }

/* ---------- forms = frosted glass cards ---------- */
[data-testid="stForm"] {
  background: rgba(255,255,255,.72); border: 1px solid rgba(255,255,255,.85); border-radius: 20px;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 10px 35px rgba(16,42,67,.10);
  padding: 1.4rem 1.6rem 1.3rem 1.6rem;
}

/* ---------- inputs ---------- */
[data-testid="stWidgetLabel"] p { font-weight: 600; color: var(--ink); font-size: .88rem; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] { border-radius: 10px; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--teal); box-shadow: 0 0 0 3px rgba(14,159,142,.20);
}

/* ---------- buttons ---------- */
.stButton > button, [data-testid="stFormSubmitButton"] > button {
  width: 100%; border-radius: 12px; font-weight: 600; padding: .6rem 1rem;
  border: 1px solid rgba(255,255,255,.9); background: rgba(255,255,255,.75); color: var(--navy);
  backdrop-filter: blur(8px); transition: all .18s ease;
}
.stButton > button:hover { border-color: var(--teal); color: var(--teal-dark); transform: translateY(-1px);
  box-shadow: 0 6px 16px rgba(14,159,142,.18); }
[data-testid="stFormSubmitButton"] > button {
  background: linear-gradient(135deg, #14B8A6 0%, var(--teal-dark) 100%);
  color: #fff; border: none; padding: .8rem 1rem; font-size: 1.02rem;
  box-shadow: 0 8px 20px rgba(14,159,142,.35);
}
[data-testid="stFormSubmitButton"] > button:hover { color: #fff; filter: brightness(1.07); transform: translateY(-2px);
  box-shadow: 0 12px 26px rgba(14,159,142,.42); }
[data-testid="stFormSubmitButton"] > button p { color: #fff; }

/* ---------- tabs ---------- */
[data-baseweb="tab-list"] { gap: .4rem; }
[data-baseweb="tab"] { font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: var(--teal); }

/* ---------- dashboard ---------- */
.banner {
  position: relative; overflow: hidden;
  background: linear-gradient(135deg, rgba(11,37,69,.95) 0%, rgba(27,79,114,.92) 100%); color:#fff;
  border-radius: 22px; padding: 2rem 2.2rem; margin-bottom: 1.2rem;
  box-shadow: 0 18px 40px rgba(11,37,69,.28);
}
.banner::after { content:''; position:absolute; width:280px; height:280px; right:-70px; top:-110px; border-radius:50%;
  background: radial-gradient(circle, rgba(20,184,166,.55), rgba(20,184,166,0) 70%); }
.banner h2 { color:#fff; margin:0 0 .3rem 0; font-size:1.7rem; font-weight:700; padding:0; position:relative; z-index:1; }
.banner p { color:#C5D3E6; margin:0; position:relative; z-index:1; }
.glass { background:rgba(255,255,255,.72); border:1px solid rgba(255,255,255,.9); border-radius:20px;
  padding:1.3rem 1.4rem; backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 10px 30px rgba(16,42,67,.09); }
.stat { display:flex; align-items:center; gap:1rem; }
.stat-ico { width:52px; height:52px; border-radius:15px; display:flex; align-items:center; justify-content:center;
  font-size:1.5rem; flex-shrink:0; }
.stat-num { font-size:1.7rem; font-weight:700; color:var(--navy); line-height:1.1; }
.stat-lbl { color:var(--muted); font-size:.85rem; }
.tile { background:rgba(255,255,255,.72); border:1px solid rgba(255,255,255,.9); border-radius:20px;
  padding:1.4rem 1.4rem 1.2rem 1.4rem; backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 10px 30px rgba(16,42,67,.09); height: 100%; transition: transform .2s ease, box-shadow .2s ease; }
.tile:hover { transform: translateY(-6px); box-shadow: 0 18px 40px rgba(14,159,142,.22); }
.tile-ico { width:50px; height:50px; border-radius:14px; background: linear-gradient(135deg,#CCFBF1,#E0E7FF);
  display:flex; align-items:center; justify-content:center; font-size:1.6rem; margin-bottom:.8rem; }
.tile h3 { margin:0 0 .3rem 0; font-size:1.15rem; color:var(--navy); font-weight:700; padding:0; }
.tile p { margin:0 0 .8rem 0; color:var(--muted); font-size:.9rem; line-height:1.5; }
.pill { display:inline-block; background:rgba(11,37,69,.07); color:var(--navy-2); border-radius:999px;
  padding:.2rem .65rem; font-size:.75rem; font-weight:600; margin-right:.3rem; }
.card-title { font-family:'Poppins',sans-serif; font-weight:600; color:var(--navy); font-size:1.05rem; margin:0 0 .8rem 0; }
.bar-row { margin-bottom:.9rem; }
.bar-top { display:flex; justify-content:space-between; font-size:.88rem; font-weight:600; color:var(--ink); margin-bottom:.3rem; }
.bar-bg { height:10px; border-radius:999px; background:rgba(11,37,69,.08); overflow:hidden; }
.bar-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#14B8A6,#6366F1); }
.act { display:flex; align-items:center; gap:.7rem; padding:.55rem 0; border-bottom:1px solid rgba(11,37,69,.07); font-size:.9rem; }
.act:last-child { border-bottom:none; }
.act small { color:var(--muted); margin-left:auto; }
.dot { width:10px; height:10px; border-radius:50%; flex-shrink:0; }
.dot.bad { background:var(--danger); } .dot.good { background:var(--ok); }
.empty { color:var(--muted); font-size:.9rem; padding:.6rem 0; }
.notice { background:rgba(255,248,230,.85); border:1px solid #F5DFA0; color:#7A5B00; border-radius:14px;
  padding:.8rem 1rem; font-size:.88rem; margin-top:1.2rem; }

/* ---------- profile ---------- */
.profile-card { text-align:center; }
.avatar-lg { width:104px; height:104px; border-radius:50%; margin:.3rem auto 1rem auto;
  background:linear-gradient(135deg,#14B8A6,#6366F1); color:#fff; font-family:'Poppins',sans-serif;
  font-size:2.4rem; font-weight:700; display:flex; align-items:center; justify-content:center;
  box-shadow:0 12px 28px rgba(99,102,241,.35); border:4px solid #fff; }
.profile-name { font-family:'Poppins',sans-serif; font-size:1.4rem; font-weight:700; color:var(--navy); }
.profile-user { color:var(--muted); margin-bottom:1rem; }
.info-row { display:flex; justify-content:space-between; gap:1rem; padding:.7rem 0; border-top:1px solid rgba(11,37,69,.08);
  text-align:left; font-size:.92rem; }
.info-row span { color:var(--muted); }
.info-row b { color:var(--ink); word-break:break-all; text-align:right; }

/* ---------- result ---------- */
.result { border-radius:20px; padding:1.5rem 1.7rem; margin-top:1.2rem; display:flex; gap:1rem; align-items:flex-start;
  backdrop-filter: blur(14px); box-shadow: 0 12px 32px rgba(16,42,67,.12); animation: pop .45s ease; }
.result.bad { background:rgba(253,236,236,.92); border:1px solid #F4C2C2; }
.result.good { background:rgba(230,246,238,.92); border:1px solid #B8E4CD; }
.result-ico { font-size:2.2rem; line-height:1; }
.result h3 { margin:0 0 .25rem 0; font-size:1.3rem; font-weight:700; padding:0; }
.result.bad h3 { color:var(--danger); }
.result.good h3 { color:var(--ok); }
.result p { margin:0; color:#33475B; font-size:.93rem; line-height:1.5; }
@keyframes pop { from { opacity:0; transform: translateY(14px) scale(.98); } to { opacity:1; transform:none; } }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""
st.markdown(CSS.replace("__WASH__", BG_WASH).replace("__BG__", BG_URL), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# LOGIN-PAGE THEME (purple card layout)
# ---------------------------------------------------------------------------
AUTH_CSS = """
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.stApp {
  background:
    radial-gradient(circle at 12% 18%, rgba(255,255,255,.28) 0, rgba(255,255,255,0) 28%),
    radial-gradient(circle at 88% 85%, rgba(129,140,248,.55) 0, rgba(129,140,248,0) 35%),
    linear-gradient(135deg, #C4B5FD 0%, #A78BFA 40%, #8B5CF6 100%);
  background-attachment: fixed;
}
.block-container { max-width: 1120px; padding-top: 3rem; }
.st-key-authpanel {
  background: #fff; border-radius: 22px; padding: 2.6rem 2.4rem; border: none;
  box-shadow: 0 30px 70px rgba(67,31,140,.35);
}
.st-key-authpanel [data-testid="stForm"] {
  background: transparent; border: none; box-shadow: none; padding: 0;
  backdrop-filter: none; -webkit-backdrop-filter: none;
}
.st-key-authpanel [data-baseweb="input"] { background: #fff; border: 1px solid #CBD5E1; border-radius: 8px; }
.st-key-authpanel [data-baseweb="input"]:focus-within { border-color: #7C3AED; box-shadow: 0 0 0 3px rgba(124,58,237,.18); }
.st-key-authpanel [data-testid="stFormSubmitButton"] > button {
  background: #7C3AED; box-shadow: 0 8px 18px rgba(124,58,237,.35); border-radius: 8px; letter-spacing: .06em;
  font-size: .9rem; text-transform: uppercase;
}
.st-key-authpanel [data-testid="stFormSubmitButton"] > button:hover { filter: brightness(1.08); }
.auth-title { font-family:'Poppins',sans-serif; font-size:2rem; font-weight:700; color:#0F172A; margin:0 0 .2rem 0; }
.auth-sub { color:#64748B; font-size:.92rem; margin-bottom:.6rem; }
.st-key-goto_signup button, .st-key-goto_login button {
  background: none; border: none; box-shadow: none; color: #7C3AED; font-weight: 700; text-decoration: underline;
  padding: .2rem 0; width: auto; backdrop-filter: none;
}
.st-key-goto_signup button:hover, .st-key-goto_login button:hover { background: none; color: #5B21B6; transform: none; box-shadow: none; }
.art { width: 100%; height: auto; max-height: 470px; }
.art .float1 { animation: bob 5s ease-in-out infinite; }
.art .float2 { animation: bob 6.5s ease-in-out infinite reverse; }
.art .float3 { animation: bob 7.5s ease-in-out infinite; }
.art .ecgline { stroke-dasharray: 600; stroke-dashoffset: 600; animation: draw 3.5s linear infinite; }
@keyframes bob { 0%,100% { transform: translateY(0) } 50% { transform: translateY(-12px) } }
@keyframes draw { 0% { stroke-dashoffset: 600; } 60% { stroke-dashoffset: 0; } 100% { stroke-dashoffset: -600; } }
@media (max-width: 800px) { .art { display: none; } }
</style>
"""

# Illustration for the login page, drawn for this project (monitor with ECG, risk bars, disease icons)
AUTH_ART = (
    '<svg class="art" viewBox="0 0 520 440" xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="262" cy="215" r="196" fill="#EDE9FE"/>'
    '<circle cx="262" cy="215" r="150" fill="#F5F3FF"/>'
    # monitor
    '<rect x="92" y="78" width="316" height="210" rx="18" fill="#7C3AED"/>'
    '<rect x="104" y="90" width="292" height="186" rx="10" fill="#FFFFFF"/>'
    '<rect x="104" y="90" width="292" height="30" rx="10" fill="#EDE9FE"/>'
    '<circle cx="122" cy="105" r="5" fill="#F472B6"/><circle cx="138" cy="105" r="5" fill="#FBBF24"/><circle cx="154" cy="105" r="5" fill="#34D399"/>'
    '<text x="176" y="109" font-family="Poppins,Segoe UI,sans-serif" font-size="12" font-weight="600" fill="#6D28D9">Health Monitor</text>'
    '<polyline class="ecgline" points="118,185 166,185 182,150 200,222 220,132 242,206 258,185 300,185 316,168 332,200 348,185 384,185" '
    'fill="none" stroke="#7C3AED" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
    '<rect x="122" y="236" width="48" height="26" rx="6" fill="#DDD6FE"/>'
    '<rect x="180" y="236" width="48" height="26" rx="6" fill="#C4B5FD"/>'
    '<rect x="238" y="236" width="48" height="26" rx="6" fill="#A78BFA"/>'
    '<rect x="296" y="236" width="82" height="26" rx="6" fill="#8B5CF6"/>'
    '<text x="337" y="254" font-family="Poppins,Segoe UI,sans-serif" font-size="11" font-weight="600" fill="#fff" text-anchor="middle">Low risk</text>'
    '<rect x="222" y="288" width="56" height="30" fill="#A78BFA"/>'
    '<rect x="176" y="316" width="148" height="12" rx="6" fill="#7C3AED"/>'
    # floating disease icons
    '<g class="float1"><circle cx="74" cy="118" r="30" fill="#FB923C"/><text x="74" y="129" font-size="28" text-anchor="middle">🩸</text></g>'
    '<g class="float2"><circle cx="452" cy="96" r="28" fill="#F472B6"/><text x="452" y="107" font-size="26" text-anchor="middle">❤️</text></g>'
    '<g class="float3"><circle cx="458" cy="236" r="30" fill="#60A5FA"/><text x="458" y="247" font-size="28" text-anchor="middle">🧠</text></g>'
    '<g class="float2"><circle cx="64" cy="262" r="24" fill="#34D399"/>'
    '<path d="M54 262 l7 8 l13 -15" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></g>'
    # shield badge
    '<g class="float1"><path d="M400 300 l34 12 v28 c0 22 -16 36 -34 44 c-18 -8 -34 -22 -34 -44 v-28 z" fill="#22C55E"/>'
    '<path d="M384 346 l12 12 l22 -24" fill="none" stroke="#fff" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/></g>'
    # books and plant
    '<rect x="120" y="340" width="14" height="52" rx="3" fill="#FBBF24"/><rect x="136" y="334" width="14" height="58" rx="3" fill="#7C3AED"/>'
    '<rect x="152" y="344" width="14" height="48" rx="3" fill="#34D399"/>'
    '<path d="M300 392 h50 l-6 -40 h-38 z" fill="#6D28D9"/>'
    '<ellipse cx="318" cy="338" rx="12" ry="30" fill="#F472B6" transform="rotate(-24 318 338)"/>'
    '<ellipse cx="338" cy="334" rx="12" ry="32" fill="#7C3AED" transform="rotate(22 338 334)"/>'
    '<ellipse cx="328" cy="330" rx="9" ry="30" fill="#A78BFA"/>'
    '<text x="260" y="424" font-family="Poppins,Segoe UI,sans-serif" font-size="15" font-weight="600" fill="#6D28D9" text-anchor="middle">Diabetes · Heart · Parkinson\'s</text>'
    '</svg>'
)


# ---------------------------------------------------------------------------
# UI HELPERS
# ---------------------------------------------------------------------------
def page_header(title, subtitle):
    st.markdown(f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def show_result(positive, message, advice):
    """Result card. `message` is the exact sentence the model's output maps to."""
    cls, icon = ("bad", "⚠️") if positive else ("good", "✅")
    st.markdown(
        f'<div class="result {cls}"><div class="result-ico">{icon}</div>'
        f'<div><h3>{message}</h3><p>{advice}</p></div></div>',
        unsafe_allow_html=True)


def warn_missing(labels):
    st.warning("Please fill in every field before checking. Missing: " + ", ".join(labels) + ".")


def fill_values(values):
    for k, v in values.items():
        st.session_state[k] = v


def log_prediction(test, positive):
    """Remember this session's results for the dashboard."""
    st.session_state.history.append({"test": test, "positive": bool(positive),
                                     "time": datetime.now().strftime("%H:%M")})


def initials(name):
    parts = [p for p in name.split() if p]
    if not parts:
        return "?"
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


DISCLAIMER = ("This tool is a college machine-learning project. It is not a medical device "
              "and its output is not a diagnosis. Please consult a qualified doctor for any health concern.")

SELECT_HINT = "Select an option"


# ---------------------------------------------------------------------------
# AUTH (SQLite database stored next to app.py)
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(working_dir, "users.db")


def get_auth_connection():
    return sqlite3.connect(DB_PATH)


def init_auth_db():
    conn = get_auth_connection()
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
                        username TEXT PRIMARY KEY,
                        full_name TEXT NOT NULL,
                        email TEXT NOT NULL,
                        password_hash TEXT NOT NULL)""")
    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def username_exists(username):
    conn = get_auth_connection()
    row = conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return row is not None


def create_user(username, full_name, email, password):
    conn = get_auth_connection()
    conn.execute("INSERT INTO users (username, full_name, email, password_hash) VALUES (?, ?, ?, ?)",
                 (username, full_name, email, hash_password(password)))
    conn.commit()
    conn.close()


def verify_user(username, password):
    conn = get_auth_connection()
    row = conn.execute("SELECT full_name FROM users WHERE username = ? AND password_hash = ?",
                       (username, hash_password(password))).fetchone()
    conn.close()
    return row[0] if row else None


def get_user_profile(username):
    conn = get_auth_connection()
    row = conn.execute("SELECT full_name, email FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return row if row else ("", "")


def count_users():
    conn = get_auth_connection()
    n = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    conn.close()
    return n


def update_password(username, new_password):
    conn = get_auth_connection()
    conn.execute("UPDATE users SET password_hash = ? WHERE username = ?",
                 (hash_password(new_password), username))
    conn.commit()
    conn.close()


init_auth_db()

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.full_name = ""
    st.session_state.username = ""
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"
if "history" not in st.session_state:
    st.session_state.history = []


def set_mode(mode):
    st.session_state.auth_mode = mode


# ---------------------------------------------------------------------------
# LOGIN / SIGN-UP PAGE
# ---------------------------------------------------------------------------
def auth_page():
    st.markdown(AUTH_CSS, unsafe_allow_html=True)

    with st.container(border=True, key="authpanel"):
        left, right = st.columns([1, 1.15], gap="large", vertical_alignment="center")

        with left:
            if st.session_state.auth_mode == "login":
                st.markdown('<div class="auth-title">Login</div>'
                            '<div class="auth-sub">Welcome back. Log in to run your health screenings.</div>',
                            unsafe_allow_html=True)
                if st.session_state.pop("signup_ok", False):
                    st.success("Account created. Log in to continue.")
                with st.form("login_form"):
                    l_user = st.text_input("Username", placeholder="Enter your username")
                    l_pass = st.text_input("Password", type="password", placeholder="Enter your password")
                    login_clicked = st.form_submit_button("Login")
                if login_clicked:
                    name = verify_user(l_user.strip().lower(), l_pass)
                    if name:
                        st.session_state.logged_in = True
                        st.session_state.full_name = name
                        st.session_state.username = l_user.strip().lower()
                        st.session_state.just_logged_in = True
                        st.rerun()
                    else:
                        st.error("Incorrect username or password. Check both and try again.")
                st.markdown('<div class="auth-sub" style="margin:.8rem 0 0 0">Don\'t have an account yet?</div>',
                            unsafe_allow_html=True)
                st.button("Sign up", key="goto_signup", on_click=set_mode, args=("signup",))
            else:
                st.markdown('<div class="auth-title">Sign up</div>'
                            '<div class="auth-sub">Create your account in a few seconds.</div>',
                            unsafe_allow_html=True)
                with st.form("signup_form"):
                    s_name = st.text_input("Full name", placeholder="e.g. Arpita Nayak")
                    s_email = st.text_input("Email address", placeholder="you@example.com")
                    s_user = st.text_input("Username", placeholder="letters, numbers or underscore")
                    c1, c2 = st.columns(2)
                    with c1:
                        s_pass = st.text_input("Password", type="password", placeholder="6 characters or more")
                    with c2:
                        s_pass2 = st.text_input("Confirm password", type="password", placeholder="Repeat password")
                    signup_clicked = st.form_submit_button("Create account")
                if signup_clicked:
                    u = s_user.strip().lower()
                    if not (s_name.strip() and s_email.strip() and u and s_pass):
                        st.error("Fill in every field to create your account.")
                    elif not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", s_email.strip()):
                        st.error("Enter a valid email address, for example name@example.com.")
                    elif not re.match(r"^[a-z0-9_]{3,}$", u):
                        st.error("Username must be at least 3 characters: letters, numbers or underscore only.")
                    elif len(s_pass) < 6:
                        st.error("Password must be at least 6 characters.")
                    elif s_pass != s_pass2:
                        st.error("The two passwords don't match.")
                    elif username_exists(u):
                        st.error("That username is taken. Choose another one.")
                    else:
                        create_user(u, s_name.strip(), s_email.strip(), s_pass)
                        st.session_state.signup_ok = True
                        st.session_state.auth_mode = "login"
                        st.rerun()
                st.markdown('<div class="auth-sub" style="margin:.8rem 0 0 0">Already have an account?</div>',
                            unsafe_allow_html=True)
                st.button("Login", key="goto_login", on_click=set_mode, args=("login",))

        with right:
            st.markdown(AUTH_ART, unsafe_allow_html=True)


if not st.session_state.logged_in:
    auth_page()
    st.stop()

if st.session_state.pop("just_logged_in", False):
    st.toast(f"Welcome, {st.session_state.full_name}!", icon="👋")


# ---------------------------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------------------------
try:
    diabetes_model = pickle.load(open(f'{working_dir}/saved_models/diabetes_model.sav', 'rb'))
    heart_package = pickle.load(open(f'{working_dir}/saved_models/heart_disease_model.sav', 'rb'))
    parkinsons_model = pickle.load(open(f'{working_dir}/saved_models/parkinsons_model.sav', 'rb'))
except FileNotFoundError as e:
    st.error(f"Model file not found: {e.filename}. Keep the three .sav files inside the "
             "'saved_models' folder next to app.py.")
    st.stop()

if not hasattr(diabetes_model, 'named_steps'):
    st.error('saved_models/diabetes_model.sav is the OLD diabetes model. '
             'Replace it with the new trained_model.sav from the 100k-row notebook (renamed to diabetes_model.sav).')
    st.stop()

# heart model package: model + scaler + column lists
heart_disease_model = heart_package['model']
heart_disease_scaler = heart_package['scaler']
heart_disease_scale_columns = heart_package['scale_columns']
heart_disease_feature_columns = heart_package['feature_columns']


def predict_heart_disease(raw_input):
    row = pd.DataFrame([raw_input])
    cat_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    row[cat_cols] = row[cat_cols].astype(int)
    row = pd.get_dummies(row, columns=cat_cols)
    row = row.reindex(columns=heart_disease_feature_columns, fill_value=0)
    row[heart_disease_scale_columns] = heart_disease_scaler.transform(row[heart_disease_scale_columns])
    return heart_disease_model.predict(row)[0]


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
NAV = {
    'Dashboard': '🏠  Dashboard',
    'Diabetes Prediction': '🩸  Diabetes Prediction',
    'Heart Disease Prediction': '❤️  Heart Disease Prediction',
    'Parkinsons Prediction': '🧠  Parkinson\'s Prediction',
    'My Profile': '👤  My Profile',
}

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-logo">🩺</div>'
                '<div><div class="brand-name">MediPredict</div>'
                '<div class="brand-sub">Multiple Disease Prediction</div></div></div>',
                unsafe_allow_html=True)

    selected = st.radio("Menu", list(NAV), format_func=NAV.get, label_visibility="collapsed", key="nav")

    st.markdown(f'<div class="user-chip"><div class="avatar-sm">{initials(st.session_state.full_name)}</div>'
                f'<div><b>{st.session_state.full_name}</b><span>@{st.session_state.username}</span></div></div>',
                unsafe_allow_html=True)
    if st.button("Log out"):
        st.session_state.logged_in = False
        st.session_state.full_name = ""
        st.session_state.username = ""
        st.session_state.history = []
        st.session_state.auth_mode = "login"
        st.rerun()


# ---------------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------------
if selected == 'Dashboard':
    first = st.session_state.full_name.split()[0] if st.session_state.full_name else "there"
    st.markdown(f'<div class="banner"><h2>Hello, {first} 👋</h2>'
                '<p>Pick a screening from the menu, enter the values and get an instant result.</p></div>',
                unsafe_allow_html=True)

    hist = st.session_state.history
    n_tests = len(hist)
    n_pos = sum(1 for h in hist if h["positive"])

    s1, s2, s3, s4 = st.columns(4, gap="medium")
    stats = [
        (s1, "#E0E7FF", "🧪", n_tests, "Tests run this session"),
        (s2, "#FDECEC", "⚠️", n_pos, "Positive findings"),
        (s3, "#E6F6EE", "✅", n_tests - n_pos, "Negative findings"),
        (s4, "#CCFBF1", "👥", count_users(), "Registered users"),
    ]
    for col, bg, ico, num, lbl in stats:
        with col:
            st.markdown(f'<div class="glass stat"><div class="stat-ico" style="background:{bg}">{ico}</div>'
                        f'<div><div class="stat-num">{num}</div><div class="stat-lbl">{lbl}</div></div></div>',
                        unsafe_allow_html=True)

    st.markdown('<div style="height:1.1rem"></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown('<div class="tile"><div class="tile-ico">🩸</div><h3>Diabetes</h3>'
                    '<p>Uses age, BMI, HbA1c, blood glucose and medical history to estimate diabetes.</p>'
                    '<span class="pill">8 inputs</span><span class="pill">100k records</span></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="tile"><div class="tile-ico">❤️</div><h3>Heart disease</h3>'
                    '<p>Uses blood pressure, cholesterol, ECG results and exercise tests to flag heart disease.</p>'
                    '<span class="pill">13 inputs</span><span class="pill">KNN model</span></div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="tile"><div class="tile-ico">🧠</div><h3>Parkinson\'s</h3>'
                    '<p>Uses 22 voice measurements such as jitter, shimmer and HNR to detect Parkinson\'s.</p>'
                    '<span class="pill">22 inputs</span><span class="pill">Voice data</span></div>',
                    unsafe_allow_html=True)

    st.markdown('<div style="height:1.1rem"></div>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="medium")
    with left:
        bars = "".join(
            f'<div class="bar-row"><div class="bar-top"><span>{name}</span><span>{acc}%</span></div>'
            f'<div class="bar-bg"><div class="bar-fill" style="width:{acc}%"></div></div></div>'
            for name, acc in MODEL_ACCURACY.items())
        st.markdown('<div class="glass"><div class="card-title">Model accuracy</div>' + bars +
                    '<div class="stat-lbl">Approximate accuracy from our test data.</div></div>',
                    unsafe_allow_html=True)
    with right:
        if hist:
            rows = "".join(
                f'<div class="act"><span class="dot {"bad" if h["positive"] else "good"}"></span>'
                f'<span>{h["test"]}: <b>{"positive" if h["positive"] else "negative"}</b></span>'
                f'<small>{h["time"]}</small></div>'
                for h in reversed(hist[-5:]))
        else:
            rows = '<div class="empty">No tests yet. Open a screening from the menu to get started.</div>'
        st.markdown('<div class="glass"><div class="card-title">Recent activity</div>' + rows + '</div>',
                    unsafe_allow_html=True)

    st.markdown(f'<div class="notice"><b>Please note.</b> {DISCLAIMER}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# MY PROFILE
# ---------------------------------------------------------------------------
if selected == 'My Profile':
    page_header("My Profile", "Your account details.")
    full_name, email = get_user_profile(st.session_state.username)
    hist = st.session_state.history

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.markdown(
            f'<div class="glass profile-card"><div class="avatar-lg">{initials(full_name)}</div>'
            f'<div class="profile-name">{full_name}</div>'
            f'<div class="profile-user">@{st.session_state.username}</div>'
            f'<div class="info-row"><span>Email</span><b>{email}</b></div>'
            f'<div class="info-row"><span>Username</span><b>{st.session_state.username}</b></div>'
            f'<div class="info-row"><span>Tests this session</span><b>{len(hist)}</b></div>'
            f'</div>', unsafe_allow_html=True)

    with right:
        section("Change password")
        with st.form("password_form"):
            old_pw = st.text_input("Current password", type="password", placeholder="Enter current password")
            c1, c2 = st.columns(2)
            with c1:
                new_pw = st.text_input("New password", type="password", placeholder="6 characters or more")
            with c2:
                new_pw2 = st.text_input("Confirm new password", type="password", placeholder="Repeat new password")
            pw_clicked = st.form_submit_button("Update password")
        if pw_clicked:
            if not (old_pw and new_pw and new_pw2):
                st.error("Fill in all three password fields.")
            elif verify_user(st.session_state.username, old_pw) is None:
                st.error("Your current password is incorrect.")
            elif len(new_pw) < 6:
                st.error("The new password must be at least 6 characters.")
            elif new_pw != new_pw2:
                st.error("The two new passwords don't match.")
            else:
                update_password(st.session_state.username, new_pw)
                st.success("Password updated.")


# ---------------------------------------------------------------------------
# DIABETES
# ---------------------------------------------------------------------------
DIAB_KEYS = ['d_gender', 'd_age', 'd_bmi', 'd_hyp', 'd_heart', 'd_smoke', 'd_hba1c', 'd_glucose']
DIAB_BLANK = {k: None for k in DIAB_KEYS}
DIAB_SAMPLE_HIGH = dict(d_gender='Male', d_age=60, d_bmi=35.0, d_hyp='Yes', d_heart='Yes',
                        d_smoke='former', d_hba1c=8.2, d_glucose=250)
DIAB_SAMPLE_LOW = dict(d_gender='Female', d_age=25, d_bmi=22.0, d_hyp='No', d_heart='No',
                       d_smoke='never', d_hba1c=4.8, d_glucose=90)

if selected == 'Diabetes Prediction':
    page_header("Diabetes Prediction", "Enter the patient's details to check for diabetes.")

    b1, b2, b3, _ = st.columns([1, 1, 1, 1.2])
    with b1:
        st.button("Load sample: high risk", on_click=fill_values, args=(DIAB_SAMPLE_HIGH,), key="d_ex_hi")
    with b2:
        st.button("Load sample: low risk", on_click=fill_values, args=(DIAB_SAMPLE_LOW,), key="d_ex_lo")
    with b3:
        st.button("Clear all", on_click=fill_values, args=(DIAB_BLANK,), key="d_ex_clear")

    with st.form("diabetes_form"):
        section("Patient profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox('Gender', ['Female', 'Male'], index=None, placeholder=SELECT_HINT, key='d_gender')
        with c2:
            age = st.number_input('Age (years)', min_value=1, max_value=120, value=None, step=1,
                                  placeholder="e.g. 45", key='d_age')
        with c3:
            bmi = st.number_input('BMI (kg/m²)', min_value=10.0, max_value=100.0, value=None, step=0.1,
                                  placeholder="e.g. 24.5", key='d_bmi')

        section("Medical history")
        c1, c2, c3 = st.columns(3)
        with c1:
            hypertension = st.selectbox('Hypertension', ['No', 'Yes'], index=None, placeholder=SELECT_HINT, key='d_hyp')
        with c2:
            heart_disease = st.selectbox('Heart disease', ['No', 'Yes'], index=None, placeholder=SELECT_HINT, key='d_heart')
        with c3:
            smoking_history = st.selectbox('Smoking history',
                                           ['never', 'No Info', 'current', 'former', 'not current', 'ever'],
                                           index=None, placeholder=SELECT_HINT, key='d_smoke')

        section("Lab results")
        c1, c2, c3 = st.columns(3)
        with c1:
            hba1c = st.number_input('HbA1c level (%)', min_value=3.0, max_value=15.0, value=None, step=0.1,
                                    placeholder="e.g. 5.5", key='d_hba1c')
        with c2:
            glucose = st.number_input('Blood glucose level (mg/dL)', min_value=50, max_value=500, value=None, step=1,
                                      placeholder="e.g. 120", key='d_glucose')

        submitted = st.form_submit_button('Check diabetes risk')

    if submitted:
        fields = {'Gender': gender, 'Age': age, 'BMI': bmi, 'Hypertension': hypertension,
                  'Heart disease': heart_disease, 'Smoking history': smoking_history,
                  'HbA1c level': hba1c, 'Blood glucose level': glucose}
        missing = [name for name, v in fields.items() if v is None]
        if missing:
            warn_missing(missing)
        else:
            # the new model needs a table with these exact column names
            user_input = pd.DataFrame([{
                'gender': gender,
                'age': float(age),
                'hypertension': 1 if hypertension == 'Yes' else 0,
                'heart_disease': 1 if heart_disease == 'Yes' else 0,
                'smoking_history': smoking_history,
                'bmi': float(bmi),
                'HbA1c_level': float(hba1c),
                'blood_glucose_level': int(glucose),
            }])

            diab_prediction = diabetes_model.predict(user_input)
            log_prediction("Diabetes", diab_prediction[0] == 1)

            if diab_prediction[0] == 1:
                show_result(True, 'The person is diabetic',
                            'The model found a diabetic pattern in these values. Confirm with a fasting glucose '
                            'test and talk to a doctor.')
            else:
                show_result(False, 'The person is not diabetic',
                            'These values do not match a diabetic pattern. Regular check-ups and a healthy '
                            'lifestyle still matter.')
    st.caption(DISCLAIMER)


# ---------------------------------------------------------------------------
# HEART DISEASE
# ---------------------------------------------------------------------------
HEART_KEYS = ['h_age', 'h_sex', 'h_cp', 'h_trestbps', 'h_chol', 'h_fbs', 'h_restecg', 'h_thalach',
              'h_exang', 'h_oldpeak', 'h_slope', 'h_ca', 'h_thal']
HEART_BLANK = {k: None for k in HEART_KEYS}
# real rows from heart.csv: first row with target 1, first row with target 0
HEART_ROW_T1 = dict(h_age=63, h_sex=1, h_cp=3, h_trestbps=145, h_chol=233, h_fbs=1, h_restecg=0,
                    h_thalach=150, h_exang=0, h_oldpeak=2.3, h_slope=0, h_ca=0, h_thal=1)
HEART_ROW_T0 = dict(h_age=67, h_sex=1, h_cp=0, h_trestbps=160, h_chol=286, h_fbs=0, h_restecg=0,
                    h_thalach=108, h_exang=1, h_oldpeak=1.5, h_slope=1, h_ca=3, h_thal=2)

if selected == 'Heart Disease Prediction':
    page_header("Heart Disease Prediction", "Enter the clinical measurements to check for heart disease.")

    # sample buttons follow whatever target=1 means in your dataset
    sick_row = HEART_ROW_T1 if HEART_TARGET_1_MEANS_DISEASE else HEART_ROW_T0
    healthy_row = HEART_ROW_T0 if HEART_TARGET_1_MEANS_DISEASE else HEART_ROW_T1

    b1, b2, b3, _ = st.columns([1, 1, 1, 1.2])
    with b1:
        st.button("Load sample: heart disease", on_click=fill_values, args=(sick_row,), key="h_ex_sick")
    with b2:
        st.button("Load sample: healthy", on_click=fill_values, args=(healthy_row,), key="h_ex_ok")
    with b3:
        st.button("Clear all", on_click=fill_values, args=(HEART_BLANK,), key="h_ex_clear")

    SEX = {0: "Female", 1: "Male"}
    CP = {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"}
    FBS = {0: "No (120 mg/dl or less)", 1: "Yes (above 120 mg/dl)"}
    ECG = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
    YN = {0: "No", 1: "Yes"}
    SLOPE = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
    CA = {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels", 4: "4 vessels"}
    THAL = {0: "0: Null", 1: "1: Fixed defect", 2: "2: Normal", 3: "3: Reversible defect"}

    with st.form("heart_form"):
        section("Patient profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input('Age (years)', min_value=1, max_value=120, value=None, step=1,
                                  placeholder="e.g. 55", key='h_age')
        with c2:
            sex = st.selectbox('Sex', list(SEX), format_func=SEX.get, index=None, placeholder=SELECT_HINT, key='h_sex')
        with c3:
            cp = st.selectbox('Chest pain type', list(CP), format_func=CP.get, index=None,
                              placeholder=SELECT_HINT, key='h_cp')

        section("Vitals and blood tests")
        c1, c2, c3 = st.columns(3)
        with c1:
            trestbps = st.number_input('Resting blood pressure (mm Hg)', min_value=80, max_value=250, value=None,
                                       step=1, placeholder="e.g. 130", key='h_trestbps')
        with c2:
            chol = st.number_input('Serum cholesterol (mg/dl)', min_value=100, max_value=600, value=None,
                                   step=1, placeholder="e.g. 240", key='h_chol')
        with c3:
            fbs = st.selectbox('Fasting blood sugar above 120 mg/dl', list(FBS), format_func=FBS.get, index=None,
                               placeholder=SELECT_HINT, key='h_fbs')

        section("ECG and exercise test")
        c1, c2, c3 = st.columns(3)
        with c1:
            restecg = st.selectbox('Resting ECG result', list(ECG), format_func=ECG.get, index=None,
                                   placeholder=SELECT_HINT, key='h_restecg')
        with c2:
            thalach = st.number_input('Maximum heart rate achieved (bpm)', min_value=60, max_value=220, value=None,
                                      step=1, placeholder="e.g. 150", key='h_thalach')
        with c3:
            exang = st.selectbox('Exercise-induced angina', list(YN), format_func=YN.get, index=None,
                                 placeholder=SELECT_HINT, key='h_exang')
        c1, c2, c3 = st.columns(3)
        with c1:
            oldpeak = st.number_input('ST depression (exercise vs rest)', min_value=0.0, max_value=10.0, value=None,
                                      step=0.1, placeholder="e.g. 1.0", key='h_oldpeak')
        with c2:
            slope = st.selectbox('Slope of peak exercise ST segment', list(SLOPE), format_func=SLOPE.get, index=None,
                                 placeholder=SELECT_HINT, key='h_slope')
        with c3:
            ca = st.selectbox('Major vessels coloured by fluoroscopy', list(CA), format_func=CA.get, index=None,
                              placeholder=SELECT_HINT, key='h_ca')
        c1, c2, c3 = st.columns(3)
        with c1:
            thal = st.selectbox('Thalassemia (thal)', list(THAL), format_func=THAL.get, index=None,
                                placeholder=SELECT_HINT, key='h_thal')

        submitted = st.form_submit_button('Check heart disease risk')

    if submitted:
        fields = {'Age': age, 'Sex': sex, 'Chest pain type': cp, 'Resting blood pressure': trestbps,
                  'Serum cholesterol': chol, 'Fasting blood sugar': fbs, 'Resting ECG result': restecg,
                  'Maximum heart rate': thalach, 'Exercise-induced angina': exang, 'ST depression': oldpeak,
                  'Slope of ST segment': slope, 'Major vessels': ca, 'Thalassemia': thal}
        missing = [name for name, v in fields.items() if v is None]
        if missing:
            warn_missing(missing)
        else:
            raw = {'age': float(age), 'sex': int(sex), 'cp': int(cp), 'trestbps': float(trestbps),
                   'chol': float(chol), 'fbs': int(fbs), 'restecg': int(restecg), 'thalach': float(thalach),
                   'exang': int(exang), 'oldpeak': float(oldpeak), 'slope': int(slope), 'ca': int(ca),
                   'thal': int(thal)}
            heart_prediction = predict_heart_disease(raw)

            has_disease = (heart_prediction == 1) if HEART_TARGET_1_MEANS_DISEASE else (heart_prediction == 0)
            log_prediction("Heart disease", has_disease)
            if has_disease:
                show_result(True, 'The person is having heart disease',
                            'The model found a pattern linked with heart disease. Please see a cardiologist for proper tests.')
            else:
                show_result(False, 'The person does not have any heart disease',
                            'The model found no pattern linked with heart disease for these values.')
    st.caption(DISCLAIMER)


# ---------------------------------------------------------------------------
# PARKINSON'S
# ---------------------------------------------------------------------------
PD_GROUPS = ["Frequency", "Jitter", "Shimmer", "Noise and nonlinear"]
# (key, label, group) - ORDER MUST MATCH THE TRAINING COLUMNS
PD_FIELDS = [
    ('fo', 'MDVP:Fo(Hz)', 'Frequency'), ('fhi', 'MDVP:Fhi(Hz)', 'Frequency'), ('flo', 'MDVP:Flo(Hz)', 'Frequency'),
    ('jit', 'MDVP:Jitter(%)', 'Jitter'), ('jitabs', 'MDVP:Jitter(Abs)', 'Jitter'), ('rap', 'MDVP:RAP', 'Jitter'),
    ('ppq', 'MDVP:PPQ', 'Jitter'), ('ddp', 'Jitter:DDP', 'Jitter'),
    ('shim', 'MDVP:Shimmer', 'Shimmer'), ('shimdb', 'MDVP:Shimmer(dB)', 'Shimmer'), ('apq3', 'Shimmer:APQ3', 'Shimmer'),
    ('apq5', 'Shimmer:APQ5', 'Shimmer'), ('apq', 'MDVP:APQ', 'Shimmer'), ('dda', 'Shimmer:DDA', 'Shimmer'),
    ('nhr', 'NHR', 'Noise and nonlinear'), ('hnr', 'HNR', 'Noise and nonlinear'), ('rpde', 'RPDE', 'Noise and nonlinear'),
    ('dfa', 'DFA', 'Noise and nonlinear'), ('s1', 'spread1', 'Noise and nonlinear'),
    ('s2', 'spread2', 'Noise and nonlinear'), ('d2', 'D2', 'Noise and nonlinear'), ('ppe', 'PPE', 'Noise and nonlinear'),
]
# typical values (median of each class) taken from parkinsons.csv, same order as PD_FIELDS
PD_HEALTHY = [198.996, 231.1615, 113.9385, 0.00336, 2e-05, 0.00163, 0.00178, 0.00488, 0.0167, 0.154, 0.00878,
              0.01023, 0.01302, 0.02633, 0.00482, 24.997, 0.43537, 0.68253, -6.82645, 0.16736, 2.12951, 0.11512]
PD_PARKINSONS = [145.174, 163.335, 99.77, 0.00544, 4e-05, 0.00284, 0.00314, 0.00853, 0.02838, 0.263, 0.01484,
                 0.0165, 0.02157, 0.04451, 0.01658, 21.414, 0.53053, 0.72665, -5.44004, 0.24088, 2.4396, 0.22272]


def pd_as_state(values):
    return {'p_' + key: (None if v is None else float(v)) for (key, _, _), v in zip(PD_FIELDS, values)}


if selected == "Parkinsons Prediction":
    page_header("Parkinson's Disease Prediction",
                "Enter the 22 voice measurements from a sustained-vowel recording.")

    b1, b2, b3, _ = st.columns([1, 1, 1, 1.2])
    with b1:
        st.button("Load sample: healthy voice", on_click=fill_values, args=(pd_as_state(PD_HEALTHY),), key="p_ex_ok")
    with b2:
        st.button("Load sample: Parkinson's voice", on_click=fill_values, args=(pd_as_state(PD_PARKINSONS),), key="p_ex_pd")
    with b3:
        st.button("Clear all", on_click=fill_values, args=(pd_as_state([None] * 22),), key="p_ex_clear")

    values = {}
    with st.form("parkinsons_form"):
        tabs = st.tabs(PD_GROUPS)
        for tab, group in zip(tabs, PD_GROUPS):
            with tab:
                cols = st.columns(3)
                i = 0
                for idx, (key, label, g) in enumerate(PD_FIELDS):
                    if g != group:
                        continue
                    with cols[i % 3]:
                        values[key] = st.number_input(label, value=None, format="%.5f", step=0.001,
                                                      placeholder=f"e.g. {PD_HEALTHY[idx]:g}", key='p_' + key)
                    i += 1
        submitted = st.form_submit_button("Check for Parkinson's")

    if submitted:
        missing = [label for key, label, _ in PD_FIELDS if values[key] is None]
        if missing:
            warn_missing(missing)
        else:
            user_input = [float(values[key]) for key, _, _ in PD_FIELDS]
            parkinsons_prediction = parkinsons_model.predict([user_input])
            log_prediction("Parkinson's", parkinsons_prediction[0] == 1)

            if parkinsons_prediction[0] == 1:
                show_result(True, "The person has Parkinson's disease",
                            "The voice pattern matches Parkinson's cases in the training data. "
                            "Please consult a neurologist for a clinical assessment.")
            else:
                show_result(False, "The person does not have Parkinson's disease",
                            "The voice pattern does not match Parkinson's cases in the training data.")
    st.caption(DISCLAIMER)