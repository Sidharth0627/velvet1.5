"""Velvet's financial workspace theme."""
from html import escape
import streamlit as st

GREEN = '#17674b'
INK = '#192b24'
MUTED = '#64736d'
GRID = '#e6ebe8'


def apply_styles():
    st.markdown('''<style>
    .stApp {background:#f5f7f5;color:#192b24;}
    [data-testid="stHeader"] {background:#f5f7f5; height:2rem;}
    [data-testid="stToolbar"] {right:1rem;}
    [data-testid="stDecoration"] {display:none;}
    .block-container {max-width:1500px;padding:2.1rem 2.4rem 4rem;}
    [data-testid="stMainBlockContainer"] {max-width:1500px;}
    h1,h2,h3 {color:#192b24;letter-spacing:-.035em;}
    h1 {font-size:2rem!important;font-weight:650!important;line-height:1.18!important;padding:0!important;}
    h2 {font-size:1.28rem!important;font-weight:650!important;}
    h3 {font-size:1.03rem!important;font-weight:650!important;}
    [data-testid="stCaptionContainer"] {color:#64736d;font-size:.82rem;}
    [data-testid="stWidgetLabel"] p {font-size:.82rem;font-weight:600;color:#43534b;}
    [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"] > [data-testid="stContainer"] {border-radius:8px;}
    [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlockBorderWrapper"] > div,
    [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"][height]) {border-color:#dce4df;}
    [data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border:1px solid #dce4df;}
    [data-testid="stVerticalBlockBorderWrapper"] > div {padding:0.85rem;}
    [data-testid="stMetric"] {padding:.2rem 0 .35rem;background:transparent;border:none;min-height:0;}
    [data-testid="stMetricLabel"] p {font-size:.78rem;font-weight:550;color:#64736d;}
    [data-testid="stMetricValue"] {font-size:1.83rem;font-weight:620;letter-spacing:-.045em;font-variant-numeric:tabular-nums;color:#192b24;}
    [data-testid="stMetricDelta"] {font-size:.78rem;}
    [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button {border-radius:5px;font-weight:600;min-height:2.35rem;font-size:.85rem;box-shadow:none;}
    button[kind="primary"], button[kind="primaryFormSubmit"] {background:#17674b!important;border-color:#17674b!important;color:#fff!important;}
    button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {background:#10533b!important;}
    button[kind="secondary"] {background:#fff;border-color:#cdd8d1;color:#254436;}
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {font-size:.88rem;}
    [data-baseweb="select"] > div, [data-baseweb="input"] {border-radius:5px;background:#fff;border-color:#d5dfd8;}
    [data-testid="stDataFrame"] {border:1px solid #dce4df;border-radius:6px;overflow:hidden;}
    [data-testid="stExpander"] details {background:#fff;border-color:#dce4df;border-radius:6px;}
    [data-testid="stForm"] {border:none;padding:0;}
    [data-testid="stAlert"] {border-radius:5px;}
    .st-key-velvet_nav [data-testid="stButton"] button {background:transparent!important;border:0!important;border-radius:0!important;color:#64736d!important;border-bottom:2px solid transparent!important;min-height:2.5rem;}
    .st-key-velvet_nav [data-testid="stButton"] button[kind="primary"] {color:#17674b!important;border-bottom-color:#17674b!important;background:transparent!important;}
    .st-key-velvet_nav [data-testid="stButton"] button:hover {color:#17674b!important;background:#edf2ee!important;}
    hr {border-color:#dce4df;margin:.55rem 0 1rem;}
    .velvet-brand {font-size:1.85rem;font-weight:780;letter-spacing:-.085em;color:#173d2d;line-height:1.05;}
    .velvet-dot {color:#398767;}
    .velvet-subtitle {font-size:.75rem;color:#64736d;margin-top:.28rem;letter-spacing:.015em;}
    .velvet-context {font-size:.76rem;color:#64736d;text-align:right;padding-top:.55rem;}
    .velvet-context strong {color:#17674b;font-weight:650;}
    .velvet-section {font-size:.72rem;letter-spacing:.075em;text-transform:uppercase;font-weight:700;color:#64736d;margin-bottom:.1rem;}
    .velvet-direction {display:flex;height:9px;overflow:hidden;border-radius:3px;background:#dce4df;margin:.7rem 0 .6rem;}
    .velvet-dirlabels {display:flex;justify-content:space-between;gap:12px;font-size:.81rem;color:#43534b;font-variant-numeric:tabular-nums;}
    .velvet-dirlabels i {display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:5px;}
    .velvet-empty {padding:2.5rem 1rem;text-align:center;color:#64736d;}
    .velvet-empty strong {display:block;color:#192b24;font-size:1.1rem;margin-bottom:.5rem;}
    @media(max-width:800px){.block-container{padding:2rem 1rem 2rem;}.velvet-context{text-align:left;}[data-testid="stMetricValue"]{font-size:1.45rem;}}
    </style>''', unsafe_allow_html=True)


def brand():
    st.markdown('<div class="velvet-brand">velvet<span class="velvet-dot">.</span></div>', unsafe_allow_html=True)


def direction_bar(values):
    items = [(name, max(0., min(1., float(values.get(name.lower(), 0)))) * 100, color)
             for name, color in [('Drop','#b6534d'),('Stay','#aab7b0'),('Rise','#25805b')]]
    bars = ''.join(f'<div style="width:{v:.8f}%;background:{c}"></div>' for _,v,c in items)
    labels = ''.join(f'<span><i style="background:{c}"></i>{name} <b>{v:.2f}%</b></span>' for name,v,c in items)
    st.markdown(f'<div class="velvet-direction">{bars}</div><div class="velvet-dirlabels">{labels}</div>', unsafe_allow_html=True)


def section(label):
    st.markdown(f'<div class="velvet-section">{escape(label)}</div>', unsafe_allow_html=True)
