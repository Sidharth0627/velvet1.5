"""Velvet's dark dashboard styling."""
import streamlit as st


def apply_styles():
    st.markdown("""
    <style>
    .stApp {background:#101114; color:#f0f0f3;}
    [data-testid="stSidebar"] {background:#17181d; border-right:1px solid #292b32;}
    [data-testid="stHeader"] {background:transparent;}
    .block-container {max-width:1280px; padding-top:2.2rem; padding-bottom:3rem;}
    [data-testid="stMetric"] {background:#1a1c22; border:1px solid #30323c;
      padding:17px 20px; border-radius:14px; min-height:112px;}
    [data-testid="stMetricLabel"] {color:#a9aab7;}
    [data-testid="stMetricValue"] {font-weight:650; letter-spacing:-.035em;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-color:#32343d; border-radius:14px;}
    .velvet-brand {font-size:2.6rem;font-weight:780;letter-spacing:-.09em;line-height:1.1;}
    .velvet-dot {color:#a79af8;}
    .velvet-kicker {font-size:.72rem;letter-spacing:.13em;color:#a79af8;text-transform:uppercase;font-weight:650;}
    .velvet-subtitle {font-size:.86rem;color:#a9aab7;margin-top:.35rem;margin-bottom:1.5rem;}
    .velvet-direction {display:flex; height:12px; overflow:hidden; border-radius:8px; background:#30323c; margin:10px 0;}
    .velvet-dirlabels {display:flex; justify-content:space-between; gap:12px; font-size:.83rem; color:#d2d3db;}
    </style>
    """, unsafe_allow_html=True)


def brand():
    st.markdown('<div class="velvet-brand">velvet<span class="velvet-dot">.</span></div>'
                '<div class="velvet-subtitle">Historical price intelligence</div>',
                unsafe_allow_html=True)


def direction_bar(values):
    drop, stay, rise = [max(0.0, min(1.0, float(values.get(k, 0)))) * 100
                        for k in ("drop", "stay", "rise")]
    st.markdown(f'''
    <div class="velvet-direction">
      <div style="width:{drop:.8f}%;background:#ec777e"></div>
      <div style="width:{stay:.8f}%;background:#8c93a6"></div>
      <div style="width:{rise:.8f}%;background:#64c7a5"></div>
    </div>
    <div class="velvet-dirlabels"><span>Drop {drop:.2f}%</span>
    <span>Stay {stay:.2f}%</span><span>Rise {rise:.2f}%</span></div>
    ''', unsafe_allow_html=True)
