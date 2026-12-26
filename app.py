#!/usr/bin/env python3
"""面向新市民的苏州宜居推荐与空间评估系统。"""

from __future__ import annotations

import base64
import html
import json
import math
import re
from pathlib import Path

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium


st.set_page_config(
    page_title="面向新市民的苏州宜居推荐与空间评估系统",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "住宅区_最终特征_v2.csv"
SCALER_FILE = PROJECT_DIR / "scaler_v5.pkl"
MLP_MODEL_FILE = PROJECT_DIR / "mlp_v5.pkl"

MLP_ACCURACY = 0.9645
MLP_MACRO_F1 = 0.9527
CLICK_COMMUNITY_RADIUS_M = 200.0

FEATURE_COLUMNS = [
    "dist_medical",
    "dist_edu",
    "dist_biz",
    "dist_green",
    "count_medical",
    "count_edu",
    "count_biz",
    "count_green",
    "count_residential",
]
LABEL_NAMES = {
    0: "极度剥夺",
    1: "高剥夺",
    2: "中等公平",
    3: "较高公平",
    4: "极高公平",
}
LEVEL_COLORS = {
    0: "#b71c1c",
    1: "#f57c00",
    2: "#fbc02d",
    3: "#4caf50",
    4: "#1b5e20",
}
POI_FILES = {
    "医疗设施": PROJECT_DIR / "医疗设施.csv",
    "教育设施": PROJECT_DIR / "教育设施.csv",
    "商业设施": PROJECT_DIR / "商业设施.csv",
    "绿地广场": PROJECT_DIR / "绿地广场.csv",
}
REGION_OPTIONS = [
    "全苏州市",
    "姑苏区",
    "工业园区",
    "高新区",
    "吴中区",
    "相城区",
    "吴江区",
]
REGION_BOUNDS = {
    "姑苏区": (120.60, 120.65, 31.28, 31.33),
    "工业园区": (120.65, 120.85, 31.20, 31.40),
    "高新区": (120.32, 120.60, 31.20, 31.42),
    "吴中区": (120.45, 120.75, 30.95, 31.30),
    "相城区": (120.50, 120.80, 31.30, 31.55),
    "吴江区": (120.35, 121.00, 30.75, 31.20),
}


def inject_css() -> None:
    css = """
        <style>
        [data-testid="stAppViewContainer"] {
            --gis-bg: #F7F7F5;
            --gis-surface: #FFFFFF;
            --gis-ink: #1F2922;
            --gis-muted: #6C756B;
            --gis-line: #E4E6DF;
            --gis-accent: #1B5E20;
            --gis-positive: #3F7553;
            --gis-negative: #B4534A;
            --gis-advice: #5F7185;
            --gis-radius: 4px;
            background: var(--gis-bg);
            color: var(--gis-ink);
            font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
            font-size: 14px;
            line-height: 24px;
            font-variant-numeric: tabular-nums;
        }

        [data-testid="stMainBlockContainer"] {
            width: 100%;
            max-width: 1440px !important;
            margin: 0 auto !important;
            padding: 4rem clamp(1rem, 2.2vw, 2rem) 2.5rem !important;
            background: var(--gis-bg);
            color: var(--gis-ink);
        }

        section[data-testid="stMain"] h1 {
            color: var(--gis-ink);
            font-size: 30px;
            font-weight: 600;
            line-height: 40px;
            letter-spacing: -0.01em;
            margin: 0 0 0.2rem;
        }

        section[data-testid="stMain"] h3 {
            color: var(--gis-ink);
            font-size: 18px;
            font-weight: 600;
            line-height: 28px;
            letter-spacing: -0.01em;
            margin: 0 0 0.35rem;
        }

        section[data-testid="stSidebar"] {
            width: 288px !important;
            min-width: 288px !important;
            max-width: 288px !important;
            background: var(--gis-bg);
            border-right: 1px solid var(--gis-line);
        }

        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding: 0 !important;
        }

        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding: 1rem 12px 1.5rem;
        }

        section[data-testid="stSidebar"] h1 {
            color: var(--gis-ink);
            font-size: 15px;
            font-weight: 600;
            line-height: 22px;
            letter-spacing: 0;
            margin: 0 0 0.25rem;
        }

        section[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            font-size: 14px;
            line-height: 24px;
        }

        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
        section[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
            color: var(--gis-muted) !important;
            font-size: 12px !important;
            line-height: 18px !important;
            margin: 0;
        }

        section[data-testid="stSidebar"] hr {
            border-color: var(--gis-line);
            margin: 0.85rem 0;
        }

        section[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(.st-key-display_mode) {
            align-items: center;
            gap: 1rem;
            margin-top: 0.35rem;
            padding: 0.75rem 1rem;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-radius: var(--gis-radius);
        }

        section[data-testid="stMain"] .st-key-display_mode label p,
        section[data-testid="stMain"] .st-key-search_query label p,
        section[data-testid="stSidebar"] [data-testid="stSelectbox"] label p {
            color: var(--gis-muted) !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            line-height: 18px !important;
            letter-spacing: 0.06em;
        }

        section[data-testid="stMain"] .st-key-display_mode [role="radiogroup"] {
            flex-wrap: wrap;
            gap: 0.35rem 0.65rem;
        }

        section[data-testid="stMain"] .st-key-display_mode [role="radiogroup"] label {
            padding: 2px 4px;
            border-radius: var(--gis-radius);
            transition:
                background-color 160ms ease,
                color 160ms ease;
        }

        section[data-testid="stMain"] .st-key-display_mode [role="radiogroup"] label:hover {
            background: rgba(31, 41, 34, 0.04);
        }

        section[data-testid="stMain"] .st-key-search_query [data-baseweb="input"],
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {
            min-height: 40px;
            background: var(--gis-surface) !important;
            border: 1px solid var(--gis-line) !important;
            border-radius: var(--gis-radius) !important;
            box-shadow: none !important;
            transition:
                border-color 160ms ease,
                box-shadow 160ms ease,
                background-color 160ms ease;
        }

        section[data-testid="stMain"] .st-key-search_query [data-baseweb="input"]:hover,
        section[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {
            border-color: #CCD1C8 !important;
        }

        section[data-testid="stMain"] .st-key-search_query [data-baseweb="input"]:focus-within,
        section[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
            border-color: var(--gis-accent) !important;
            box-shadow: 0 0 0 1px var(--gis-accent) !important;
        }

        section[data-testid="stMain"] .st-key-search_query [data-baseweb="base-input"] {
            background: transparent !important;
        }

        section[data-testid="stMain"] .st-key-search_query input {
            color: var(--gis-ink);
            caret-color: var(--gis-accent);
        }

        section[data-testid="stMain"] .st-key-search_query input::placeholder {
            color: var(--gis-muted);
            opacity: 0.72;
        }

        section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
            gap: 8px;
            padding: 0.65rem 0.55rem 0.5rem;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-radius: var(--gis-radius);
        }

        section[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(h3) {
            align-items: flex-start;
            gap: 1rem;
            margin-top: 0.25rem;
            animation: gis-detail-fade 150ms ease-out;
        }

        section[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(h3)
            > [data-testid="stColumn"] {
            min-width: 0;
            padding: 1rem 1.15rem 20px;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-radius: var(--gis-radius);
            box-shadow: none;
        }

        section[data-testid="stMain"] [data-testid="stColumn"] h3 {
            color: var(--gis-ink);
            font-size: 14px;
            font-weight: 600;
            line-height: 22px;
            letter-spacing: 0;
            margin: 0 0 0.35rem;
        }

        section[data-testid="stMain"] [data-testid="stColumn"]
            [data-testid="stElementContainer"]:first-child h3,
        section[data-testid="stMain"] [data-testid="stColumn"] h4 {
            color: var(--gis-muted);
            font-size: 12px;
            font-weight: 600;
            line-height: 18px;
            letter-spacing: 0.06em;
            margin: 0 0 0.45rem;
        }

        section[data-testid="stMain"] [data-testid="stColumn"]
            [data-testid="stElementContainer"]:first-child h3 {
            margin: 0 0 0.45rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid var(--gis-line);
        }

        section[data-testid="stMain"] [data-testid="stColumn"] h4 {
            margin-top: 0.85rem;
        }

        .gis-ai-profile {
            display: flex;
            flex-direction: column;
            margin-top: 0.2rem;
        }

        .gis-ai-row {
            display: grid;
            grid-template-columns: 88px minmax(0, 1fr);
            column-gap: 12px;
            align-items: start;
            padding: 8px 0;
            border-bottom: 1px solid var(--gis-line);
        }

        .gis-ai-row:first-child {
            padding-top: 2px;
        }

        .gis-ai-row:last-child {
            padding-bottom: 0;
            border-bottom: 0;
        }

        .gis-ai-label {
            color: var(--gis-muted);
            font-size: 12px;
            font-weight: 600;
            line-height: 22px;
            letter-spacing: 0.04em;
        }

        .gis-ai-value {
            min-width: 0;
            color: var(--gis-ink);
            font-size: 14px;
            line-height: 22px;
            overflow-wrap: anywhere;
        }

        .gis-ai-name {
            font-size: 18px;
            font-weight: 600;
            line-height: 26px;
            letter-spacing: -0.01em;
        }

        .gis-level-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 1px 8px 1px 6px;
            color: var(--gis-ink);
            font-size: 13px;
            font-weight: 600;
            line-height: 22px;
            white-space: nowrap;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-left: 3px solid var(--level-color);
            border-radius: var(--gis-radius);
        }

        .gis-level-dot {
            display: inline-block;
            width: 6px;
            height: 6px;
            background: var(--level-color);
            border-radius: 50%;
        }

        .gis-level-scale {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 4px;
            margin-top: 7px;
        }

        .gis-level-segment {
            height: 4px;
            background: var(--gis-line);
            border-radius: 2px;
        }

        .gis-level-segment.is-active {
            background: var(--level-color);
        }

        .gis-confidence-value {
            color: var(--gis-ink);
            font-size: 24px;
            font-weight: 600;
            line-height: 30px;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
        }

        .gis-confidence-note {
            margin-top: 2px;
            color: var(--gis-muted);
            font-size: 12px;
            line-height: 18px;
        }

        .gis-coordinate {
            color: var(--gis-muted);
            font-size: 13px;
            line-height: 22px;
        }

        section[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(h3)
            > [data-testid="stColumn"]:nth-child(2) [data-testid="stPlotlyChart"] {
            margin-top: auto;
            margin-bottom: auto;
        }

        section[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(h3)
            > [data-testid="stColumn"]:last-child [data-testid="stMarkdownContainer"]
            p:has(strong) {
            margin: 0 0 0.3rem;
            font-size: 20px;
            line-height: 26px;
            letter-spacing: 0.08em;
        }

        section[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(h3)
            > [data-testid="stColumn"]:last-child [data-testid="stMarkdownContainer"]
            p:has(strong) strong {
            margin-left: 4px;
            color: var(--gis-muted) !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            letter-spacing: 0;
            white-space: nowrap;
        }

        section[data-testid="stSidebar"] [data-testid="stMetric"] {
            padding: 0;
        }

        section[data-testid="stMain"] [data-testid="stMetricLabel"] p,
        section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
            color: var(--gis-muted) !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            line-height: 18px !important;
            letter-spacing: 0.04em;
            margin: 0;
        }

        section[data-testid="stMain"] [data-testid="stMetricValue"],
        section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: var(--gis-ink);
            font-variant-numeric: tabular-nums;
            font-weight: 600;
        }

        section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
            font-size: 40px !important;
            line-height: 44px !important;
            letter-spacing: -0.08em;
        }

        section[data-testid="stSidebar"] [data-testid="stMetricValue"] > div {
            overflow: visible !important;
            text-overflow: clip !important;
            white-space: nowrap;
        }

        section[data-testid="stMain"] [data-testid="stMetricDelta"],
        section[data-testid="stSidebar"] [data-testid="stMetricDelta"] {
            font-size: 12px;
            font-weight: 600;
        }

        section[data-testid="stSidebar"] [data-testid="stProgress"] {
            display: flex;
            flex-direction: column;
            gap: 4px;
            margin-top: -0.35rem;
        }

        section[data-testid="stSidebar"] [data-testid="stProgress"] > div:first-child {
            text-align: right;
        }

        section[data-testid="stSidebar"] [data-testid="stProgress"]
            [data-testid="stMarkdownContainer"] p {
            color: var(--gis-muted) !important;
            font-size: 11px !important;
            line-height: 16px !important;
            margin: 0;
            text-align: right;
        }

        section[data-testid="stSidebar"] [data-testid="stProgress"] [role="progressbar"] {
            height: 2px !important;
            min-height: 2px !important;
            overflow: hidden;
            background: var(--gis-line) !important;
            border: 0 !important;
            border-radius: 1px !important;
        }

        section[data-testid="stSidebar"] [data-testid="stProgress"]
            [role="progressbar"] > div,
        section[data-testid="stSidebar"] [data-testid="stProgress"]
            [role="progressbar"] > div > div {
            height: 2px !important;
            border-radius: 1px !important;
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:nth-last-child(2)
            [data-testid="stProgress"] [role="progressbar"] > div > div > div {
            width: __ACCURACY_WIDTH__ !important;
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:last-child
            [data-testid="stProgress"] [role="progressbar"] > div > div > div {
            width: __MACRO_F1_WIDTH__ !important;
        }

        section[data-testid="stMain"] [data-testid="stAlertContainer"],
        section[data-testid="stSidebar"] [data-testid="stAlertContainer"] {
            padding: 10px 12px !important;
            color: var(--gis-ink) !important;
            background: var(--gis-surface) !important;
            border: 1px solid var(--gis-line) !important;
            border-left: 3px solid var(--gis-line) !important;
            border-radius: var(--gis-radius) !important;
            box-shadow: none !important;
        }

        section[data-testid="stMain"] [data-testid="stAlertContainer"]:has(
            [data-testid="stAlertContentSuccess"]
        ),
        section[data-testid="stSidebar"] [data-testid="stAlertContainer"]:has(
            [data-testid="stAlertContentSuccess"]
        ) {
            border-left-color: var(--gis-positive) !important;
        }

        section[data-testid="stMain"] [data-testid="stAlertContainer"]:has(
            [data-testid="stAlertContentInfo"]
        ),
        section[data-testid="stSidebar"] [data-testid="stAlertContainer"]:has(
            [data-testid="stAlertContentInfo"]
        ) {
            border-left-color: var(--gis-advice) !important;
        }

        section[data-testid="stMain"] [data-testid="stAlertContainer"]:has(
            [data-testid="stAlertContentError"]
        ),
        section[data-testid="stSidebar"] [data-testid="stAlertContainer"]:has(
            [data-testid="stAlertContentError"]
        ) {
            border-left-color: var(--gis-negative) !important;
        }

        section[data-testid="stMain"] [data-testid="stAlertContainer"]
            [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stAlertContainer"]
            [data-testid="stMarkdownContainer"] p {
            margin: 0;
            color: var(--gis-ink) !important;
            font-size: 14px !important;
            line-height: 24px !important;
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:has(
                [data-testid="stAlertContentSuccess"]
            ) {
            padding: 9px 8px 2px;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-left: 3px solid var(--gis-accent);
            border-bottom: 0;
            border-radius: var(--gis-radius) var(--gis-radius) 0 0;
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:has(
                [data-testid="stAlertContentSuccess"]
            ) [data-testid="stAlertContainer"] {
            padding: 0 !important;
            background: transparent !important;
            border: 0 !important;
            border-radius: 0 !important;
            min-height: 18px !important;
            height: auto !important;
            align-items: flex-start !important;
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:has(
                [data-testid="stAlertContentSuccess"]
            ) [data-testid="stMarkdownContainer"] p {
            font-size: 12px !important;
            line-height: 18px !important;
            white-space: nowrap;
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:has(
                [data-testid="stAlertContentSuccess"]
            ) + [data-testid="stElementContainer"] {
            margin-top: -16px;
            min-height: 25px !important;
            height: auto !important;
            padding: 0 8px 9px;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-left: 3px solid var(--gis-accent);
            border-top: 0;
            border-radius: 0 0 var(--gis-radius) var(--gis-radius);
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:has(
                [data-testid="stAlertContentSuccess"]
            ) + [data-testid="stElementContainer"] [data-testid="stCaptionContainer"] p {
            margin: 0;
            color: var(--gis-muted) !important;
            font-size: 11px !important;
            line-height: 16px !important;
            white-space: nowrap;
        }

        .gis-empty-state {
            padding: 10px 12px;
            color: var(--gis-muted);
            font-size: 13px;
            line-height: 22px;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-left: 3px solid var(--gis-line);
            border-radius: var(--gis-radius);
        }

        section[data-testid="stMain"] [data-testid="stDataFrame"] {
            overflow: hidden;
            background: var(--gis-surface);
            border: 1px solid var(--gis-line);
            border-radius: var(--gis-radius);
            box-shadow: none;
        }

        .gis-deprivation-summary {
            margin: 0;
            padding: 0;
        }

        .gis-deprivation-summary__primary {
            color: var(--gis-ink);
            font-size: 15px;
            font-weight: 600;
            line-height: 1.7;
        }

        .gis-deprivation-summary__secondary {
            color: #6C756B;
            font-size: 12px;
            line-height: 1.7;
        }

        .gis-deprivation-summary__formula {
            color: #8A9288;
            font-size: 11px;
            line-height: 1.7;
            font-variant-numeric: tabular-nums;
        }

        section[data-testid="stMain"] [data-testid="stElementContainer"]:has(
            .gis-deprivation-summary
        ) {
            margin-top: -20px;
            margin-bottom: 4px;
        }

        section[data-testid="stMain"] [data-testid="stElementContainer"]:has(
            .gis-deprivation-summary
        ) [data-testid="stMarkdownContainer"] {
            margin-bottom: 0 !important;
        }

        section[data-testid="stMain"] [data-testid="stElementContainer"]:has(
            iframe[title="streamlit_folium.st_folium"]
        ) {
            padding-bottom: 20px;
        }

        @keyframes gis-detail-fade {
            from { opacity: 0; }
            to { opacity: 1; }
        }

        @media (prefers-reduced-motion: reduce) {
            section[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(h3),
            section[data-testid="stMain"] .st-key-display_mode [role="radiogroup"] label,
            section[data-testid="stMain"] .st-key-search_query [data-baseweb="input"],
            section[data-testid="stSidebar"] [data-baseweb="select"] > div {
                animation: none !important;
                transition: none !important;
            }
        }

        /* streamlit-folium 0.22.x 会把 iframe 高度回写为视口高度，
           导致 600px 地图下方出现大块空白；这里锁定为实际地图高度。 */
        iframe[title="streamlit_folium.st_folium"] {
            display: block !important;
            box-sizing: border-box !important;
            height: 600px !important;
            min-height: 600px !important;
            max-height: 600px !important;
            border: 0 !important;
            border-radius: var(--gis-radius);
            outline: 1px solid var(--gis-line);
            outline-offset: -1px;
            background: var(--gis-surface);
        }
        </style>
        """
    css = css.replace(
        "__ACCURACY_WIDTH__", f"{MLP_ACCURACY * 100:.2f}%"
    ).replace(
        "__MACRO_F1_WIDTH__", f"{MLP_MACRO_F1 * 100:.2f}%"
    )
    st.markdown(css, unsafe_allow_html=True)


inject_css()


def read_csv_auto(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"无法识别文件编码：{path}") from last_error


def is_generic_residence_name(name: object) -> bool:
    text = str(name).strip()
    if not text:
        return True
    if re.fullmatch(r"\d+", text):
        return True
    return len(text) < 5 and bool(re.fullmatch(r"[\d幢栋楼号]+", text))


def add_display_names(data: pd.DataFrame) -> pd.DataFrame:
    """生成仅用于展示的名称，不修改预测所需的原始名称或坐标。"""
    data = data.copy()
    data["display_residence_name"] = data["住宅区名称"].astype(str)
    generic_mask = data["住宅区名称"].map(is_generic_residence_name)
    if not generic_mask.any():
        return data

    valid = data.loc[~generic_mask].copy()
    if valid.empty:
        data.loc[generic_mask, "display_residence_name"] = "局部楼栋点"
        return data

    valid_lon = valid["住宅区经度"].to_numpy(dtype=float)
    valid_lat = valid["住宅区纬度"].to_numpy(dtype=float)
    valid_names = valid["住宅区名称"].astype(str).to_numpy()

    for index, row in data.loc[generic_mask].iterrows():
        latitude = float(row["住宅区纬度"])
        longitude = float(row["住宅区经度"])
        delta_x = (
            (valid_lon - longitude)
            * 111_320.0
            * math.cos(math.radians(latitude))
        )
        delta_y = (valid_lat - latitude) * 110_574.0
        nearest_valid_index = int(
            np.argmin(delta_x**2 + delta_y**2)
        )
        data.at[index, "display_residence_name"] = (
            f"【{valid_names[nearest_valid_index]}】周边区域"
        )

    return data


@st.cache_data(show_spinner="正在加载数据并执行五分类预测...")
def load_and_predict(
    data_path: str,
    scaler_path: str,
    model_path: str,
    data_mtime_ns: int,
    scaler_mtime_ns: int,
    model_mtime_ns: int,
) -> pd.DataFrame:
    del data_mtime_ns, scaler_mtime_ns, model_mtime_ns
    data = read_csv_auto(Path(data_path))

    required_columns = {
        "住宅区名称",
        "住宅区经度",
        "住宅区纬度",
        "fairness_label",
        "fairness_level",
        *FEATURE_COLUMNS,
    }
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"数据文件缺少字段：{sorted(missing)}")

    numeric_columns = [
        "住宅区经度",
        "住宅区纬度",
        *FEATURE_COLUMNS,
    ]
    if "fairness_score" in data.columns:
        numeric_columns.append("fairness_score")
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[numeric_columns].isna().any().any():
        raise ValueError("坐标、得分或 9 维特征中存在空值或非数值。")

    existing_labels = set(
        pd.to_numeric(data["fairness_label"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
    )
    if (
        "fairness_score" in data.columns
        and existing_labels.issubset({0, 1, 2})
    ):
        scores = data["fairness_score"].to_numpy(dtype=float)
        mapped_labels = np.select(
            [
                scores <= 2,
                scores <= 5,
                scores <= 8,
                scores <= 10,
            ],
            [
                0,
                1,
                2,
                3,
            ],
            default=4,
        ).astype(np.int8)
        data["fairness_label"] = mapped_labels
        data["fairness_level"] = [
            LABEL_NAMES[int(label)]
            for label in mapped_labels
        ]
        # 按要求直接覆盖原文件，不重新运行训练或数据生成流程。
        data.to_csv(data_path, index=False, encoding="utf-8-sig")

    scaler = joblib.load(scaler_path)
    model = joblib.load(model_path)
    scaled = scaler.transform(data[FEATURE_COLUMNS])
    probabilities = model.predict_proba(scaled)
    predicted_labels = model.predict(scaled).astype(int)

    data["predicted_label"] = predicted_labels
    data["predicted_level"] = [
        LABEL_NAMES[int(label)]
        for label in predicted_labels
    ]
    data["predicted_probability"] = probabilities.max(axis=1)
    for class_index, class_label in enumerate(model.classes_):
        data[f"prob_{int(class_label)}"] = probabilities[:, class_index]
    return add_display_names(data)


@st.cache_resource(show_spinner="正在加载 MLP 推理模型...")
def load_models(
    scaler_path: str,
    model_path: str,
) -> tuple[object, object]:
    return joblib.load(scaler_path), joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_pois(
    poi_specs: tuple[tuple[str, str, int], ...],
) -> pd.DataFrame:
    frames = []
    for category, path, _mtime in poi_specs:
        frame = read_csv_auto(Path(path))
        frames.append(frame[["名称", "经度", "纬度"]])
    poi_data = pd.concat(frames, ignore_index=True)
    for column in ("经度", "纬度"):
        poi_data[column] = pd.to_numeric(poi_data[column], errors="coerce")
    return poi_data.dropna(subset=["经度", "纬度"])


def filter_region(data: pd.DataFrame, region: str) -> pd.DataFrame:
    if region in REGION_BOUNDS:
        min_lon, max_lon, min_lat, max_lat = REGION_BOUNDS[region]
        return data[
            data["住宅区经度"].between(min_lon, max_lon)
            & data["住宅区纬度"].between(min_lat, max_lat)
        ].copy()
    return data.copy()


def filter_poi_region(data: pd.DataFrame, region: str) -> pd.DataFrame:
    if region in REGION_BOUNDS:
        min_lon, max_lon, min_lat, max_lat = REGION_BOUNDS[region]
        return data[
            data["经度"].between(min_lon, max_lon)
            & data["纬度"].between(min_lat, max_lat)
        ].copy()
    return data.copy()


def resolve_search(
    query: str,
    residences: pd.DataFrame,
    pois: pd.DataFrame,
) -> dict[str, object] | None:
    query = query.strip()
    if not query:
        return None

    if "," in query:
        parts = [part.strip() for part in query.split(",", maxsplit=1)]
        try:
            longitude = float(parts[0])
            latitude = float(parts[1])
        except ValueError:
            st.warning("坐标格式无效，请输入“经度,纬度”，例如 120.62,31.30。")
            return None
        if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
            st.warning("经纬度超出有效范围，请检查输入。")
            return None
        return {
            "kind": "coordinate",
            "name": "坐标定位点",
            "display_name": "坐标定位点",
            "longitude": longitude,
            "latitude": latitude,
            "detail": "",
        }

    matched_residence = residences[
        residences["住宅区名称"]
        .astype(str)
        .str.contains(query, case=False, regex=False, na=False)
    ]
    if not matched_residence.empty:
        row = matched_residence.iloc[0]
        return {
            "kind": "residence",
            "name": str(row["住宅区名称"]),
            "display_name": str(row["display_residence_name"]),
            "longitude": float(row["住宅区经度"]),
            "latitude": float(row["住宅区纬度"]),
            "detail": str(row.get("住宅区类型", "")),
        }

    matched_poi = pois[
        pois["名称"]
        .astype(str)
        .str.contains(query, case=False, regex=False, na=False)
    ]
    if matched_poi.empty:
        fallback_token = query
        for suffix in ("商业街", "步行街", "广场", "公园", "街区", "街", "路", "巷"):
            if fallback_token.endswith(suffix) and len(fallback_token) > len(suffix) + 1:
                fallback_token = fallback_token[: -len(suffix)]
                break
        if fallback_token != query:
            matched_poi = pois[
                pois["名称"]
                .astype(str)
                .str.contains(
                    fallback_token,
                    case=False,
                    regex=False,
                    na=False,
                )
            ]
    if not matched_poi.empty:
        row = matched_poi.iloc[0]
        return {
            "kind": "poi",
            "name": str(row["名称"]),
            "display_name": str(row["名称"]),
            "longitude": float(row["经度"]),
            "latitude": float(row["纬度"]),
            "detail": "真实 POI",
        }

    st.warning(f"未在现有真实住宅或 POI 数据中找到“{query}”。")
    return None


def distance_m(
    data: pd.DataFrame,
    longitude: float,
    latitude: float,
) -> np.ndarray:
    mean_latitude = math.radians(latitude)
    delta_x = (
        (data["住宅区经度"].to_numpy(dtype=float) - longitude)
        * 111_320.0
        * math.cos(mean_latitude)
    )
    delta_y = (
        (data["住宅区纬度"].to_numpy(dtype=float) - latitude)
        * 110_574.0
    )
    return np.sqrt(delta_x**2 + delta_y**2)


def nearest_residence(
    data: pd.DataFrame,
    longitude: float,
    latitude: float,
) -> tuple[pd.Series, float]:
    distances = distance_m(data, longitude, latitude)
    index = int(np.argmin(distances))
    return data.iloc[index], float(distances[index])


def nearby_residences(
    data: pd.DataFrame,
    longitude: float,
    latitude: float,
    radius_km: float = 2.0,
) -> pd.DataFrame:
    distances = distance_m(data, longitude, latitude)
    mask = distances <= radius_km * 1000
    nearby = data.loc[mask].copy()
    if nearby.empty:
        return nearby
    nearby["距离_m"] = distances[mask]
    nearby["客观星级"] = nearby.apply(livability_star_score, axis=1)
    return nearby.sort_values("距离_m").reset_index(drop=True)


def deprivation_index(row: pd.Series) -> int:
    """唯一 DI 定义：优先使用 fairness_score，否则使用五级概率加权。"""
    score = row.get("fairness_score", np.nan)
    if pd.notna(score):
        return int(np.clip(round(float(score) / 12.0 * 100.0), 0, 100))

    probabilities = []
    for label in range(5):
        probability = row.get(f"prob_{label}", np.nan)
        probabilities.append(
            float(probability) if pd.notna(probability) else 0.0
        )
    probability_sum = float(sum(probabilities))
    if probability_sum > 0:
        weighted = np.dot(
            np.asarray(probabilities, dtype=float) / probability_sum,
            np.asarray([100.0, 75.0, 50.0, 25.0, 0.0]),
        )
        return int(np.clip(round(float(weighted)), 0, 100))

    predicted_label = int(row.get("predicted_label", 0))
    weights = [100, 75, 50, 25, 0]
    return weights[min(max(predicted_label, 0), 4)]


def deprivation_band(value: int | float) -> str:
    index = int(np.clip(round(float(value)), 0, 100))
    if index <= 20:
        return "极低"
    if index <= 40:
        return "较低"
    if index <= 60:
        return "中等"
    if index <= 80:
        return "较高"
    return "极高"


def attach_deprivation_index(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["di"] = result.apply(deprivation_index, axis=1).astype(int)
    return result


def estimate_deprivation_index(
    data: pd.DataFrame,
    longitude: float,
    latitude: float,
) -> dict[str, object]:
    if data.empty:
        return {
            "has_sample": False,
            "estimated_di": None,
            "band": "",
            "nearest_name": "—",
            "nearest_di": None,
            "sample_count": 0,
        }

    distances = distance_m(data, longitude, latitude)
    if "di" in data.columns:
        di_values = pd.to_numeric(data["di"], errors="coerce").fillna(0)
        di_values = di_values.to_numpy(dtype=float)
    else:
        di_values = np.asarray(
            [deprivation_index(row) for _, row in data.iterrows()],
            dtype=float,
        )

    nearest_position = int(np.argmin(distances))
    nearest_row = data.iloc[nearest_position]
    nearest_name = str(
        nearest_row.get(
            "display_residence_name",
            nearest_row.get("住宅区名称", "—"),
        )
    )
    nearest_di = int(round(float(di_values[nearest_position])))

    within_2km = distances <= 2000.0
    sample_count = int(np.count_nonzero(within_2km))
    if sample_count == 0:
        return {
            "has_sample": False,
            "estimated_di": None,
            "band": "",
            "nearest_name": nearest_name,
            "nearest_di": nearest_di,
            "sample_count": 0,
        }

    safe_distances = np.maximum(distances[within_2km], 50.0)
    weights = 1.0 / np.square(safe_distances)
    weighted_average = float(
        np.sum(weights * di_values[within_2km]) / np.sum(weights)
    )
    estimated = int(np.clip(round(weighted_average), 0, 100))
    return {
        "has_sample": True,
        "estimated_di": estimated,
        "band": deprivation_band(estimated),
        "nearest_name": nearest_name,
        "nearest_di": nearest_di,
        "sample_count": sample_count,
    }


def objective_scores(row: pd.Series) -> dict[str, float]:
    """将真实距离和数量换算为 0～10 分的四维客观得分。"""
    medical = float(
        np.clip(10.0 - float(row["dist_medical"]) / 500.0, 0.0, 10.0)
    )
    education = float(
        np.clip(int(row["count_edu"]) / 3.0 * 10.0, 0.0, 10.0)
    )
    business_count = float(
        np.clip(int(row["count_biz"]) / 3.0 * 10.0, 0.0, 10.0)
    )
    business_access = float(
        np.clip(1.0 - float(row["dist_biz"]) / 3000.0, 0.0, 1.0)
        * 10.0
    )
    business = round(business_count * 0.6 + business_access * 0.4, 2)
    green = float(
        np.clip(int(row["count_green"]) / 3.0 * 10.0, 0.0, 10.0)
    )
    return {
        "医疗": round(medical, 2),
        "教育": round(education, 2),
        "商业": business,
        "绿地": round(green, 2),
    }


def livability_star_score(row: pd.Series) -> float:
    scores = objective_scores(row)
    weighted_10 = (
        scores["医疗"] * 0.25
        + scores["教育"] * 0.25
        + scores["商业"] * 0.30
        + scores["绿地"] * 0.20
    )
    return round(1.0 + 4.0 * weighted_10 / 10.0, 1)


def star_rating_text(score: float) -> str:
    """将 0～5 分转换为满星、半星和空星字符串。"""
    clamped = max(0.0, min(5.0, float(score)))
    full = int(clamped)
    remainder = clamped - full
    half = 1 if remainder >= 0.5 else 0
    empty = max(0, 5 - full - half)
    return "⭐" * full + "✨" * half + "☆" * empty


def pros_and_cons(row: pd.Series) -> tuple[list[str], list[str]]:
    pros: list[str] = []
    cons: list[str] = []

    if float(row["dist_medical"]) <= 1000:
        pros.append(
            "🏥 医疗配套优秀：距最近医疗点仅 "
            f"{float(row['dist_medical']):.0f} 米"
        )
    if int(row["count_biz"]) >= 3:
        pros.append(
            "🛒 商业氛围浓厚：周边 1km 内有 "
            f"{int(row['count_biz'])} 个商业点"
        )
    if float(row["dist_biz"]) <= 1000:
        pros.append(
            "🛒 商业便利：距最近商业点仅 "
            f"{float(row['dist_biz']):.0f} 米"
        )
    if int(row["count_green"]) >= 3:
        pros.append(
            "🌳 休闲空间充足：周边 1km 内有 "
            f"{int(row['count_green'])} 个绿地广场"
        )

    if int(row["count_residential"]) > 50:
        cons.append(
            "⚠️ 密度较高：周边 1km 内有 "
            f"{int(row['count_residential'])} 个小区，高峰可能拥堵"
        )
    if float(row["dist_edu"]) > 2000 and int(row["count_edu"]) == 0:
        cons.append("🏫 教育设施薄弱：周边缺乏学校")
    if float(row["dist_medical"]) > 3000:
        cons.append(
            "🏥 医疗可达性较弱：距最近医疗点约 "
            f"{float(row['dist_medical']) / 1000:.1f} km"
        )

    return pros, cons


def expert_advice(row: pd.Series, predicted_label: int) -> list[str]:
    advice: list[str] = []

    def add(message: str) -> None:
        if message not in advice and len(advice) < 3:
            advice.append(message)

    if predicted_label in {0, 1}:
        if float(row["dist_medical"]) > 3000:
            add(
                "医疗设施补短板：建议结合老旧小区改造，增设社区卫生服务"
                "站或微型诊所，提升 15 分钟医疗可达性。"
            )
        if int(row["count_residential"]) > 50:
            add(
                "高密度供需紧张微更新：建议推进存量空间功能置换，"
                "见缝插针增加微型设施，避免低效大型建设。"
            )
        if float(row["dist_edu"]) > 3000:
            add(
                "教育设施可达性提升：建议完善普惠托幼和基础教育布局，"
                "优化安全连续的步行通学路径。"
            )
        if float(row["dist_biz"]) > 3000:
            add(
                "日常商业服务补点：建议补充生鲜零售、便民餐饮和维修"
                "服务，提升社区生活便利度。"
            )
        if float(row["dist_green"]) > 3000:
            add(
                "绿色空间微更新：建议利用边角地和闲置地建设口袋公园，"
                "增加居民日常休憩节点。"
            )
        if int(row["count_biz"]) < 3:
            add(
                "社区商业织补：建议盘活街角空间，引入生鲜超市和"
                "便民便利店。"
            )
        if int(row["count_edu"]) < 3:
            add(
                "公共教育服务完善：建议统筹托幼、课后服务和社区教育"
                "空间，提升步行范围内教育覆盖。"
            )
        if int(row["count_green"]) < 3:
            add(
                "公共开敞空间增补：建议补充连续绿化、座椅和照明，"
                "改善日常休闲环境。"
            )
    elif predicted_label in {3, 4}:
        add(
            "慢行系统优化：完善连续、安全、无障碍的步行和骑行网络，"
            "强化社区与公共服务节点的绿色联系。"
        )
        add(
            "文化设施增补：结合社区中心和公共空间，增加阅览、展览、"
            "社区教育等文化活动场所。"
        )
        add(
            "街道品质提升：优化街道界面、遮阴、照明和公共艺术，"
            "打造全龄友好的宜居街区。"
        )
    else:
        scores = objective_scores(row)
        weakest = min(scores, key=scores.get)
        messages = {
            "医疗": "完善基层医疗服务网络，补充社区卫生服务和慢病管理功能。",
            "教育": "优化教育和托幼设施布局，改善步行通学环境。",
            "商业": "补充生鲜零售和便民服务，提升日常商业可达性。",
            "绿地": "利用边角地增加口袋公园和社区休憩节点。",
        }
        add(f"优先提升{weakest}短板：{messages[weakest]}")
        add(
            "推进设施精细化更新：结合居民使用频率和步行路径，"
            "优先改造服务薄弱节点。"
        )
        add(
            "建立动态评估机制：持续监测人口变化与设施供需，"
            "及时调整更新计划。"
        )

    fallback = [
        "完善 15 分钟公共服务设施清单，实施分年度补缺。",
        "推动存量空间复合利用，提升社区服务承载能力。",
        "建立居民需求反馈和设施运行监测机制。",
    ]
    for message in fallback:
        add(message)
    return advice


def radar_figure(row: pd.Series) -> go.Figure:
    scores = objective_scores(row)
    labels = list(scores)
    values = list(scores.values())
    figure = go.Figure(
        data=[
            go.Scatterpolar(
                r=[*values, values[0]],
                theta=[*labels, labels[0]],
                fill="toself",
                line={"color": "#B71C1C", "width": 2},
                fillcolor="rgba(183, 28, 28, 0.12)",
                hovertemplate="%{theta}: %{r:.2f}/10<extra></extra>",
            )
        ]
    )
    figure.update_layout(
        title={
            "text": "四维客观宜居能力",
            "x": 0.5,
            "font": {"color": "#1F2922", "size": 18},
        },
        polar={
            "bgcolor": "rgba(0,0,0,0)",
            "radialaxis": {
                "visible": True,
                "range": [0, 10],
                "tickvals": [2, 4, 6, 8, 10],
                "tickfont": {"color": "#6C756B"},
                "gridcolor": "#E4E6DF",
                "linecolor": "#E4E6DF",
            },
            "angularaxis": {
                "tickfont": {"color": "#1F2922", "size": 13},
                "gridcolor": "#E4E6DF",
                "linecolor": "#E4E6DF",
            },
        },
        showlegend=False,
        height=430,
        margin={"l": 35, "r": 35, "t": 60, "b": 25},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "color": "#1F2922",
            "family": "Microsoft YaHei, PingFang SC, Noto Sans SC, sans-serif",
        },
    )
    return figure


def predict_one(
    row: pd.Series,
    scaler,
    model,
) -> tuple[int, float]:
    feature_frame = row[FEATURE_COLUMNS].to_frame().T.astype(float)
    scaled = scaler.transform(feature_frame)
    predicted_label = int(model.predict(scaled)[0])
    probabilities = model.predict_proba(scaled)[0]
    class_position = {
        int(label): index
        for index, label in enumerate(model.classes_)
    }[predicted_label]
    return predicted_label, float(probabilities[class_position])


def build_map(
    data: pd.DataFrame,
    mode: str,
    active_target: dict[str, object] | None,
) -> folium.Map:
    fmap = folium.Map(
        location=[31.30, 120.62],
        zoom_start=13 if mode == "剥夺热力图" else 12,
        tiles=None,
        control_scale=False,
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles=(
            "http://webrd02.is.autonavi.com/appmaptile?"
            "lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}"
        ),
        attr="高德地图",
        name="高德地图浅色底图",
        max_zoom=18,
    ).add_to(fmap)

    legend_rows = "".join(
        (
            '<div class="gis-legend-row">'
            '<span class="gis-legend-swatch" '
            f'style="background:{LEVEL_COLORS[level]}"></span>'
            f"<span>{legend_label}</span>"
            "</div>"
        )
        for level, legend_label in (
            (4, "极高"),
            (3, "较高"),
            (2, "中等"),
            (1, "较低"),
            (0, "极低"),
        )
    )
    legend_circle_line = (
        '<div class="gis-legend-line">'
        '<span class="gis-legend-circle"></span>'
        "<span>虚线圆=2km 生活圈</span>"
        "</div>"
    )
    if mode == "剥夺热力图":
        legend_title = "剥夺程度（DI 0–100）"
        legend_body = (
            '<div class="gis-legend-heat">'
            '<span class="gis-legend-heat-band"></span>'
            '<div class="gis-legend-heat-ticks">'
            "<span>100</span><span>75</span><span>50</span>"
            "<span>25</span><span>0</span>"
            "</div>"
            "</div>"
        )
    else:
        legend_title = "宜居公平等级（MLP 预测）"
        legend_body = (
            legend_rows
            + '<div class="gis-legend-note">'
            "颜色=MLP 预测的宜居公平等级"
            "</div>"
            + legend_circle_line
        )
    map_legend_html = (
        """
<style>
.leaflet-tooltip {
    padding: 8px 10px !important;
    color: #1F2922 !important;
    background: #FFFFFF !important;
    border: 1px solid #E4E6DF !important;
    border-radius: 4px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
    font-size: 12px !important;
    line-height: 18px !important;
    font-variant-numeric: tabular-nums;
}
.leaflet-tooltip::before {
    display: none !important;
}
.gis-tooltip__name {
    color: #1F2922 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    line-height: 20px !important;
}
.gis-tooltip__meta {
    margin-top: 1px;
    color: #6C756B !important;
    line-height: 18px !important;
}
.leaflet-popup.gis-popup .leaflet-popup-content-wrapper {
    color: #1F2922 !important;
    background: #FFFFFF !important;
    border: 1px solid #E4E6DF !important;
    border-radius: 4px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
}
.leaflet-popup.gis-popup .leaflet-popup-tip {
    background: #FFFFFF !important;
    border: 1px solid #E4E6DF !important;
    box-shadow: none !important;
}
.leaflet-popup.gis-popup .leaflet-popup-content {
    margin: 12px 14px;
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
    font-size: 12px;
    line-height: 20px;
    font-variant-numeric: tabular-nums;
}
.leaflet-popup.gis-popup .leaflet-popup-content hr {
    margin: 6px 0 !important;
    border: 0;
    border-top: 1px solid #E4E6DF;
}
.gis-map-legend {
    position: absolute;
    top: 12px;
    right: 12px;
    z-index: 1000;
    box-sizing: border-box;
    width: 200px;
    padding: 10px 12px;
    color: #1F2922;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #E4E6DF;
    border-radius: 4px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
    font-size: 12px;
    line-height: 18px;
    font-variant-numeric: tabular-nums;
}
.gis-legend-title {
    margin-bottom: 6px;
    color: #6C756B;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.06em;
}
.gis-legend-row {
    display: flex;
    align-items: center;
    gap: 8px;
    height: 20px;
}
.gis-legend-swatch {
    flex: 0 0 9px;
    width: 9px;
    height: 9px;
    border-radius: 2px;
}
.gis-legend-note {
    margin-top: 6px;
    padding-top: 6px;
    color: #6C756B;
    border-top: 1px solid #E4E6DF;
}
.gis-legend-line {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 4px;
    color: #6C756B;
}
.gis-legend-circle {
    display: inline-block;
    flex: 0 0 12px;
    width: 12px;
    height: 12px;
    border: 1.5px dashed #526B82;
    border-radius: 50%;
}
.gis-legend-heat {
    display: flex;
    align-items: stretch;
    gap: 10px;
    margin: 8px 0 2px;
}
.gis-legend-heat-band {
    display: inline-block;
    flex: 0 0 18px;
    width: 18px;
    height: 120px;
    background: linear-gradient(
        to top,
        #EAF2E4 0%,
        #EAF2E4 20%,
        #CBDCA6 20%,
        #CBDCA6 40%,
        #FBC02D 40%,
        #FBC02D 60%,
        #F57C00 60%,
        #F57C00 80%,
        #B71C1C 80%,
        #7F0E0E 100%
    );
    border: 1px solid #E4E6DF;
    border-radius: 3px;
}
.gis-legend-heat-ticks {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    color: #6C756B;
    font-size: 12px;
    line-height: 1;
    font-variant-numeric: tabular-nums;
}
</style>
"""
        + f'<div class="gis-map-legend" role="note" aria-label="地图图例">'
        + f'<div class="gis-legend-title">{legend_title}</div>'
        + legend_body
        + "</div>"
    )
    fmap.get_root().html.add_child(folium.Element(map_legend_html))

    if mode == "剥夺热力图":
        heat_source = (
            data if "di" in data.columns else attach_deprivation_index(data)
        )
        heat_frame = heat_source[
            ["住宅区纬度", "住宅区经度", "di"]
        ].dropna()
        if not heat_frame.empty:
            di_values = heat_frame["di"].astype(float).to_numpy()
            di_min = float(di_values.min())
            di_max = float(di_values.max())
            di_span = di_max - di_min
            heat_weights = (
                (di_values - di_min) / di_span
                if di_span > 0
                else np.full_like(di_values, 0.5)
            )
            heat_data = [
                [float(latitude), float(longitude), float(weight)]
                for latitude, longitude, weight in zip(
                    heat_frame["住宅区纬度"],
                    heat_frame["住宅区经度"],
                    heat_weights,
                )
            ]
            HeatMap(
                heat_data,
                radius=30,
                blur=20,
                min_opacity=0.35,
                gradient={
                    0.00: "#EAF2E4",
                    0.19: "#EAF2E4",
                    0.20: "#CBDCA6",
                    0.39: "#CBDCA6",
                    0.40: "#FBC02D",
                    0.59: "#FBC02D",
                    0.60: "#F57C00",
                    0.79: "#F57C00",
                    0.80: "#B71C1C",
                    1.00: "#7F0E0E",
                },
            ).add_to(fmap)
            folium.Rectangle(
                bounds=[[-85, -180], [85, 180]],
                stroke=False,
                fill=True,
                fill_color="#FFFFFF",
                fill_opacity=0.12,
                interactive=False,
            ).add_to(fmap)
    else:
        columns = [
            "display_residence_name",
            "住宅区纬度",
            "住宅区经度",
            "predicted_label",
            "predicted_probability",
            *FEATURE_COLUMNS,
        ]
        marker_frame = data[columns].copy()
        marker_frame["_star_score"] = data.apply(
            livability_star_score,
            axis=1,
        ).to_numpy()
        for values in marker_frame.itertuples(index=False, name=None):
            (
                display_name,
                latitude,
                longitude,
                predicted_label,
                probability,
                dist_medical,
                dist_edu,
                dist_biz,
                dist_green,
                count_medical,
                count_edu,
                count_biz,
                count_green,
                count_residential,
                star_score,
            ) = values
            predicted_label = int(predicted_label)
            fill_color = LEVEL_COLORS[predicted_label]
            tooltip_html = (
                '<div class="gis-tooltip">'
                f'<div class="gis-tooltip__name">{html.escape(str(display_name))}</div>'
                f'<div class="gis-tooltip__meta">等级 {predicted_label} · '
                f"{LABEL_NAMES[predicted_label]} · "
                f"{star_rating_text(float(star_score))} {float(star_score):.1f}</div>"
                "</div>"
            )
            popup_html = f"""
            <div style="font-family:sans-serif;min-width:240px">
              <b>{html.escape(str(display_name))}</b><br>
              预测：{LABEL_NAMES[predicted_label]}<br>
              置信度：{float(probability):.1%}<br>
              <hr style="margin:6px 0">
              医疗距离：{float(dist_medical):.2f} 米<br>
              教育距离：{float(dist_edu):.2f} 米<br>
              商业距离：{float(dist_biz):.2f} 米<br>
              绿地距离：{float(dist_green):.2f} 米<br>
              医疗数量：{int(count_medical)}<br>
              教育数量：{int(count_edu)}<br>
              商业数量：{int(count_biz)}<br>
              绿地数量：{int(count_green)}<br>
              周边拥挤度：{int(count_residential)}
            </div>
            """
            folium.CircleMarker(
                location=[float(latitude), float(longitude)],
                radius=2.5,
                color="#ffffff",
                weight=0.6,
                fill=True,
                fill_color=fill_color,
                fill_opacity=0.72,
                tooltip=folium.Tooltip(
                    tooltip_html,
                    sticky=True,
                    class_name="gis-tooltip-box",
                ),
                popup=folium.Popup(
                    popup_html,
                    max_width=320,
                    class_name="gis-popup",
                ),
            ).add_to(fmap)

    if active_target is not None:
        longitude = float(active_target["longitude"])
        latitude = float(active_target["latitude"])
        label = str(active_target.get("display_name", "分析目标"))
        target_estimate = estimate_deprivation_index(
            data,
            longitude,
            latitude,
        )
        if target_estimate["has_sample"]:
            popup_text = f"{target_estimate['estimated_di']} / 100"
            estimate_text = (
                f"剥夺指数 {target_estimate['estimated_di']} / 100 · "
                f"{target_estimate['band']}"
            )
        else:
            popup_text = "无法估算"
            estimate_text = "2km 内无小区样本"
        triangle_html = (
            '<div style="position:relative;width:14px;height:14px;">'
            '<div style="position:absolute;left:0;top:1px;width:0;'
            "height:0;border-left:7px solid transparent;"
            "border-right:7px solid transparent;"
            'border-bottom:12px solid #FFFFFF;"></div>'
            '<div style="position:absolute;left:2px;top:4px;width:0;'
            "height:0;border-left:5px solid transparent;"
            "border-right:5px solid transparent;"
            'border-bottom:8px solid #1F2922;"></div>'
            "</div>"
        )
        target_tooltip = (
            '<div class="gis-tooltip">'
            '<div class="gis-tooltip__name">'
            f"{html.escape(label)}"
            "</div>"
            '<div class="gis-tooltip__meta">'
            f"{estimate_text}"
            "</div>"
            "</div>"
        )
        if mode == "剥夺热力图":
            folium.CircleMarker(
                location=[latitude, longitude],
                radius=8,
                color="#1F2922",
                weight=2,
                opacity=1,
                fill=False,
                tooltip=f"选中位置：{label}",
            ).add_to(fmap)
        folium.Marker(
            location=[latitude, longitude],
            tooltip=folium.Tooltip(
                target_tooltip,
                sticky=True,
                class_name="gis-tooltip-box",
            ),
            popup=folium.Popup(
                popup_text,
                max_width=160,
                class_name="gis-popup",
            ),
            icon=folium.DivIcon(
                html=triangle_html,
                class_name="gis-click-triangle",
                icon_size=(14, 14),
                icon_anchor=(7, 7),
            ),
        ).add_to(fmap)
        folium.Circle(
            location=[latitude, longitude],
            radius=2000,
            color="#526B82",
            weight=1.5,
            dash_array="6, 6",
            fill=True,
            fill_color="#526B82",
            fill_opacity=0.1,
            tooltip="2km 圈层分析",
        ).add_to(fmap)

    map_scale_script = """
(function () {
    var legendHtml = __GIS_LEGEND_HTML__;

    function ensureLegend() {
        if (document.querySelector(".gis-map-legend")) return;
        var holder = document.createElement("div");
        holder.innerHTML = legendHtml;
        var style = holder.querySelector("style");
        var legend = holder.querySelector(".gis-map-legend");
        if (style) document.head.appendChild(style);
        if (legend) document.body.appendChild(legend);
    }

    function radiusForZoom(zoom) {
        if (zoom <= 12) return 2.5;
        if (zoom <= 14) return 4;
        return 6;
    }

    var tries = 0;
    var timer = window.setInterval(function () {
        tries += 1;
        var map = window.map;
        if (!map) {
            if (tries > 200) window.clearInterval(timer);
            return;
        }
        window.clearInterval(timer);
        ensureLegend();

        function updateRadius() {
            var base = radiusForZoom(map.getZoom());
            Object.keys(map._layers).forEach(function (key) {
                var layer = map._layers[key];
                if (
                    layer instanceof L.CircleMarker &&
                    layer.options &&
                    Math.abs(Number(layer.options.fillOpacity) - 0.72) < 0.001
                ) {
                    layer.setRadius(base);
                }
            });
        }

        function heatOptionsForZoom(zoom) {
            if (zoom >= 14) return { radius: 20, blur: 14 };
            if (zoom >= 12) return { radius: 30, blur: 20 };
            return { radius: 40, blur: 26 };
        }

        function updateHeatLayer() {
            var options = heatOptionsForZoom(map.getZoom());
            Object.keys(map._layers).forEach(function (key) {
                var layer = map._layers[key];
                if (
                    !layer ||
                    !(
                        layer._heat ||
                        (layer.options && layer.options.gradient)
                    )
                ) {
                    return;
                }
                if (typeof layer.setOptions === "function") {
                    layer.setOptions(options);
                } else if (layer.options) {
                    layer.options.radius = options.radius;
                    layer.options.blur = options.blur;
                    if (typeof layer.redraw === "function") layer.redraw();
                }
            });
        }

        function disableHeatMaskInteraction() {
            Object.keys(map._layers).forEach(function (key) {
                var layer = map._layers[key];
                if (
                    layer instanceof L.Rectangle &&
                    layer.options &&
                    String(layer.options.fillColor).toUpperCase() === "#FFFFFF" &&
                    Math.abs(Number(layer.options.fillOpacity) - 0.12) < 0.001
                ) {
                    if (layer.options.interactive) {
                        map.removeLayer(layer);
                        layer.options.interactive = false;
                        layer.addTo(map);
                    }
                    layer.options.interactive = false;
                    if (layer._path) {
                        L.DomUtil.removeClass(layer._path, "leaflet-interactive");
                        layer._path.setAttribute("pointer-events", "none");
                    }
                }
            });
        }

        Object.keys(map._layers).forEach(function (key) {
            var layer = map._layers[key];
            if (
                layer instanceof L.CircleMarker &&
                layer.options &&
                Math.abs(Number(layer.options.fillOpacity) - 0.72) < 0.001 &&
                !layer.__gisHoverBound
            ) {
                layer.__gisHoverBound = true;
                layer.on("mouseover", function () {
                    this.setRadius(radiusForZoom(map.getZoom()) + 1);
                });
                layer.on("mouseout", function () {
                    this.setRadius(radiusForZoom(map.getZoom()));
                });
            }
        });

        map.on("zoomend", function () {
            updateRadius();
            updateHeatLayer();
        });
        updateRadius();
        updateHeatLayer();
        disableHeatMaskInteraction();
    }, 50);
})();
""".replace("__GIS_LEGEND_HTML__", json.dumps(map_legend_html))
    script_url = (
        "data:text/javascript;base64,"
        + base64.b64encode(map_scale_script.encode("utf-8")).decode("ascii")
    )
    script_loader = folium.elements.JSCSSMixin()
    script_loader.default_js = [("gis-map-scale", script_url)]
    script_loader.add_to(fmap)
    return fmap


def render_deprivation_summary(
    data: pd.DataFrame,
    target: dict[str, object] | None,
) -> None:
    formula = (
        "DI = 规则分 ÷ 12 × 100；"
        "H = Σ(DIᵢ/dᵢ²) ÷ Σ(1/dᵢ²)，d 为点到小区距离（米）"
    )
    if target is None:
        primary = "该点剥夺指数 — / 100 · —"
        secondary = (
            "最近小区 — · 基于 2km 内 0 个小区反距离加权估算"
        )
    else:
        estimate = estimate_deprivation_index(
            data,
            float(target["longitude"]),
            float(target["latitude"]),
        )
        if estimate["has_sample"]:
            primary = (
                f"该点剥夺指数 {estimate['estimated_di']} / 100 · "
                f"{estimate['band']}"
            )
        else:
            primary = "该点 2km 内无小区样本，无法估算"
        nearest_di = estimate["nearest_di"]
        nearest_di_text = (
            f"{nearest_di} / 100" if nearest_di is not None else "—"
        )
        secondary = (
            f"最近小区 {html.escape(str(estimate['nearest_name']))} "
            f"{nearest_di_text} · 基于 2km 内 "
            f"{estimate['sample_count']} 个小区反距离加权估算"
        )

    st.markdown(
        '<div class="gis-deprivation-summary">'
        f'<div class="gis-deprivation-summary__primary">{primary}</div>'
        f'<div class="gis-deprivation-summary__secondary">{secondary}</div>'
        f'<div class="gis-deprivation-summary__formula">{formula}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_nearby_analysis(
    data: pd.DataFrame,
    longitude: float,
    latitude: float,
    location_name: str,
) -> None:
    nearby = nearby_residences(data, longitude, latitude, radius_km=2.0)
    st.markdown(f"### 2km 圈层探查：{location_name}")
    if nearby.empty:
        st.info("该位置 2km 范围内暂无住宅区数据。")
        return

    average_level = float(nearby["predicted_label"].mean())
    st.write(
        f"周边2km内共有 {len(nearby)} 个小区，"
        f"平均等级为 {average_level:.2f}（0～4级）"
    )
    nearest_names = "、".join(
        nearby.head(8)["display_residence_name"].astype(str).tolist()
    )
    st.write(f"最近的小区：{nearest_names}")
    st.dataframe(
        nearby[
            [
                "display_residence_name",
                "距离_m",
                "predicted_label",
                "predicted_level",
                "predicted_probability",
                "客观星级",
            ]
        ].rename(
            columns={
                "display_residence_name": "小区名称",
                "距离_m": "距搜索点（米）",
                "predicted_label": "AI 标签",
                "predicted_level": "AI 等级",
                "predicted_probability": "置信度",
                "客观星级": "客观宜居星级",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )


def render_community_panel(
    row: pd.Series,
    scaler,
    model,
) -> None:
    predicted_label, probability = predict_one(row, scaler, model)
    star_score = livability_star_score(row)
    pros, cons = pros_and_cons(row)
    advice = expert_advice(row, predicted_label)
    community_di = (
        int(row["di"])
        if "di" in row.index and pd.notna(row["di"])
        else deprivation_index(row)
    )

    left, middle, right = st.columns([1.0, 1.25, 0.95])
    level_color = LEVEL_COLORS[predicted_label]
    level_segments = "".join(
        '<span class="gis-level-segment'
        + (" is-active" if index <= predicted_label else "")
        + '"></span>'
        for index in range(5)
    )
    with left:
        st.subheader("AI 画像")
        st.markdown(
            f"""
            <div class="gis-ai-profile" style="--level-color:{level_color}">
              <div class="gis-ai-row">
                <div class="gis-ai-label">小区名称</div>
                <div class="gis-ai-value gis-ai-name">
                  {html.escape(str(row['display_residence_name']))}
                </div>
              </div>
              <div class="gis-ai-row">
                <div class="gis-ai-label">MLP 预测等级</div>
                <div class="gis-ai-value">
                  <div class="gis-level-badge">
                    <span class="gis-level-dot"></span>
                    等级 {predicted_label} · {LABEL_NAMES[predicted_label]}
                  </div>
                  <div class="gis-level-scale" role="img"
                       aria-label="等级 {predicted_label}，共 5 级">
                    {level_segments}
                  </div>
                </div>
              </div>
              <div class="gis-ai-row">
                <div class="gis-ai-label">剥夺指数</div>
                <div class="gis-ai-value">
                  <strong>{community_di} / 100</strong>
                </div>
              </div>
              <div class="gis-ai-row">
                <div class="gis-ai-label">模型置信度</div>
                <div class="gis-ai-value">
                  <div class="gis-confidence-value">{probability:.1%}</div>
                  <div class="gis-confidence-note">
                    基于 9 维特征的 MLP 输出概率
                  </div>
                </div>
              </div>
              <div class="gis-ai-row">
                <div class="gis-ai-label">经度</div>
                <div class="gis-ai-value gis-coordinate">
                  {float(row['住宅区经度']):.6f}
                </div>
              </div>
              <div class="gis-ai-row">
                <div class="gis-ai-label">纬度</div>
                <div class="gis-ai-value gis-coordinate">
                  {float(row['住宅区纬度']):.6f}
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with middle:
        st.subheader("四维客观能力")
        st.plotly_chart(
            radar_figure(row),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with right:
        st.subheader("宜居推荐")
        st.markdown(
            f":orange[{star_rating_text(star_score)} "
            f"**{star_score:.1f} / 5.0**]"
        )
        st.caption(
            "权重：医疗 25% · 教育 25% · 商业 30% · 绿地 20%"
        )
        st.markdown("#### 真实优点")
        for message in pros:
            st.success(message)
        st.markdown("#### 真实短板")
        if cons:
            for message in cons:
                st.error(message)
        else:
            st.markdown(
                '<div class="gis-empty-state">'
                "四维指标均超过阈值，未识别到明显短板"
                "</div>",
                unsafe_allow_html=True,
            )
        st.markdown("#### 专家建议")
        for message in advice:
            st.info(message)


for required_file in (
    DATA_FILE,
    SCALER_FILE,
    MLP_MODEL_FILE,
    *POI_FILES.values(),
):
    if not required_file.exists():
        st.error(f"缺少必要文件：{required_file}")
        st.stop()

data_mtime_ns = DATA_FILE.stat().st_mtime_ns
scaler_mtime_ns = SCALER_FILE.stat().st_mtime_ns
model_mtime_ns = MLP_MODEL_FILE.stat().st_mtime_ns
poi_specs = tuple(
    (category, str(path), path.stat().st_mtime_ns)
    for category, path in POI_FILES.items()
)

data = load_and_predict(
    str(DATA_FILE),
    str(SCALER_FILE),
    str(MLP_MODEL_FILE),
    data_mtime_ns,
    scaler_mtime_ns,
    model_mtime_ns,
)
data = attach_deprivation_index(data)
scaler, model = load_models(str(SCALER_FILE), str(MLP_MODEL_FILE))
all_pois = load_pois(poi_specs)

with st.sidebar:
    st.title("面向新市民的苏州宜居推荐与空间评估系统")
    st.caption("9 维真实设施特征驱动的五分类 MLP 空间评估")
    selected_region = st.selectbox(
        "选择苏州市区域",
        REGION_OPTIONS,
        index=0,
    )


filtered_data = filter_region(data, selected_region)
filtered_pois = filter_poi_region(all_pois, selected_region)
if filtered_data.empty:
    st.error("当前筛选区域没有可用住宅区数据。")
    st.stop()

if "search_query" not in st.session_state:
    st.session_state["search_query"] = ""
if "search_result" not in st.session_state:
    st.session_state["search_result"] = None
if "circle_target" not in st.session_state:
    st.session_state["circle_target"] = None
if "search_signature" not in st.session_state:
    st.session_state["search_signature"] = None

with st.sidebar:
    st.divider()
    st.success("核心引擎：多层感知机（MLP）神经网络")
    st.caption("StandardScaler · SMOTE · 三层网络 (128, 64, 32)")
    metric_col_1, metric_col_2 = st.columns(2)
    metric_col_1.metric("Accuracy", f"{MLP_ACCURACY:.2%}")
    metric_col_2.metric("Macro-F1", f"{MLP_MACRO_F1:.4f}")
    st.progress(
        MLP_ACCURACY,
        text=f"测试集准确率：{MLP_ACCURACY:.2%}",
    )
    st.progress(
        MLP_MACRO_F1,
        text=f"Macro-F1：{MLP_MACRO_F1:.4f}",
    )

st.title("面向新市民的苏州宜居推荐与空间评估系统")
st.caption(
    "真实 POI 可达性 · 居住拥挤度 · MLP 五分类空间评估"
)

control_left, control_right = st.columns([4, 8])
with control_left:
    display_mode = st.radio(
        "地图显示模式",
        ["五色散点图", "剥夺热力图"],
        horizontal=True,
        key="display_mode",
    )
with control_right:
    query = st.text_input(
        "搜索小区名称、真实 POI 或经纬度",
        placeholder="如 苏州大学 或 120.62,31.30",
        key="search_query",
    )

search_result = resolve_search(query, filtered_data, filtered_pois)
st.session_state["search_result"] = search_result
search_signature = (selected_region, query)
if st.session_state["search_signature"] != search_signature:
    st.session_state["search_signature"] = search_signature
    if (
        search_result is not None
        and search_result["kind"] != "residence"
    ):
        st.session_state["circle_target"] = {
            "longitude": float(search_result["longitude"]),
            "latitude": float(search_result["latitude"]),
            "display_name": str(search_result["display_name"]),
        }
    else:
        st.session_state["circle_target"] = None

map_target = st.session_state.get("circle_target")
if (
    map_target is None
    and search_result is not None
    and search_result["kind"] == "residence"
):
    map_target = {
        "longitude": float(search_result["longitude"]),
        "latitude": float(search_result["latitude"]),
        "display_name": str(search_result["display_name"]),
    }
map_object = build_map(
    filtered_data,
    display_mode,
    map_target,
)
map_result = st_folium(
    map_object,
    height=600,
    use_container_width=True,
    returned_objects=["last_clicked", "last_object_clicked"],
)

last_clicked = map_result.get("last_clicked") if map_result else None
last_object_clicked = (
    map_result.get("last_object_clicked") if map_result else None
)

effective_click = last_clicked or last_object_clicked

if effective_click is not None:
    clicked_longitude = float(effective_click["lng"])
    clicked_latitude = float(effective_click["lat"])
    new_circle_target = {
        "longitude": clicked_longitude,
        "latitude": clicked_latitude,
        "display_name": "地图点击位置",
    }
    current_target = st.session_state.get("circle_target")
    if new_circle_target != current_target:
        st.session_state["circle_target"] = new_circle_target
        st.rerun()

current_circle_target = st.session_state.get("circle_target")
persisted_click_target = (
    current_circle_target
    if current_circle_target is not None
    and str(current_circle_target.get("display_name", "")) == "地图点击位置"
    else None
)

active_target = None
active_kind = None
if effective_click is not None:
    active_target = {
        "longitude": float(effective_click["lng"]),
        "latitude": float(effective_click["lat"]),
        "display_name": "地图点击位置",
    }
    active_kind = "click"
elif persisted_click_target is not None:
    active_target = persisted_click_target
    active_kind = "click"
elif search_result is not None:
    active_target = {
        "longitude": float(search_result["longitude"]),
        "latitude": float(search_result["latitude"]),
        "display_name": str(search_result["display_name"]),
    }
    active_kind = str(search_result["kind"])
elif current_circle_target is not None:
    active_target = current_circle_target
    active_kind = "poi"

render_deprivation_summary(filtered_data, active_target)

if active_kind == "click":
    clicked_longitude = float(active_target["longitude"])
    clicked_latitude = float(active_target["latitude"])
    nearest, nearest_distance = nearest_residence(
        data,
        clicked_longitude,
        clicked_latitude,
    )
    if nearest_distance < CLICK_COMMUNITY_RADIUS_M:
        render_community_panel(nearest, scaler, model)
    else:
        render_nearby_analysis(
            data,
            clicked_longitude,
            clicked_latitude,
            "地图点击位置",
        )
elif search_result is not None:
    if search_result["kind"] == "residence":
        matches = data[
            (data["住宅区名称"] == search_result["name"])
            & np.isclose(
                data["住宅区经度"],
                float(search_result["longitude"]),
            )
            & np.isclose(
                data["住宅区纬度"],
                float(search_result["latitude"]),
            )
        ]
        if not matches.empty:
            render_community_panel(matches.iloc[0], scaler, model)
    else:
        render_nearby_analysis(
            data,
            float(search_result["longitude"]),
            float(search_result["latitude"]),
            str(search_result["display_name"]),
        )
