# -*- coding: utf-8 -*-
"""
CSS样式定义 - 大地科学配色体系（暖光模式）

配色灵感：土壤本身
- 暖沙底色：#faf8f5
- 氧化土色（赤铜）：#c87941
- 干旱植被（鼠尾草绿）：#6b8f71
- 矿物光泽（柔金）：#d4a855
"""

CSS = """
<style>
    /* ===== 大地科学配色体系 - 暖光模式 ===== */
    :root {
        /* 背景色系 - 暖白/暖灰 */
        --bg: #faf8f5;               /* 暖沙底色 */
        --bg-elevated: #ffffff;       /* 卡片/面板 — 纯白 */
        --bg-surface: #f3f0ec;       /* 悬浮层/次级背景 */
        --sidebar-bg: #1c1917;       /* 深暖侧边栏 */

        /* 强调色系 - 大地色 */
        --accent: #c87941;           /* 赤铜 - 氧化土色，主强调 */
        --accent-light: rgba(200,121,65,0.1);  /* 赤铜浅色 */
        --accent-hover: #b5693a;     /* 赤铜hover */
        --secondary: #5a7d5f;        /* 鼠尾草绿 */
        --secondary-light: rgba(90,125,95,0.1);
        --gold: #b8922e;             /* 柔金 */

        /* 文字色系 */
        --text-primary: #2d2a26;     /* 暖深棕 */
        --text-secondary: #6b6560;   /* 暖中灰 */
        --text-muted: #9a9490;       /* 暖浅灰 */

        /* 边框与分割 */
        --border: #e8e4df;           /* 暖边框 */
        --border-light: #f0ece8;

        /* 状态色 */
        --success: #5a7d5f;
        --warning: #b8922e;
        --danger: #c45c4a;
    }

    /* ===== 全局样式 ===== */
    .stApp {
        background: var(--bg);
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--text-primary);
    }

    /* ===== 侧边栏 ===== */
    [data-testid="stSidebar"] {
        background: var(--sidebar-bg);
        border-right: none;
    }
    [data-testid="stSidebar"] *:not(.badge):not(.badge *) {
        color: #c9c2ba !important;
    }
    [data-testid="stSidebar"] .badge {
        color: #f0ebe5 !important;
        background: rgba(200,121,65,0.35) !important;
        border: 1px solid rgba(200,121,65,0.6);
    }
    [data-testid="stSidebar"] .stRadio label {
        color: #a09890 !important;
        font-size: 14px;
        padding: 8px 14px;
        border-radius: 8px;
        margin: 2px 0;
        transition: all 0.15s ease;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        color: #2d2a26 !important;
        background: rgba(255,255,255,0.06);
    }
    [data-testid="stSidebar"] .stMarkdown { color: #a09890 !important; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong { color: #2d2a26 !important; }

    /* ===== 标题层级 ===== */
    h1 {
        color: var(--text-primary);
        font-weight: 700;
        font-size: 1.6rem;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
        border-bottom: 2px solid var(--accent);
        padding-bottom: 0.5rem;
    }
    h2 {
        color: var(--text-primary);
        font-weight: 600;
        font-size: 1.2rem;
        margin-top: 1.5rem;
    }
    h3 {
        color: var(--text-secondary);
        font-weight: 500;
        font-size: 1rem;
    }

    /* ===== 按钮 ===== */
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s ease;
        background: var(--accent);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
    }
    .stButton > button:hover {
        background: var(--accent-hover);
        box-shadow: 0 4px 12px rgba(200,121,65,0.25);
        transform: translateY(-1px);
    }
    .stButton > button[data-testid="baseButton-secondary"],
    .stButton > button[type="secondary"] {
        background: var(--bg-elevated);
        color: var(--text-secondary);
        border: 1px solid var(--border);
    }
    .stButton > button[data-testid="baseButton-secondary"]:hover,
    .stButton > button[type="secondary"]:hover {
        color: var(--accent);
        border-color: var(--accent);
        background: var(--accent-light);
    }

    /* ===== 卡片 ===== */
    .card {
        background: var(--bg-elevated);
        border-radius: 12px;
        border: none;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.03);
    }
    .card:hover {
        box-shadow: 0 4px 16px rgba(0,0,0,0.06);
    }

    /* ===== Metric卡片 ===== */
    [data-testid="stMetric"] {
        background: var(--bg-elevated);
        border-radius: 12px;
        border: none;
        padding: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    [data-testid="stMetricLabel"] {
        color: var(--text-secondary);
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stMetricValue"] {
        color: var(--accent);
        font-weight: 700;
        font-size: 2rem;
    }
    [data-testid="stMetricDelta"] {
        color: var(--secondary) !important;
    }

    /* ===== 徽章 Badge ===== */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 500;
    }
    .badge-copper {
        background: var(--accent-light);
        color: var(--accent);
        border: 1px solid rgba(200,121,65,0.2);
    }
    .badge-sage {
        background: var(--secondary-light);
        color: var(--secondary);
        border: 1px solid rgba(90,125,95,0.2);
    }
    .badge-gold {
        background: rgba(184,146,46,0.1);
        color: var(--gold);
        border: 1px solid rgba(184,146,46,0.2);
    }
    .badge-terracotta {
        background: rgba(196,92,74,0.1);
        color: var(--danger);
        border: 1px solid rgba(196,92,74,0.2);
    }
    .badge-warm {
        background: var(--bg-surface);
        color: var(--text-secondary);
        border: 1px solid var(--border);
    }
    /* 兼容旧名称 */
    .badge-teal { background: var(--accent-light); color: var(--accent); border: 1px solid rgba(200,121,65,0.2); }
    .badge-green { background: var(--secondary-light); color: var(--secondary); border: 1px solid rgba(90,125,95,0.2); }
    .badge-amber { background: rgba(184,146,46,0.1); color: var(--gold); border: 1px solid rgba(184,146,46,0.2); }
    .badge-red { background: rgba(196,92,74,0.1); color: var(--danger); border: 1px solid rgba(196,92,74,0.2); }
    .badge-gray { background: var(--bg-surface); color: var(--text-secondary); border: 1px solid var(--border); }

    /* ===== 信息框 ===== */
    .info-box {
        background: var(--bg-elevated);
        border-left: 4px solid var(--accent);
        border-radius: 0 12px 12px 0;
        padding: 16px 20px;
        color: var(--text-primary);
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .info-box.warning {
        border-left-color: var(--warning);
    }
    .info-box.success {
        border-left-color: var(--success);
    }

    /* ===== 表格 ===== */
    .dataframe {
        border: none !important;
        background: var(--bg-elevated) !important;
        color: var(--text-primary) !important;
    }
    .dataframe thead th {
        background: var(--bg-surface) !important;
        color: var(--text-secondary) !important;
        font-weight: 600;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        border-bottom: 2px solid var(--border) !important;
        padding: 12px 16px !important;
    }
    .dataframe tbody tr {
        background: var(--bg-elevated) !important;
        border-bottom: 1px solid var(--border-light) !important;
    }
    .dataframe tbody tr:nth-child(even) {
        background: var(--bg-surface) !important;
    }
    .dataframe tbody tr:hover {
        background: var(--accent-light) !important;
    }
    .dataframe td {
        color: var(--text-primary) !important;
        padding: 12px 16px !important;
    }

    /* ===== Expander ===== */
    .streamlit-expanderHeader {
        background: var(--bg-elevated);
        border-radius: 12px;
        border: 1px solid var(--border);
        color: var(--text-primary);
    }
    .streamlit-expanderHeader:hover {
        background: var(--bg-surface);
    }
    .streamlit-expanderContent {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-top: none;
        border-radius: 0 0 12px 12px;
    }

    /* ===== Tabs ===== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: var(--bg-surface);
        border-radius: 12px;
        padding: 6px;
        border: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
        font-size: 14px;
        color: var(--text-secondary);
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: var(--bg-elevated);
        color: var(--text-primary);
    }
    .stTabs [aria-selected="true"] {
        background: var(--accent) !important;
        color: white !important;
    }

    /* ===== 图表区域 ===== */
    .stPyplot, .stPlotlyChart {
        background: var(--bg-elevated);
        border-radius: 12px;
        border: 1px solid var(--border);
        padding: 16px;
    }

    /* ===== 分隔线 ===== */
    .divider {
        border: none;
        border-top: 1px solid var(--border);
        margin: 24px 0;
    }
    hr {
        border-color: var(--border);
    }

    /* ===== 侧边栏统计 ===== */
    .sidebar-stat {
        background: rgba(255,255,255,0.04);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
    }
    .sidebar-stat-label {
        color: #7a7570;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .sidebar-stat-value {
        color: #2d2a26;
        font-size: 14px;
        font-weight: 600;
        margin-top: 4px;
    }

    /* ===== 聊天输入框 ===== */
    .stChatInput {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    .stChatInput:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 2px var(--accent-light);
    }
    [data-testid="stChatInputContainer"] {
        background: transparent;
    }

    /* ===== 聊天消息 ===== */
    [data-testid="stChatMessage"] {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px;
    }
    [data-testid="stChatMessageContent"] {
        color: var(--text-primary);
    }

    /* ===== 下载按钮 ===== */
    .stDownloadButton > button {
        background: var(--bg-elevated);
        color: var(--text-secondary);
        border: 1px solid var(--border);
        font-size: 13px;
        border-radius: 8px;
    }
    .stDownloadButton > button:hover {
        color: var(--accent);
        border-color: var(--accent);
        background: var(--accent-light);
    }

    /* ===== Selectbox / Multiselect ===== */
    .stSelectbox > div > div, .stMultiSelect > div > div {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 8px;
        color: var(--text-primary);
    }
    .stSelectbox [data-baseweb="select"], .stMultiSelect [data-baseweb="select"] {
        background: var(--bg-elevated);
    }
    [data-baseweb="tag"] {
        background: var(--accent-light) !important;
        color: var(--accent) !important;
    }

    /* ===== Slider ===== */
    .stSlider > div > div > div {
        background: var(--bg-surface);
    }
    .stSlider [data-baseweb="slider"] {
        background: var(--accent-light);
    }

    /* ===== Number Input ===== */
    .stNumberInput > div > div {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 8px;
        color: var(--text-primary);
    }

    /* ===== Text Input ===== */
    .stTextInput > div > div {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 8px;
    }
    .stTextInput input {
        color: var(--text-primary) !important;
    }

    /* ===== Progress Bar ===== */
    .stProgress > div > div > div {
        background: var(--bg-surface);
    }
    .stProgress .st-ba {
        background: var(--accent);
    }

    /* ===== Alert / Info / Warning / Error ===== */
    .stAlert, .stInfo, .stWarning, .stError, .stSuccess {
        background: var(--bg-elevated);
        border-radius: 12px;
        border: 1px solid var(--border);
    }
    .stWarning {
        border-left: 4px solid var(--warning);
    }
    .stError {
        border-left: 4px solid var(--danger);
    }
    .stSuccess {
        border-left: 4px solid var(--success);
    }

    /* ===== Health Score Circle ===== */
    .health-score {
        width: 120px;
        height: 120px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 auto;
        position: relative;
    }
    .health-score::before {
        content: '';
        position: absolute;
        inset: -4px;
        border-radius: 50%;
        background: conic-gradient(var(--accent) var(--score), var(--bg-surface) 0);
    }
    .health-score-inner {
        width: 100%;
        height: 100%;
        border-radius: 50%;
        background: var(--bg-elevated);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
    }

    /* ===== Insight Box ===== */
    .insight-box {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-left: 4px solid var(--gold);
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .insight-box .insight-title {
        color: var(--gold);
        font-weight: 600;
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .insight-box .insight-content {
        color: var(--text-primary);
        line-height: 1.6;
    }

    /* ===== Pipeline Step ===== */
    .pipeline-step {
        display: flex;
        align-items: center;
        padding: 12px 16px;
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 8px;
        margin: 4px 0;
    }
    .pipeline-step .step-number {
        width: 24px;
        height: 24px;
        border-radius: 50%;
        background: var(--accent);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 600;
        margin-right: 12px;
    }
    .pipeline-step .step-name {
        color: var(--text-primary);
        font-weight: 500;
    }

    /* ===== Data Quality Indicator ===== */
    .quality-indicator {
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .quality-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
    }
    .quality-dot.good { background: var(--success); }
    .quality-dot.warning { background: var(--warning); }
    .quality-dot.danger { background: var(--danger); }

    /* ===== Plotly Modebar ===== */
    .js-plotly-plot .plotly .modebar {
        background: transparent !important;
    }
    .js-plotly-plot .plotly .modebar-btn path {
        fill: var(--text-muted) !important;
    }
    .js-plotly-plot .plotly .modebar-btn:hover path {
        fill: var(--accent) !important;
    }

    /* ===== Checkbox / Radio 文字 ===== */
    .stCheckbox label, .stRadio label {
        color: var(--text-primary) !important;
    }

    /* ===== Streamlit 原生组件覆盖 ===== */
    .stMarkdown, .stText {
        color: var(--text-primary);
    }
    p {
        color: var(--text-secondary);
    }
    label {
        color: var(--text-primary) !important;
    }
    .stCaption {
        color: var(--text-muted) !important;
    }

    /* ===== File Uploader ===== */
    .stFileUploader {
        border: 2px dashed var(--border);
        border-radius: 12px;
        background: var(--bg-surface);
    }
    .stFileUploader:hover {
        border-color: var(--accent);
    }
</style>
"""


def apply_styles(st):
    """应用CSS样式"""
    st.markdown(CSS, unsafe_allow_html=True)


# Plotly暖光主题配置
PLOTLY_TEMPLATE = {
    'layout': {
        'paper_bgcolor': 'rgba(0,0,0,0)',
        'plot_bgcolor': 'rgba(0,0,0,0)',
        'font': {'color': '#2d2a26', 'family': '-apple-system, BlinkMacSystemFont, Segoe UI'},
        'title': {'font': {'color': '#2d2a26', 'size': 16}},
        'axis': {
            'title': {'font': {'color': '#6b6560'}},
            'tickfont': {'color': '#9a9490'},
            'gridcolor': '#e8e4df',
            'linecolor': '#e8e4df',
            'zerolinecolor': '#d0ccc7'
        },
        'legend': {
            'font': {'color': '#6b6560'},
            'bgcolor': 'rgba(0,0,0,0)'
        },
        'colorscale': {
            'sequential': [[0, '#c87941'], [1, '#d4a855']],
            'diverging': [[0, '#5a7d5f'], [0.5, '#faf8f5'], [1, '#c87941']]
        }
    }
}
