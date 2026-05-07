# -*- coding: utf-8 -*-
"""
共享UI组件 - 大地科学配色
"""

import streamlit as st
from config import SALT_LEVELS


def card(content: str = "", style: str = "") -> str:
    """卡片HTML"""
    style_attr = f' style="{style}"' if style else ''
    return f'<div class="card"{style_attr}>{content}</div>'


def badge(text: str, variant: str = "copper") -> str:
    """
    徽章组件
    
    Args:
        text: 徽章文字
        variant: 样式变体 (copper/sage/gold/terracotta/warm)
    
    Returns:
        HTML字符串
    """
    return f'<span class="badge badge-{variant}">{text}</span>'


def metric_card(label: str, value: str, delta: str = None, help_text: str = None) -> str:
    """
    指标卡HTML
    
    Args:
        label: 指标名称
        value: 指标值
        delta: 变化量（可选）
        help_text: 提示文字（可选）
    
    Returns:
        HTML字符串
    """
    delta_html = f'<div style="color: var(--secondary); font-size: 12px;">{delta}</div>' if delta else ''
    help_html = f'<div style="color: var(--text-muted); font-size: 11px; margin-top: 4px;">{help_text}</div>' if help_text else ''
    return f'''
    <div class="card" style="padding: 20px;">
        <div style="color: var(--text-secondary); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em;">{label}</div>
        <div style="color: var(--accent); font-size: 2rem; font-weight: 700; margin: 8px 0;">{value}</div>
        {delta_html}
        {help_html}
    </div>
    '''


def empty_state(icon: str, title: str, description: str) -> None:
    """
    空状态提示
    
    Args:
        icon: 图标（用文字模拟）
        title: 标题
        description: 描述文字
    """
    st.info(f"**{title}**\n\n{description}")


def info_box(title: str, content: str, variant: str = "") -> str:
    """
    信息框HTML
    
    Args:
        title: 标题
        content: 内容
        variant: 变体 (warning/success/danger)
    
    Returns:
        HTML字符串
    """
    variant_class = f" {variant}" if variant else ""
    return f'''
    <div class="info-box{variant_class}">
        <div style="font-weight: 600; margin-bottom: 8px; color: var(--text-primary);">{title}</div>
        <div style="color: var(--text-secondary);">{content}</div>
    </div>
    '''


def salt_level_badge(ec_value: float) -> tuple[str, str]:
    """
    根据含盐量返回盐渍化等级徽章
    
    Args:
        ec_value: 电导率值 (mS/cm)
    
    Returns:
        tuple: (徽章HTML, 等级名称)
    """
    for min_val, max_val, level_name, css_class in SALT_LEVELS:
        if min_val <= ec_value < max_val:
            badge_html = f'<span class="badge badge-{css_class.replace("badge-", "")}">{level_name}</span>'
            return badge_html, level_name
    return badge("未知", "warm"), "未知"


def render_sidebar_stats(df, vector_dim: int):
    """
    渲染侧边栏统计数据
    
    Args:
        df: 数据DataFrame
        vector_dim: 光谱向量维度
    """
    kb_count = 46  # 知识库主题数
    kb_cats = 11   # 知识库分类数
    
    st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">样本总数</div><div class="sidebar-stat-value">{len(df)}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">向量维度</div><div class="sidebar-stat-value">{vector_dim}维</div></div>', unsafe_allow_html=True)
    
    area_count = df['studyArea'].nunique() if 'studyArea' in df.columns else '—'
    st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">地区数量</div><div class="sidebar-stat-value">{area_count}</div></div>', unsafe_allow_html=True)
    
    if 'soilEc_mScm' in df.columns:
        ec_min = df['soilEc_mScm'].min()
        ec_max = df['soilEc_mScm'].max()
        ec_val = f"{ec_min:.1f} ~ {ec_max:.1f}"
    else:
        ec_val = '—'
    st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">含盐量范围</div><div class="sidebar-stat-value">{ec_val} mS/cm</div></div>', unsafe_allow_html=True)
    
    st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">知识库</div><div class="sidebar-stat-value">{kb_count} 个主题 · {kb_cats} 分类</div></div>', unsafe_allow_html=True)


def divider():
    """分隔线"""
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)


def health_score(score: float, size: int = 120) -> str:
    """
    健康度评分展示组件
    
    Args:
        score: 评分 0-100
        size: 圆圈大小
    
    Returns:
        HTML字符串
    """
    # 根据分数选择颜色
    if score >= 80:
        color = "var(--success)"
        label_color = "优秀"
    elif score >= 60:
        color = "var(--gold)"
        label_color = "良好"
    elif score >= 40:
        color = "var(--warning)"
        label_color = "一般"
    else:
        color = "var(--danger)"
        label_color = "需改进"
    
    # 计算圆环角度 (score%)
    angle = (score / 100) * 360
    
    return f'''
    <div style="text-align: center; margin: 20px 0;">
        <div style="
            width: {size}px;
            height: {size}px;
            border-radius: 50%;
            background: conic-gradient({color} {angle}deg, var(--bg-surface) 0);
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto;
            padding: 6px;
        ">
            <div style="
                width: {size - 12}px;
                height: {size - 12}px;
                border-radius: 50%;
                background: var(--bg-elevated);
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
            ">
                <div style="color: {color}; font-size: 1.5rem; font-weight: 700;">{score}</div>
                <div style="color: var(--text-muted); font-size: 10px; text-transform: uppercase;">{label_color}</div>
            </div>
        </div>
    </div>
    '''


def insight_box(title: str, content: str, icon: str = None) -> str:
    """
    自动洞察展示框
    
    Args:
        title: 洞察标题
        content: 洞察内容
        icon: 图标（可选）
    
    Returns:
        HTML字符串
    """
    icon_html = f'<span style="margin-right: 8px;">{icon}</span>' if icon else ''
    return f'''
    <div class="insight-box">
        <div class="insight-title">{icon_html}{title}</div>
        <div class="insight-content">{content}</div>
    </div>
    '''


def quality_indicator(status: str, label: str = None) -> str:
    """
    数据质量指示器
    
    Args:
        status: 状态 (good/warning/danger)
        label: 标签文字（可选）
    
    Returns:
        HTML字符串
    """
    dot_class = f"quality-dot {status}"
    label_html = f'<span style="margin-left: 8px; color: var(--text-secondary);">{label}</span>' if label else ''
    return f'''
    <div class="quality-indicator">
        <div class="{dot_class}"></div>
        {label_html}
    </div>
    '''


def pipeline_step(step_num: int, step_name: str, params: str = None) -> str:
    """
    预处理流水线步骤展示
    
    Args:
        step_num: 步骤编号
        step_name: 步骤名称
        params: 参数字符串（可选）
    
    Returns:
        HTML字符串
    """
    params_html = f'<span style="color: var(--text-muted); font-size: 12px;">({params})</span>' if params else ''
    return f'''
    <div class="pipeline-step">
        <div class="step-number">{step_num}</div>
        <div class="step-name">{step_name} {params_html}</div>
    </div>
    '''


def formula_box(latex: str, title: str = None) -> str:
    """
    数学公式展示框
    
    Args:
        latex: LaTeX公式
        title: 公式标题（可选）
    
    Returns:
        Markdown字符串
    """
    title_html = f"**{title}**\n\n" if title else ""
    return f"{title_html}`{latex}`"


def stat_card(title: str, value: str, subtitle: str = None, trend: str = None) -> str:
    """
    统计卡片（用于仪表盘）
    
    Args:
        title: 卡片标题
        value: 主要数值
        subtitle: 副标题（可选）
        trend: 趋势指示（up/down/neutral）
    
    Returns:
        HTML字符串
    """
    trend_icons = {
        'up': '<span style="color: var(--success);">↑</span>',
        'down': '<span style="color: var(--danger);">↓</span>',
        'neutral': '<span style="color: var(--text-muted);">→</span>'
    }
    trend_html = trend_icons.get(trend, '') if trend else ''
    subtitle_html = f'<div style="color: var(--text-muted); font-size: 12px;">{subtitle}</div>' if subtitle else ''
    
    return f'''
    <div class="card" style="padding: 20px; text-align: center;">
        <div style="color: var(--text-secondary); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em;">{title}</div>
        <div style="color: var(--accent); font-size: 2.5rem; font-weight: 700; margin: 8px 0;">{trend_html} {value}</div>
        {subtitle_html}
    </div>
    '''


def quick_action_card(title: str, description: str, icon: str, link: str = None) -> str:
    """
    快速操作卡片
    
    Args:
        title: 卡片标题
        description: 描述文字
        icon: 图标
        link: 链接（可选）
    
    Returns:
        Markdown字符串
    """
    link_html = f" → [跳转](#{link})" if link else ""
    return f"**{icon} {title}**{link_html}\n\n{description}"


def plot_spectrum_comparison(wavelengths, spectra_dict, title="光谱对比图", xlabel="波长 (nm)", ylabel="反射率"):
    """
    绘制光谱对比图 (matplotlib - 已弃用，建议使用plotly)
    
    Args:
        wavelengths: 波长数组
        spectra_dict: {样本ID: 光谱向量} 的字典
        title: 图表标题
        xlabel: X轴标签
        ylabel: Y轴标签
    
    Returns:
        matplotlib Figure对象
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 设置深色背景
    plt.style.use('dark_background')
    
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('#faf8f5')
    ax.set_facecolor('#faf8f5')
    
    colors = ['#c87941', '#6b8f71', '#d4a855', '#c45c4a', '#8b7355']
    
    for i, (sample_id, spectrum) in enumerate(spectra_dict.items()):
        ax.plot(wavelengths, spectrum, label=sample_id, linewidth=1.5, color=colors[i % len(colors)])
    
    ax.set_xlabel(xlabel, fontsize=12, color='#9a9490')
    ax.set_ylabel(ylabel, fontsize=12, color='#9a9490')
    ax.set_title(title, color='#2d2a26')
    ax.legend(fontsize=9, facecolor='#faf8f5', edgecolor='#e8e4df')
    ax.grid(True, alpha=0.2, color='#e8e4df')
    ax.tick_params(colors='#9a9490')
    
    return fig


def get_spectral_quality_score(vectors: np.ndarray) -> float:
    """
    计算光谱质量评分（简化版）
    
    Args:
        vectors: 光谱向量矩阵 (N, D)
    
    Returns:
        质量评分 0-100
    """
    import numpy as np
    
    # 1. 信噪比估算（用相邻波段差异的标准差）
    diff_std = np.std(np.diff(vectors, axis=1))
    snr_score = min(100, 100 / (diff_std * 100 + 1))
    
    # 2. 方差保留度
    total_var = np.var(vectors)
    if total_var > 0:
        var_score = min(100, total_var * 100)
    else:
        var_score = 50
    
    # 3. 数值稳定性（NaN/Inf检查）
    valid_ratio = np.sum(np.isfinite(vectors)) / vectors.size
    valid_score = valid_ratio * 100
    
    # 综合评分
    score = (snr_score * 0.3 + var_score * 0.4 + valid_score * 0.3)
    return round(min(100, max(0, score)), 1)
