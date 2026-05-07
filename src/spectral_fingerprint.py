# -*- coding: utf-8 -*-
"""
光谱指纹模块 - 环形/径向光谱指纹可视化

核心功能：
- 将726维光谱数据映射到极坐标系统
- 波长作为角度（350nm=0°, 1075nm=360°）
- 反射率作为半径
- 支持多指纹叠加对比
- 大地色调渐变配色
"""

import numpy as np
import plotly.graph_objects as go


def create_spectral_fingerprint(
    spectrum: np.ndarray,
    wavelengths: np.ndarray = None,
    name: str = "Sample",
    color: str = None,
    show_trace: bool = True
) -> go.Scatterpolar:
    """
    创建单条光谱的极坐标指纹图
    
    Args:
        spectrum: 光谱向量 (D,)
        wavelengths: 波长数组 (D,)，默认350-1075nm线性分布
        name: 样本名称（用于图例）
        color: 线条颜色，不指定则自动分配
        show_trace: 是否显示轨迹线
    
    Returns:
        Plotly Scatterpolar trace
    """
    n_points = len(spectrum)
    
    # 波长转角度：350nm=0°, 1075nm=360°
    if wavelengths is None:
        angles = np.linspace(0, 360, n_points, endpoint=False)
    else:
        angles = (wavelengths - wavelengths[0]) / (wavelengths[-1] - wavelengths[0]) * 360
    
    # 归一化反射率到半径范围 [0.3, 1.0]，留出中心空白便于观察
    spec_min = spectrum.min()
    spec_max = spectrum.max()
    spec_range = spec_max - spec_min if spec_max != spec_min else 1
    
    radii = 0.3 + 0.7 * (spectrum - spec_min) / spec_range
    
    # 闭合环形（首尾相连）
    angles_closed = np.append(angles, angles[0])
    radii_closed = np.append(radii, radii[0])
    
    # customdata 也需要闭合，用于 hover 显示
    # wavelengths 和 spectrum 都需要 append 第一个元素
    wavelengths_closed = np.append(wavelengths, wavelengths[0]) if wavelengths is not None else np.append(angles, angles[0])
    spectrum_closed = np.append(spectrum, spectrum[0])  # 闭合反射率
    
    trace = go.Scatterpolar(
        r=radii_closed,
        theta=angles_closed,
        mode='lines' if show_trace else 'markers',
        name=name,
        line=dict(
            color=color,
            width=2
        ),
        marker=dict(
            size=4,
            color=color
        ) if not show_trace else None,
        customdata=np.stack([wavelengths_closed, spectrum_closed], axis=-1),
        hovertemplate=(
            "<b>%{fullData.name}</b><br>"
            "波长: %{customdata[0]:.1f} nm<br>"
            "反射率: %{customdata[1]:.4f}<br>"
            "显示半径: %{r:.3f}"
            "<extra></extra>"
        )
    )
    
    return trace


def create_fingerprint_heatmap(
    spectrum: np.ndarray,
    wavelengths: np.ndarray = None,
    name: str = "Heatmap",
    color_start: str = '#6b8f71',  # 鼠尾草绿
    color_end: str = '#c87941'     # 赤铜
) -> go.Scatterpolar:
    """
    创建光谱指纹的热力图版本（用于背景）
    
    Args:
        spectrum: 光谱向量 (D,)
        wavelengths: 波长数组 (D,)
        name: 名称
        color_start: 低值颜色
        color_end: 高值颜色
    
    Returns:
        Plotly Scatterpolar trace
    """
    n_points = len(spectrum)
    
    if wavelengths is None:
        angles = np.linspace(0, 360, n_points, endpoint=False)
    else:
        angles = (wavelengths - wavelengths[0]) / (wavelengths[-1] - wavelengths[0]) * 360
    
    # 归一化
    spec_min = spectrum.min()
    spec_max = spectrum.max()
    spec_range = spec_max - spec_min if spec_max != spec_min else 1
    
    radii = 0.3 + 0.7 * (spectrum - spec_min) / spec_range
    
    # 闭合
    angles_closed = np.append(angles, angles[0])
    radii_closed = np.append(radii, radii[0])
    
    trace = go.Scatterpolar(
        r=radii_closed,
        theta=angles_closed,
        mode='lines',
        name=name,
        line=dict(
            color=color_end,
            width=8,
            shape='spline'
        ),
        fill='toself',
        fillcolor='rgba(200,121,65,0.3)',
        hoverinfo='skip'
    )
    
    return trace


def add_wavelength_annotations(fig: go.Figure, wavelengths: np.ndarray = None) -> go.Figure:
    """
    添加波长标注到极坐标图
    
    Args:
        fig: Plotly Figure对象
        wavelengths: 波长数组
    
    Returns:
        更新后的Figure
    """
    # 标注关键波长
    key_wavelengths = [350, 500, 700, 850, 1000, 1075]
    
    for wl in key_wavelengths:
        angle = (wl - 350) / (1075 - 350) * 360
        fig.add_annotation(
            x=angle,
            y=1.15,
            text=f"{wl}nm",
            showarrow=False,
            font=dict(size=10, color='#9a9490'),
            textangle=angle if angle <= 180 else angle - 180,
            xref="paper",
            yref="paper"
        )
    
    return fig


def create_fingerprint_layout(
    title: str = "光谱指纹图",
    height: int = 600
) -> dict:
    """
    创建光谱指纹图的布局配置
    
    Args:
        title: 图表标题
        height: 图表高度
    
    Returns:
        Layout字典
    """
    layout = dict(
        title=dict(
            text=title,
            font=dict(color='#2d2a26', size=18)
        ),
        polar=dict(
            domain=dict(x=[0.1, 0.9], y=[0.1, 0.9]),
            angularaxis=dict(
                tickfont=dict(size=10, color='#9a9490'),
                rotation=90,
                direction='counterclockwise',
                tickvals=[0, 60, 120, 180, 240, 300],
                ticktext=['350nm', '476nm', '603nm', '729nm', '855nm', '1075nm']
            ),
            radialaxis=dict(
                tickfont=dict(size=9, color='#9a9490'),
                showticklabels=False,
                ticks='',
                range=[0, 1.2],
                gridcolor='#e8e4df'
            ),
            bgcolor='rgba(0,0,0,0)'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2d2a26'),
        height=height,
        margin=dict(l=60, r=60, t=80, b=60),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.05,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color='#9a9490')
        ),
        hovermode='closest'
    )
    
    return layout


def generate_fingerprint_colors(n: int) -> list:
    """
    生成大地色系的颜色序列
    
    Args:
        n: 需要的颜色数量
    
    Returns:
        颜色列表
    """
    # 大地色调配色
    earth_colors = [
        '#c87941',  # 赤铜
        '#6b8f71',  # 鼠尾草绿
        '#d4a855',  # 柔金
        '#c45c4a',  # 珊瑚红
        '#8b7355',  # 驼色
        '#9a9490',  # 暖灰
        '#7a9e7e',  # 苔藓绿
        '#c9a86c',  # 沙金
        '#b87373',  # 玫瑰赤
        '#8fbc8f'   # 暗海绿
    ]
    
    colors = []
    for i in range(n):
        colors.append(earth_colors[i % len(earth_colors)])
    
    return colors


def compute_fingerprint_similarity(fingerprint1: np.ndarray, fingerprint2: np.ndarray) -> float:
    """
    计算两个光谱指纹的相似度（余弦相似度）
    
    Args:
        fingerprint1: 光谱向量1
        fingerprint2: 光谱向量2
    
    Returns:
        相似度得分 [0, 1]，越高越相似
    """
    # 归一化
    f1 = fingerprint1 - fingerprint1.mean()
    f2 = fingerprint2 - fingerprint2.mean()
    
    # 余弦相似度
    dot_product = np.dot(f1, f2)
    norm1 = np.linalg.norm(f1)
    norm2 = np.linalg.norm(f2)
    
    if norm1 == 0 or norm2 == 0:
        return 0
    
    similarity = dot_product / (norm1 * norm2)
    
    # 转换到 [0, 1] 范围
    return (similarity + 1) / 2


def extract_fingerprint_features(
    spectrum: np.ndarray,
    wavelengths: np.ndarray = None
) -> dict:
    """
    从光谱指纹中提取特征
    
    Args:
        spectrum: 光谱向量
        wavelengths: 波长数组
    
    Returns:
        特征字典
    """
    n = len(spectrum)
    
    # 划分区域
    vis_end = int(n * (700 - 350) / (1075 - 350))
    nir_start = vis_end
    
    vis = spectrum[:vis_end]
    nir = spectrum[nir_start:]
    
    features = {
        'mean': float(np.mean(spectrum)),
        'std': float(np.std(spectrum)),
        'min': float(np.min(spectrum)),
        'max': float(np.max(spectrum)),
        'vis_mean': float(np.mean(vis)),
        'nir_mean': float(np.mean(nir)),
        'vis_nir_ratio': float(np.mean(vis) / (np.mean(nir) + 1e-10)),
        'spectral_slope': float((spectrum[-1] - spectrum[0]) / n),
    }
    
    # 找到主峰和主谷
    peaks_idx = np.where(np.diff(np.sign(np.diff(spectrum))) < 0)[0] + 1
    valleys_idx = np.where(np.diff(np.sign(np.diff(spectrum))) > 0)[0] + 1
    
    if len(peaks_idx) > 0:
        main_peak_idx = peaks_idx[np.argmax(spectrum[peaks_idx])]
        if wavelengths is not None:
            features['main_peak_wavelength'] = float(wavelengths[main_peak_idx])
        features['main_peak_value'] = float(spectrum[main_peak_idx])
    
    if len(valleys_idx) > 0:
        main_valley_idx = valleys_idx[np.argmin(spectrum[valleys_idx])]
        if wavelengths is not None:
            features['main_valley_wavelength'] = float(wavelengths[main_valley_idx])
        features['main_valley_value'] = float(spectrum[main_valley_idx])
    
    return features
