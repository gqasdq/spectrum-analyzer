# -*- coding: utf-8 -*-
"""
光谱可视化页面 - 交互式光谱探索

核心变化：
- 使用plotly替代matplotlib，支持缩放、悬停、选择
- 自动峰值检测与标注
- 波段重要性热力图
- 含盐量分组的平均光谱对比
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.signal import find_peaks

from src.components import card, badge, divider, empty_state


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染光谱可视化页面"""
    
    # 如果未传入波长数组，从数据中推断
    if wavelengths is None:
        wavelengths = np.linspace(350, 1075, vectors.shape[1])
    
    st.title("光谱可视化")
    st.markdown("交互式光谱探索 — 缩放、悬停、选择，深入理解光谱特征")
    
    # ========== 样本选择 ==========
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        selected_ids = st.multiselect(
            "选择样本（最多5个）", 
            sample_ids.tolist(), 
            default=[sample_ids[0]] if len(sample_ids) > 0 else [],
            max_selections=5
        )
    
    with col2:
        preprocessing = st.selectbox(
            "预处理方法",
            ["原始光谱", "SNV", "MSC", "一阶导数", "二阶导数", "SG平滑", "归一化", "去趋势"]
        )
    
    with col3:
        show_annotations = st.checkbox("显示峰值标注", value=True)
    
    if not selected_ids:
        empty_state("光谱", "请选择样本", "从上方列表选择要分析的光谱曲线")
        return
    
    # 应用预处理
    from src.preprocessing import apply_preprocessing
    
    if preprocessing != "原始光谱":
        plot_vectors = apply_preprocessing(vectors.copy(), preprocessing)
    else:
        plot_vectors = vectors
    
    # ========== 交互式光谱曲线图 ==========
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**光谱曲线**")
    
    fig = go.Figure()
    colors = ['#c87941', '#6b8f71', '#d4a855', '#c45c4a', '#8b7355']
    
    for i, sid in enumerate(selected_ids):
        idx = np.where(sample_ids == sid)[0][0]
        row = df.iloc[idx]
        
        # 可选列防护：soilEc_mScm
        if 'soilEc_mScm' in df.columns:
            ec_val = row.get('soilEc_mScm', None)
            if pd.notna(ec_val):
                legend_name = f"{sid} ({ec_val:.1f} mS/cm)"
            else:
                legend_name = f"{sid}"
        else:
            legend_name = f"{sid}"
        
        fig.add_trace(go.Scatter(
            x=wavelengths,
            y=plot_vectors[idx],
            mode='lines',
            name=legend_name,
            line=dict(color=colors[i % len(colors)], width=2),
            hovertemplate=f"<b>{sid}</b><br>波长: %{{x:.1f}} nm<br>反射率: %{{y:.4f}}<extra></extra>"
        ))
        
        # 峰值检测与标注
        if show_annotations:
            spectrum = plot_vectors[idx]
            peaks, properties = find_peaks(spectrum, prominence=0.02)
            
            if len(peaks) > 0:
                peak_wavelengths = wavelengths[peaks]
                peak_values = spectrum[peaks]
                
                for pw, pv in zip(peak_wavelengths[:3], peak_values[:3]):  # 最多标注3个峰
                    fig.add_annotation(
                        x=pw, y=pv,
                        text=f"{pw:.0f}nm",
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1,
                        arrowwidth=1,
                        arrowcolor=colors[i % len(colors)],
                        ax=20, ay=-30,
                        font=dict(size=10, color=colors[i % len(colors)]),
                        bgcolor="rgba(30,28,26,0.8)"
                    )
    
    # 添加波段分界线
    fig.add_vline(x=500, line_dash="dot", line_color="#9a9490", opacity=0.5)
    fig.add_vline(x=700, line_dash="dot", line_color="#9a9490", opacity=0.5)
    fig.add_vline(x=1000, line_dash="dot", line_color="#9a9490", opacity=0.5)
    
    # 添加波段注释
    fig.add_annotation(x=425, y=fig.layout.yaxis.range[1] if fig.layout.yaxis.range else 0.6, 
                      text="可见光", showarrow=False, font=dict(size=11, color="#9a9490"))
    fig.add_annotation(x=850, y=fig.layout.yaxis.range[1] if fig.layout.yaxis.range else 0.6, 
                      text="近红外", showarrow=False, font=dict(size=11, color="#9a9490"))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2d2a26'),
        height=400,
        margin=dict(l=50, r=20, t=40, b=50),
        xaxis=dict(
            title="波长 (nm)",
            tickfont=dict(color='#9a9490'),
            gridcolor='#e8e4df',
            showline=True,
            linecolor='#e8e4df'
        ),
        yaxis=dict(
            title="反射率" if preprocessing == "原始光谱" else "预处理值",
            tickfont=dict(color='#9a9490'),
            gridcolor='#e8e4df',
            showline=True,
            linecolor='#e8e4df'
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color='#9a9490')
        ),
        hovermode='closest'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ========== 波段重要性热力图 ==========
    # 可选列防护：soilEc_mScm
    if 'soilEc_mScm' in df.columns:
        st.markdown(card("", "margin-top: 16px;"), unsafe_allow_html=True)
        st.markdown("**波段重要性热力图**")
        st.caption("计算每个波段与含盐量的Pearson相关系数，绝对值越大表示该波段对盐分预测越重要")
        
        # 计算相关系数
        correlations = []
        for i in range(vectors.shape[1]):
            corr = np.corrcoef(vectors[:, i], df['soilEc_mScm'].values)[0, 1]
            correlations.append(corr if not np.isnan(corr) else 0)
        
        correlations = np.array(correlations)
        
        # 创建热力图
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=[correlations],
            x=wavelengths,
            colorscale=[
                [0, '#6b8f71'],      # 负相关 - 绿色
                [0.5, '#faf8f5'],    # 无相关 - 深色
                [1, '#c87941']       # 正相关 - 赤铜
            ],
            zmid=0,
            showscale=True,
            colorbar=dict(
                title=dict(text="相关系数", side="right", font=dict(color='#9a9490')),
                tickfont=dict(color='#9a9490')
            ),
            hovertemplate="波长: %{x:.1f} nm<br>相关系数: %{z:.3f}<extra></extra>"
        ))
        
        fig_heatmap.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=150,
            margin=dict(l=50, r=20, t=20, b=40),
            xaxis=dict(
                title="波长 (nm)",
                tickfont=dict(color='#9a9490'),
                gridcolor='#e8e4df'
            ),
            yaxis=dict(showticklabels=False)
        )
        
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # 标注重要波段
        abs_corr = np.abs(correlations)
        top_indices = np.argsort(abs_corr)[-5:][::-1]
        important_bands = [(wavelengths[i], correlations[i], abs_corr[i]) for i in top_indices]
        
        st.markdown("**高相关波段 Top 5:**")
        band_data = [
            {'波长(nm)': round(w, 1), '相关系数': round(c, 3), '绝对值': round(a, 3)}
            for w, c, a in important_bands
        ]
        st.dataframe(pd.DataFrame(band_data), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("当前数据未包含含盐量(soilEc_mScm)列，无法计算波段重要性")
    
    # ========== 含盐量分组平均光谱对比 ==========
    # 可选列防护：soilEc_mScm
    if 'soilEc_mScm' in df.columns:
        st.markdown(card("", "margin-top: 16px;"), unsafe_allow_html=True)
        st.markdown("**含盐量分组平均光谱**")
        st.caption("按低/中/高盐分组展示各组的平均光谱曲线及标准差范围")
        
        # 定义盐分分组
        ec_values = df['soilEc_mScm'].values
        q33 = np.percentile(ec_values, 33)
        q66 = np.percentile(ec_values, 66)
        
        low_mask = ec_values <= q33
        mid_mask = (ec_values > q33) & (ec_values <= q66)
        high_mask = ec_values > q66
        
        # 计算各组平均光谱和标准差
        low_mean = plot_vectors[low_mask].mean(axis=0)
        low_std = plot_vectors[low_mask].std(axis=0)
        mid_mean = plot_vectors[mid_mask].mean(axis=0)
        mid_std = plot_vectors[mid_mask].std(axis=0)
        high_mean = plot_vectors[high_mask].mean(axis=0)
        high_std = plot_vectors[high_mask].std(axis=0)
        
        fig_group = go.Figure()
        
        # 低盐分组
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=low_mean,
            mode='lines',
            name=f'低盐 (≤{q33:.1f}) n={low_mask.sum()}',
            line=dict(color='#6b8f71', width=2),
            fill='none'
        ))
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=low_mean + low_std,
            mode='lines',
            line=dict(color='#6b8f71', width=0),
            showlegend=False,
            hovertemplate="波长: %{x:.1f} nm<br>上界: %{y:.4f}<extra></extra>"
        ))
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=low_mean - low_std,
            mode='lines',
            line=dict(color='#6b8f71', width=0),
            fill='tonexty',
            fillcolor='rgba(107,143,113,0.2)',
            showlegend=False,
            hovertemplate="波长: %{x:.1f} nm<br>下界: %{y:.4f}<extra></extra>"
        ))
        
        # 中盐分组
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=mid_mean,
            mode='lines',
            name=f'中盐 ({q33:.1f}~{q66:.1f}) n={mid_mask.sum()}',
            line=dict(color='#d4a855', width=2),
            fill='none'
        ))
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=mid_mean + mid_std,
            mode='lines',
            line=dict(color='#d4a855', width=0),
            showlegend=False,
            hovertemplate="波长: %{x:.1f} nm<br>上界: %{y:.4f}<extra></extra>"
        ))
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=mid_mean - mid_std,
            mode='lines',
            line=dict(color='#d4a855', width=0),
            fill='tonexty',
            fillcolor='rgba(212,168,85,0.2)',
            showlegend=False,
            hovertemplate="波长: %{x:.1f} nm<br>下界: %{y:.4f}<extra></extra>"
        ))
        
        # 高盐分组
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=high_mean,
            mode='lines',
            name=f'高盐 (>{q66:.1f}) n={high_mask.sum()}',
            line=dict(color='#c87941', width=2),
            fill='none'
        ))
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=high_mean + high_std,
            mode='lines',
            line=dict(color='#c87941', width=0),
            showlegend=False,
            hovertemplate="波长: %{x:.1f} nm<br>上界: %{y:.4f}<extra></extra>"
        ))
        fig_group.add_trace(go.Scatter(
            x=wavelengths, y=high_mean - high_std,
            mode='lines',
            line=dict(color='#c87941', width=0),
            fill='tonexty',
            fillcolor='rgba(200,121,65,0.2)',
            showlegend=False,
            hovertemplate="波长: %{x:.1f} nm<br>下界: %{y:.4f}<extra></extra>"
        ))
        
        fig_group.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2d2a26'),
            height=350,
            margin=dict(l=50, r=20, t=40, b=50),
            xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            yaxis=dict(title="反射率/预处理值", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_group, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("当前数据未包含含盐量(soilEc_mScm)列，无法进行分组分析")
