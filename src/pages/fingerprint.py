# -*- coding: utf-8 -*-
"""
光谱指纹页面 - 环形光谱可视化

杀手级功能：
- 极坐标光谱指纹图
- 多样本叠加对比
- 预处理方法指纹对比
- 指纹相似度分析
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.components import card, badge, divider, empty_state
from src.spectral_fingerprint import (
    create_spectral_fingerprint,
    create_fingerprint_heatmap,
    create_fingerprint_layout,
    add_wavelength_annotations,
    generate_fingerprint_colors,
    extract_fingerprint_features
)
from src.preprocessing import PREPROCESSING_METHODS, apply_preprocessing


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染光谱指纹页面"""
    
    # 如果未传入波长数组，从数据中推断
    if wavelengths is None:
        wavelengths = np.linspace(350, 1075, vectors.shape[1])
    
    st.title("光谱指纹")
    st.markdown("极坐标光谱映射与对比分析")
    
    # ========== 样本选择 ==========
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        selected_ids = st.multiselect(
            "选择样本（生成指纹）",
            sample_ids.tolist(),
            default=[sample_ids[0]] if len(sample_ids) > 0 else [],
            max_selections=6
        )
    
    with col2:
        view_mode = st.selectbox(
            "视图模式",
            ["样本对比", "预处理对比", "单一样本"]
        )
    
    with col3:
        show_annotations = st.checkbox("显示波长标注", value=True)
    
    if not selected_ids:
        empty_state("指纹", "请选择样本", "选择样本后将生成光谱指纹图")
        return
    
    # ========== 主指纹图 ==========
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**光谱指纹图**")
    st.caption("外圈=1075nm（近红外），内圈=350nm（紫外），半径=反射率强度")
    
    fig = go.Figure()
    colors = generate_fingerprint_colors(len(selected_ids))
    
    if view_mode == "样本对比":
        for i, sid in enumerate(selected_ids):
            idx = np.where(sample_ids == sid)[0][0]
            spectrum = vectors[idx]
            
            ec_val = df.iloc[idx].get('soilEc_mScm', None)
            if ec_val is not None:
                ec_str = f"(EC={ec_val:.1f})"
            else:
                ec_str = ""
            trace = create_spectral_fingerprint(
                spectrum,
                wavelengths,
                name=f"{sid} {ec_str}",
                color=colors[i % len(colors)],
                show_trace=True
            )
            fig.add_trace(trace)
    
    elif view_mode == "预处理对比":
        preprocessing_methods = ["原始光谱", "SNV", "MSC", "一阶导数"]
        
        idx = np.where(sample_ids == selected_ids[0])[0][0]
        spectrum = vectors[idx]
        
        for i, method in enumerate(preprocessing_methods):
            if method == "原始光谱":
                processed = spectrum
            else:
                processed = apply_preprocessing(
                    spectrum.reshape(1, -1),
                    method
                )[0]
            
            trace = create_spectral_fingerprint(
                processed,
                wavelengths,
                name=method,
                color=colors[i % len(colors)],
                show_trace=True
            )
            fig.add_trace(trace)
    
    else:
        idx = np.where(sample_ids == selected_ids[0])[0][0]
        spectrum = vectors[idx]
        
        heatmap_trace = create_fingerprint_heatmap(
            spectrum,
            wavelengths,
            name="光谱范围"
        )
        fig.add_trace(heatmap_trace)
        
        ec_val = df.iloc[idx].get('soilEc_mScm', None)
        if ec_val is not None:
            ec_str = f"(EC={ec_val:.1f})"
        else:
            ec_str = ""
        trace = create_spectral_fingerprint(
            spectrum,
            wavelengths,
            name=f"{selected_ids[0]} {ec_str}",
            color='#c87941',
            show_trace=True
        )
        fig.add_trace(trace)
    
    layout = create_fingerprint_layout(height=600)
    fig.update_layout(**layout)
    
    if show_annotations:
        fig = add_wavelength_annotations(fig, wavelengths)
    
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ========== 读取指南 ==========
    with st.expander("如何读懂光谱指纹图", expanded=False):
        st.markdown("""
        **指纹图的构成：**
        - **角度**：对应波长位置。0°=350nm（紫外），180°=712nm（可见光红端），360°=1075nm（近红外）
        - **半径**：对应反射率大小。半径越大，该波长处反射率越高
        - **形状**：指纹轮廓的凸凹反映光谱的峰谷特征
        
        **如何判断相似性：**
        - 两个指纹形状越接近，说明光谱特征越相似
        - 相似样本通常来自相同地区、相同盐渍化等级
        - 指纹的"花瓣"突出处对应光谱吸收峰位置
        
        **预处理对比的意义：**
        - SNV/MSC使指纹更紧凑（消除散射差异）
        - 一阶导数突出峰谷变化（指纹锯齿更明显）
        - 选择合适的预处理可以增强不同类别样本的指纹差异
        """)
    
    divider()
    
    # ========== 指纹特征提取 ==========
    st.markdown("### 指纹特征分析")
    
    for sid in selected_ids[:3]:
        idx = np.where(sample_ids == sid)[0][0]
        spectrum = vectors[idx]
        
        features = extract_fingerprint_features(spectrum, wavelengths)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            peak_wl = features.get('main_peak_wavelength', None)
            st.metric(f"{sid} — 主峰位置", f"{peak_wl:.0f} nm" if peak_wl else "—")
        with col2:
            valley_wl = features.get('main_valley_wavelength', None)
            st.metric("主谷位置", f"{valley_wl:.0f} nm" if valley_wl else "—")
        with col3:
            dynamic_range = features.get('max', 0) - features.get('min', 0)
            st.metric("光谱动态范围", f"{dynamic_range:.4f}")
    
    # ========== 指纹相似度矩阵 ==========
    if len(selected_ids) >= 2:
        divider()
        st.markdown("### 指纹相似度矩阵")
        st.caption("基于余弦相似度衡量指纹间的形态接近程度（1.0=完全相同）")
        
        # 计算选中样本的指纹相似度矩阵
        selected_indices = [np.where(sample_ids == sid)[0][0] for sid in selected_ids]
        sim_ids = selected_ids
        n = len(selected_indices)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                # 余弦相似度
                v1 = vectors[selected_indices[i]]
                v2 = vectors[selected_indices[j]]
                dot = np.dot(v1, v2)
                norm1 = np.linalg.norm(v1)
                norm2 = np.linalg.norm(v2)
                if norm1 > 0 and norm2 > 0:
                    sim_matrix[i][j] = dot / (norm1 * norm2)
                else:
                    sim_matrix[i][j] = 0
        
        fig_sim = go.Figure(data=go.Heatmap(
            z=sim_matrix,
            x=[str(s) for s in sim_ids],
            y=[str(s) for s in sim_ids],
            colorscale=[
                [0, '#f3f0ec'],
                [0.5, '#d4a855'],
                [1, '#c87941']
            ],
            zmin=0.5,
            zmax=1.0,
            showscale=True,
            colorbar=dict(
                title=dict(text="相似度", side="right", font=dict(color='#9a9490')),
                tickfont=dict(color='#9a9490')
            ),
            hovertemplate="样本A: %{x}<br>样本B: %{y}<br>相似度: %{z:.4f}<extra></extra>"
        ))
        
        fig_sim.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2d2a26'),
            height=350,
            margin=dict(l=80, r=20, t=20, b=80),
            xaxis=dict(tickfont=dict(color='#9a9490'), tickangle=45),
            yaxis=dict(tickfont=dict(color='#9a9490'))
        )
        
        for i in range(len(sim_ids)):
            for j in range(len(sim_ids)):
                fig_sim.add_annotation(
                    x=str(sim_ids[j]),
                    y=str(sim_ids[i]),
                    text=f"{sim_matrix[i][j]:.3f}",
                    showarrow=False,
                    font=dict(size=11, color='#2d2a26' if sim_matrix[i][j] > 0.8 else '#9a9490')
                )
        
        st.plotly_chart(fig_sim, use_container_width=True)
    
    # ========== 常规光谱对照 ==========
    divider()
    st.markdown("### 对应光谱曲线")
    st.caption("指纹图对应的线性光谱表示，便于与传统视图对照")
    
    fig_line = go.Figure()
    
    for i, sid in enumerate(selected_ids[:3]):
        idx = np.where(sample_ids == sid)[0][0]
        ec_val = df.iloc[idx].get('soilEc_mScm', None)
        if ec_val is not None:
            label = f"{sid} (EC={ec_val:.1f})"
        else:
            label = f"{sid}"
        
        fig_line.add_trace(go.Scatter(
            x=wavelengths,
            y=vectors[idx],
            mode='lines',
            name=label,
            line=dict(color=colors[i % len(colors)], width=1.5)
        ))
    
    fig_line.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2d2a26'),
        height=300,
        xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
        yaxis=dict(title="反射率", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode='x unified'
    )
    
    st.plotly_chart(fig_line, use_container_width=True)
