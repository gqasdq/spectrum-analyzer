# -*- coding: utf-8 -*-
"""
相似检索页面 - 光谱相似样本检索

适配大地色调深色主题
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.components import card, badge, divider
from config import PREPROCESSING_METHODS


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染相似检索页面"""
    
    # 如果未传入波长数组，从数据中推断
    if wavelengths is None:
        wavelengths = np.linspace(350, 1075, vectors.shape[1])
    
    st.title("相似检索")
    st.markdown("基于光谱特征向量查找相似的土壤样本")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        
        selected_id = st.selectbox("选择查询样本", sample_ids)
        top_k = st.slider("返回相似样本数", 1, 10, 3)
        
        idx = np.where(sample_ids == selected_id)[0][0]
        sample_info = df.iloc[idx]
        
        st.markdown("**当前样本**")
        st.markdown(f"ID: `{sample_info['id']}`")
        
        # 可选列防护：studyArea
        if 'studyArea' in df.columns:
            study_area = sample_info['studyArea']
            st.markdown(f"地区: {study_area if pd.notna(study_area) else '—'}")
        else:
            st.markdown("地区: —")
        
        # 可选列防护：soilEc_mScm
        if 'soilEc_mScm' in df.columns:
            ec_val = sample_info['soilEc_mScm']
            if pd.notna(ec_val):
                st.markdown(f"含盐量: **{ec_val:.2f}** mS/cm")
            else:
                st.markdown("含盐量: — mS/cm")
        else:
            st.markdown("含盐量: — mS/cm")
        
        st.markdown("---")
        st.markdown('</div>', unsafe_allow_html=True)
        
        if st.button("检索", use_container_width=True, type="primary"):
            query = vectors[idx:idx+1]
            distances, indices = faiss_index.search(query, top_k + 1)
            
            results = []
            for i in range(1, len(indices[0])):
                match_idx = indices[0][i]
                
                # 构建结果行
                result_row = {
                    "样本ID": sample_ids[match_idx],
                    "距离": round(float(distances[0][i]), 6)
                }
                
                # 可选列防护：soilEc_mScm
                if 'soilEc_mScm' in df.columns:
                    ec_val = df.iloc[match_idx]['soilEc_mScm']
                    result_row["含盐量(mS/cm)"] = float(ec_val) if pd.notna(ec_val) else None
                else:
                    result_row["含盐量(mS/cm)"] = None
                
                # 可选列防护：studyArea
                if 'studyArea' in df.columns:
                    area_val = df.iloc[match_idx]['studyArea']
                    result_row["地区"] = area_val if pd.notna(area_val) else "—"
                else:
                    result_row["地区"] = "—"
                
                results.append(result_row)
            
            st.session_state.sim_results = pd.DataFrame(results)
    
    with col2:
        if "sim_results" in st.session_state:
            st.markdown(card(""), unsafe_allow_html=True)
            st.markdown("**检索结果**")
            st.dataframe(st.session_state.sim_results, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown(card("", "margin-top: 16px;"), unsafe_allow_html=True)
            
            # 绘制光谱对比图（使用传入的wavelengths）
            
            fig = go.Figure()
            
            # 查询样本
            fig.add_trace(go.Scatter(
                x=wavelengths,
                y=vectors[idx],
                mode='lines',
                name=f"{selected_id}(查询)",
                line=dict(color='#c87941', width=3)
            ))
            
            # 相似样本
            colors = ['#6b8f71', '#d4a855', '#c45c4a', '#8b7355', '#9a9490']
            for i, (_, row) in enumerate(st.session_state.sim_results.iterrows()):
                sim_id = row['样本ID']
                sim_idx = np.where(sample_ids == sim_id)[0][0]
                fig.add_trace(go.Scatter(
                    x=wavelengths,
                    y=vectors[sim_idx],
                    mode='lines',
                    name=f"{sim_id}(相似{i+1})",
                    line=dict(color=colors[i % len(colors)], width=2, dash='dash')
                ))
            
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=400,
                margin=dict(l=50, r=20, t=40, b=50),
                xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                yaxis=dict(title="反射率", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("选择样本后点击检索按钮")
