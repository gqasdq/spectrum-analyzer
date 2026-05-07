# -*- coding: utf-8 -*-
"""
数据查询页面 - AI智能问答

适配大地色调深色主题
"""

import streamlit as st
import pandas as pd
import numpy as np
import re

from src.components import badge, divider


def query_data_for_ai(question: str, df: pd.DataFrame, vectors: np.ndarray, 
                      sample_ids: np.ndarray, faiss_index) -> str:
    """根据用户问题查询数据，返回文本上下文给AI"""
    
    # 相似检索
    if '相似' in question or '找' in question or '对比' in question:
        ids = re.findall(r'[A-Za-z]{1,3}_\d{1,3}', question.upper())
        if ids:
            matches = [s for s in sample_ids if s.upper() == ids[0].upper()]
            if matches:
                idx = np.where(sample_ids == matches[0])[0][0]
                query = vectors[idx:idx+1]
                distances, indices = faiss_index.search(query, 4)
                has_ec = 'soilEc_mScm' in df.columns
                has_area = 'studyArea' in df.columns
                context = f"查询样本: {matches[0]}\n"
                if has_ec:
                    context += f"查询样本含盐量: {df.iloc[idx]['soilEc_mScm']} mS/cm\n"
                if has_area:
                    context += f"查询样本地区: {df.iloc[idx]['studyArea']}\n"
                context += "相似样本:\n"
                for i in range(1, len(indices[0])):
                    midx = indices[0][i]
                    line = f"  - {sample_ids[midx]}: 距离={float(distances[0][i]):.6f}"
                    if has_ec:
                        line += f", 含盐量={df.iloc[midx]['soilEc_mScm']}mS/cm"
                    if has_area:
                        line += f", 地区={df.iloc[midx]['studyArea']}"
                    context += line + "\n"
                return context
    
    # 含盐量查询
    if '含盐量' in question or '盐' in question or 'ec' in question.lower() or '电导率' in question:
        if 'soilEc_mScm' not in df.columns:
            return "当前数据未包含含盐量(soilEc_mScm)列，无法进行含盐量相关查询。"
        if '大于' in question or '超过' in question or '>' in question:
            nums = re.findall(r'[\d.]+', question)
            if nums:
                threshold = float(nums[0])
                filtered = df[df['soilEc_mScm'] > threshold]
                return f"含盐量>{threshold}的样本: {len(filtered)}个（共{len(df)}条）\n{filtered[['id','studyArea','soilEc_mScm']].head(10).to_string()}"
        return f"含盐量统计: 平均={df['soilEc_mScm'].mean():.2f}, 最大={df['soilEc_mScm'].max():.2f}, 最小={df['soilEc_mScm'].min():.2f}"
    
    # 地区查询
    if '地区' in question or '区域' in question or '哪里' in question:
        if 'studyArea' not in df.columns:
            return "当前数据未包含地区(studyArea)列，无法进行地区相关查询。"
        if 'soilEc_mScm' in df.columns:
            return f"地区分布:\n{df['studyArea'].value_counts().to_string()}\n各地区含盐量均值:\n{df.groupby('studyArea')['soilEc_mScm'].mean().to_string()}"
        return f"地区分布:\n{df['studyArea'].value_counts().to_string()}"
    
    # 样本分析
    if '分析' in question or '报告' in question:
        ids = re.findall(r'[A-Za-z]{1,3}_\d{1,3}', question.upper())
        if ids:
            matches = [s for s in sample_ids if s.upper() == ids[0].upper()]
            if matches:
                idx = np.where(sample_ids == matches[0])[0][0]
                row = df.iloc[idx]
                info = f"样本分析数据:\nID: {row['id']}\n"
                if 'studyArea' in df.columns:
                    info += f"地区: {row['studyArea']}\n"
                if 'admin' in df.columns:
                    info += f"行政区: {row['admin']}\n"
                if 'soilEc_mScm' in df.columns:
                    info += f"含盐量: {row['soilEc_mScm']} mS/cm\n"
                info += f"光谱向量维度: {vectors.shape[1]}\n光谱均值: {vectors[idx].mean():.6f}\n光谱标准差: {vectors[idx].std():.6f}"
                return info
    
    # 默认返回基础信息
    return f"数据基础信息: 共{len(df)}条样本\n列: {df.columns.tolist()}\n统计:\n{df.describe().to_string()}"


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染数据查询页面"""
    
    st.title("数据查询")
    st.markdown("基于关键词匹配提取本地数据，AI辅助生成解释性回答")
    st.caption("本功能基于关键词规则提取数据，结合LLM生成解释性回答，非语义级结构化查询")
    
    # 能力提示
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'{badge("数据查询", "copper")} {badge("含盐量、相似样本、地区分布", "warm")}',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f'{badge("专业知识", "sage")} {badge("光谱原理、盐渍化分级、预测模型", "warm")}',
            unsafe_allow_html=True
        )
    
    divider()
    
    if client is None:
        st.error("未检测到API Key，请设置环境变量 DASHSCOPE_API_KEY")
        return
    
    # 初始化消息历史
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # 输入框
    if prompt := st.chat_input("输入问题，如：含盐量大于4的样本有哪些？"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            # 查询数据
            data_context = query_data_for_ai(prompt, df, vectors, sample_ids, faiss_index)
            
            # 查询知识库
            from src.rag_engine import search_knowledge, format_results_for_context
            with st.spinner("检索专业知识..."):
                knowledge_results = search_knowledge(prompt, top_k=3)
            
            knowledge_context = format_results_for_context(knowledge_results)
            
            # 使用AI服务
            from src.ai_service import query_with_rag
            answer = st.write_stream(
                query_with_rag(prompt, data_context, knowledge_results)
            )
            
            st.session_state.messages.append({"role": "assistant", "content": answer})
    
    divider()
    
    # 清空对话按钮
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        st.button(
            "清空对话", 
            use_container_width=True, 
            type="secondary",
            on_click=lambda: st.session_state.update(messages=[])
        )
    with col3:
        st.markdown(badge("支持自然语言提问", "warm"), unsafe_allow_html=True)
