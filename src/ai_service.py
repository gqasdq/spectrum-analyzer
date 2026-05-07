# -*- coding: utf-8 -*-
"""
AI服务 - 通义千问API封装
"""

import streamlit as st
import os
from openai import OpenAI
from config import DASHSCOPE_API_KEY_ENV, DASHSCOPE_BASE_URL, DASHSCOPE_MODEL


@st.cache_resource
def get_ai_client() -> OpenAI | None:
    """
    获取通义千问API客户端
    
    Returns:
        OpenAI客户端或None（未配置API Key时）
    """
    api_key = os.getenv(DASHSCOPE_API_KEY_ENV)
    if not api_key:
        return None
    return OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)


def query_with_rag(question: str, data_context: str, knowledge_results: list) -> str:
    """
    使用RAG增强的AI查询
    
    Args:
        question: 用户问题
        data_context: 数据查询结果上下文
        knowledge_results: 知识库检索结果
    
    Returns:
        生成器，用于st.write_stream
    """
    client = get_ai_client()
    if client is None:
        yield "未检测到API Key，请设置环境变量 DASHSCOPE_API_KEY"
        return
    
    # 构建系统提示
    system_prompt = """你是"光谱智析"系统的助手，专门帮助用户分析土壤可见-近红外光谱数据。

你的能力：
1. 数据查询：查询本地光谱数据库中的样本信息、含盐量、相似样本等
2. 光谱分析：分析光谱特征、解释物理含义
3. 专业知识：解答土壤光谱学相关的专业问题

回答要求：
- 用中文回答，简洁专业，结构清晰
- 有数据支撑，不要编造数字
- 如果涉及专业知识，可以引用知识库中的内容
- 如果问题超出数据范围，使用知识库中的专业知识回答
- 适当给出分析建议"""
    
    # 构建完整上下文
    knowledge_context = _format_knowledge_context(knowledge_results)
    full_context = f"""用户问题: {question}

=== 本地数据查询结果 ===
{data_context}

=== 专业知识参考 ===
{knowledge_context}"""
    
    try:
        stream = client.chat.completions.create(
            model=DASHSCOPE_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_context}
            ],
            temperature=0.7,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        yield f"AI调用失败: {e}"


def _format_knowledge_context(knowledge_results: list) -> str:
    """
    格式化知识库检索结果
    
    Args:
        knowledge_results: 检索结果列表
    
    Returns:
        格式化的上下文文本
    """
    if not knowledge_results:
        return "【无可用专业知识】"
    
    parts = ["【相关专业知识】", "-" * 40]
    
    for i, result in enumerate(knowledge_results, 1):
        chunk = result.get('chunk', {})
        parts.append(f"\n参考{i}: {chunk.get('title', '未知')}")
        parts.append(f"分类: {chunk.get('category', '未分类')}")
        content = chunk.get('content', '')
        parts.append(content[:500] + "..." if len(content) > 500 else content)
        parts.append("-" * 40)
    
    return "\n".join(parts)


def generate_report(sample_data: dict, sim_samples: list, db_stats: dict) -> str:
    """
    生成分析报告
    
    Args:
        sample_data: 样本数据字典
        sim_samples: 相似样本列表
        db_stats: 数据库统计信息
    
    Returns:
        生成的报告文本（流式输出）
    """
    from datetime import datetime
    
    client = get_ai_client()
    if client is None:
        yield "未检测到API Key"
        return
    
    today = datetime.now().strftime("%Y年%m月%d日")
    
    # 构建报告提示
    report_prompt = f"""请为以下土壤光谱样本生成一份专业分析报告，包含：
1. 样本基本信息概述
2. 含盐量评估及盐渍化等级判定
3. 光谱特征分析
4. 相似样本对比分析
5. 综合评价与建议

重要：今天是{today}，请使用这个日期作为报告日期。

样本数据:
- ID: {sample_data.get('id', 'N/A')}
- 地区: {sample_data.get('studyArea', 'N/A')}
- 行政区: {sample_data.get('admin', 'N/A')}
- 含盐量(EC): {sample_data.get('soilEc_mScm', 0)} mS/cm
- 光谱维度: {sample_data.get('spectrum_dim', 'N/A')}
- 光谱均值: {sample_data.get('spectrum_mean', 0):.6f}
- 光谱标准差: {sample_data.get('spectrum_std', 0):.6f}

相似样本:
{chr(10).join(sim_samples)}

数据库整体统计:
- 总样本数: {db_stats.get('total_samples', 0)}
- 平均含盐量: {db_stats.get('ec_mean', 0):.2f} mS/cm"""
    
    try:
        stream = client.chat.completions.create(
            model=DASHSCOPE_MODEL,
            messages=[
                {"role": "system", "content": f"你是土壤光谱分析专家，请生成专业、结构清晰的分析报告。今天是{today}。使用Markdown格式，适当使用加粗和列表。"},
                {"role": "user", "content": report_prompt}
            ],
            temperature=0.7,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        yield f"报告生成失败: {e}"


def analyze_prediction(prediction_data: dict) -> str:
    """
    预测结果AI分析
    
    Args:
        prediction_data: 预测数据字典
    
    Returns:
        AI分析文本
    """
    client = get_ai_client()
    if client is None:
        return "未检测到API Key"
    
    prompt = f"""请分析以下土壤光谱预测结果：

样本信息：
- 样本ID: {prediction_data.get('sample_id', 'N/A')}
- 地区: {prediction_data.get('studyArea', 'N/A')}

预测结果：
- 使用模型: {prediction_data.get('model', 'N/A')}
- 预测含盐量: {prediction_data.get('prediction', 0):.2f} mS/cm
- 真实含盐量: {prediction_data.get('true_value', 0):.2f} mS/cm
- 预测误差: {prediction_data.get('error', 0):.2f} mS/cm
- 盐渍化等级: {prediction_data.get('level', 'N/A')}

请给出简要的分析解读和建议。"""
    
    try:
        response = client.chat.completions.create(
            model=DASHSCOPE_MODEL,
            messages=[
                {"role": "system", "content": "你是土壤光谱分析专家，请简洁分析预测结果。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=200
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"AI分析失败: {e}"
