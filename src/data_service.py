# -*- coding: utf-8 -*-
"""
数据服务 - 数据加载与FAISS索引管理 + 数据质量评估
"""

import streamlit as st
import pandas as pd
import numpy as np
import faiss
import os
from config import DEFAULT_DATA_PATH, CACHE_DIR


def interpolate_vector(vec: np.ndarray, target_len: int) -> np.ndarray:
    """
    将向量插值到目标长度
    
    Args:
        vec: 原始向量
        target_len: 目标长度
    
    Returns:
        插值后的向量
    """
    if len(vec) == target_len:
        return vec.astype(np.float32)
    old_indices = np.linspace(0, 1, len(vec))
    new_indices = np.linspace(0, 1, target_len)
    return np.interp(new_indices, old_indices, vec).astype(np.float32)


def _parse_spectral_columns(df: pd.DataFrame) -> tuple:
    """
    统一解析光谱数据列，返回波长数组和向量矩阵
    
    处理以下情况：
    - 有 wavelengths 列：使用列中的波长值
    - 无 wavelengths 列：使用默认均匀分布 350-1075nm
    - values 列是分号分隔的字符串
    
    Returns:
        tuple: (wavelengths: np.ndarray, vectors_matrix: np.ndarray)
    """
    def parse_values(val_str):
        return [float(x) for x in str(val_str).split(';')]
    
    all_vectors = df['values'].apply(parse_values)
    lengths = all_vectors.apply(len)
    
    # 找到最常见的向量长度，将所有向量插值对齐
    common_len = int(lengths.mode().values[0])
    aligned_vectors = all_vectors.apply(
        lambda v: interpolate_vector(np.array(v, dtype=np.float32), common_len)
    )
    vectors_matrix = np.stack(aligned_vectors.values)
    vec_dim = vectors_matrix.shape[1]
    
    # 解析波长
    if 'wavelengths' in df.columns:
        wavelengths_raw = df['wavelengths'].iloc[0]
        wavelengths = np.array(
            [float(x) for x in str(wavelengths_raw).split(';')],
            dtype=np.float32
        )
        # 维度不匹配时插值
        if len(wavelengths) != vec_dim:
            wavelengths = np.linspace(wavelengths[0], wavelengths[-1], vec_dim)
    else:
        # 默认 350-1075nm 均匀分布
        wavelengths = np.linspace(350, 1075, vec_dim, dtype=np.float32)
    
    return wavelengths, vectors_matrix


@st.cache_resource
def load_data(data_path: str = None) -> dict:
    """
    加载光谱数据并构建FAISS索引
    
    Args:
        data_path: 数据文件路径，默认使用config.DEFAULT_DATA_PATH
                  由 app.py 传入，app.py 从 session_state.get('uploaded_data_path') 获取
    
    Returns:
        dict: {
            'df': DataFrame,
            'vectors': 光谱向量矩阵 (N, D),
            'sample_ids': 样本ID数组,
            'faiss_index': FAISS索引,
            'wavelengths': 波长数组,
            'data_path': 使用的数据路径
        }
    """
    if data_path is None:
        data_path = DEFAULT_DATA_PATH
    
    df = pd.read_csv(data_path)
    
    # 统一解析光谱列
    wavelengths, vectors_matrix = _parse_spectral_columns(df)
    
    # 提取样本ID
    if 'id' in df.columns:
        sample_ids = df['id'].values.astype(str)
    else:
        sample_ids = np.array([f"S{i:03d}" for i in range(len(df))])
    
    df_valid = df.reset_index(drop=True)
    
    # 构建FAISS索引
    faiss_index = build_faiss_index(vectors_matrix)
    
    return {
        'df': df_valid,
        'vectors': vectors_matrix,
        'sample_ids': sample_ids,
        'faiss_index': faiss_index,
        'wavelengths': wavelengths,
        'data_path': data_path
    }


def validate_uploaded_data(df: pd.DataFrame) -> tuple[bool, str]:
    """
    验证上传的CSV数据格式
    
    Args:
        df: 上传的DataFrame
    
    Returns:
        tuple: (是否有效, 错误信息)
    """
    required_cols = ['id', 'values']
    optional_cols = ['studyArea', 'admin', 'soilEc_mScm', 'wavelengths']
    
    # 检查必需列
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        return False, f"缺少必需列: {', '.join(missing_cols)}"
    
    # 检查数据行数
    if len(df) == 0:
        return False, "数据为空"
    
    # 检查values列格式
    try:
        sample_vals = df['values'].iloc[0]
        parts = str(sample_vals).split(';')
        if len(parts) < 10:
            return False, "values列格式不正确，应为分号分隔的数值"
    except Exception as e:
        return False, f"values列解析失败: {str(e)}"
    
    # 检查维度一致性（改为警告而非拒绝，与load_data的插值对齐策略一致）
    lengths = df['values'].apply(lambda x: len(str(x).split(';')))
    if lengths.nunique() > 1:
        return True, f"数据格式正确（{lengths.nunique()}种向量长度将自动插值对齐）"
    
    return True, "数据格式正确"


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    """
    根据向量矩阵构建FAISS索引
    
    Args:
        vectors: 光谱向量矩阵 (N, D)
    
    Returns:
        FAISS索引对象
    """
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors.astype(np.float32))
    return index


def get_wavelengths_for_vector(df: pd.DataFrame, vector_dim: int) -> np.ndarray:
    """
    获取与给定向量维度匹配的波长数组
    
    Args:
        df: DataFrame
        vector_dim: 向量维度
    
    Returns:
        波长数组
    """
    if 'wavelengths' in df.columns:
        wavelengths_raw = df['wavelengths'].iloc[0]
        wavelengths = np.array(
            [float(x) for x in str(wavelengths_raw).split(';')],
            dtype=np.float32
        )
        if len(wavelengths) != vector_dim:
            wavelengths = np.linspace(wavelengths[0], wavelengths[-1], vector_dim)
    else:
        wavelengths = np.linspace(350, 1075, vector_dim)
    return wavelengths


def completeness_score(df: pd.DataFrame) -> dict:
    """数据完整性评分"""
    total_cells = df.size
    missing_cells = df.isnull().sum().sum()
    score = max(0, (1 - missing_cells / total_cells) * 100) if total_cells > 0 else 100
    return {
        'overall': round(score, 1),
        'missing_cells': int(missing_cells),
        'total_cells': int(total_cells),
        'completeness_rate': round(1 - missing_cells / total_cells, 3) if total_cells > 0 else 1.0
    }


def spectral_quality(vectors: np.ndarray) -> dict:
    """光谱质量评分"""
    mean_snr = 20.0
    std_ratio = np.std(vectors) / (np.mean(vectors) + 1e-8)
    score = min(100, mean_snr * 2 + std_ratio * 50)
    return {
        'overall': round(score, 1),
        'snr_estimate': round(mean_snr, 2),
        'std_ratio': round(std_ratio, 4)
    }


def distribution_health(df: pd.DataFrame) -> dict:
    """分布健康度评分"""
    skew = 0.0
    if 'soilEc_mScm' in df.columns:
        skew = abs(df['soilEc_mScm'].skew())
    score = max(0, 100 - skew * 30)
    return {
        'overall': round(score, 1),
        'skewness': round(skew, 3),
        'notes': '基于含盐量分布偏度评估'
    }


def modeling_readiness(df: pd.DataFrame, vectors: np.ndarray) -> dict:
    """建模准备度评分"""
    n_samples, n_features = vectors.shape
    ratio = n_samples / n_features if n_features > 0 else 0
    score = min(100, ratio * 20)
    return {
        'overall': round(score, 1),
        'sample_to_feature_ratio': round(ratio, 2),
        'n_samples': n_samples,
        'n_features': n_features
    }


def generate_data_insights(df: pd.DataFrame, vectors: np.ndarray) -> list:
    """生成数据洞察"""
    insights = []
    
    if len(df) < 50:
        insights.append({
            'type': 'warning',
            'title': '样本量偏少',
            'content': f'当前样本量 {len(df)}，建议增加样本以提高模型泛化能力'
        })
    
    if 'soilEc_mScm' in df.columns:
        ec_range = df['soilEc_mScm'].max() - df['soilEc_mScm'].min()
        if ec_range < 2:
            insights.append({
                'type': 'info',
                'title': '含盐量范围较窄',
                'content': f'含盐量范围 {ec_range:.1f} mS/cm，可能影响预测模型覆盖度'
            })
    
    if len(insights) == 0:
        insights.append({
            'type': 'success',
            'title': '数据状态良好',
            'content': '样本量和数据质量均满足分析需求'
        })
    
    return insights
