# -*- coding: utf-8 -*-
"""
光谱预处理模块 - 核心差异化功能

实现土壤可见-近红外光谱数据的专业预处理方法：
1. SNV (Standard Normal Variate) - 标准正态变量变换
2. MSC (Multiplicative Scatter Correction) - 多元散射校正
3. 一阶导数 (First Derivative)
4. 二阶导数 (Second Derivative)
5. SG平滑 (Savitzky-Golay Smoothing)
6. 归一化 (Min-Max Normalization)
7. 去趋势 (Detrending)
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy import stats


def snv(spectra: np.ndarray) -> np.ndarray:
    """
    标准正态变量变换 (Standard Normal Variate)
    
    每条光谱减去自身均值再除以标准差，消除散射影响。
    适用于颗粒不均匀、装填密度差异导致的光谱变异。
    
    原理：
    SNV = (x - mean(x)) / std(x)
    
    处理后每条光谱的均值为0，标准差为1。
    
    Args:
        spectra: 光谱矩阵 (N, D)，N为样本数，D为波段数
    
    Returns:
        变换后的光谱矩阵
    
    Example:
        >>> spectra = np.random.rand(100, 500)
        >>> spectra_snv = snv(spectra)
        >>> print(spectra_snv.shape)  # (100, 500)
    """
    # 计算每条光谱的均值和标准差
    mean = np.mean(spectra, axis=1, keepdims=True)
    std = np.std(spectra, axis=1, keepdims=True)
    
    # 避免除以零
    std[std == 0] = 1
    
    return (spectra - mean) / std


def msc(spectra: np.ndarray, reference: np.ndarray = None) -> np.ndarray:
    """
    多元散射校正 (Multiplicative Scatter Correction)
    
    基于理想参考光谱（通常为平均光谱）进行线性回归校正，
    分离散射效应和化学信息。
    
    原理：
    对每条光谱x与参考光谱x_ref进行线性回归：
    x = a + b * x_ref
    校正后：x_corrected = (x - a) / b
    
    适用于样品间散射差异较大但化学成分相似的场景。
    
    Args:
        spectra: 光谱矩阵 (N, D)
        reference: 参考光谱，默认使用平均光谱
    
    Returns:
        校正后的光谱矩阵
    
    Example:
        >>> spectra = np.random.rand(100, 500)
        >>> spectra_msc = msc(spectra)
    """
    n_samples, n_wavelengths = spectra.shape
    
    # 计算参考光谱（默认为平均光谱）
    if reference is None:
        reference = np.mean(spectra, axis=0)
    
    spectra_corrected = np.zeros_like(spectra)
    
    for i in range(n_samples):
        # 线性回归：x = a + b * x_ref
        result = stats.linregress(reference, spectra[i])
        slope = result.slope
        intercept = result.intercept
        
        # 校正
        if slope != 0:
            spectra_corrected[i] = (spectra[i] - intercept) / slope
        else:
            spectra_corrected[i] = spectra[i]
    
    return spectra_corrected


def first_derivative(spectra: np.ndarray, window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """
    一阶导数光谱 (First Derivative)
    
    使用Savitzky-Golay卷积计算一阶导数。
    作用：消除基线漂移，放大吸收峰，增强重叠峰分辨率。
    
    导数光谱的特点：
    - 消除恒定背景干扰
    - 增强吸收边界位置
    - 突出光谱曲线的斜率变化
    
    适用于：峰位检测、重叠峰分离、基线校正。
    
    Args:
        spectra: 光谱矩阵 (N, D)
        window_length: 窗口大小（必须是奇数），默认11
        polyorder: 多项式阶数（必须小于窗口大小），默认2
    
    Returns:
        一阶导数光谱矩阵
    
    Note:
        窗口太大会损失分辨率，太小会放大噪声。
        推荐：window_length=11-21, polyorder=2-3
    """
    # 确保window_length是奇数且>=polyorder+2
    if window_length % 2 == 0:
        window_length += 1
    if window_length < polyorder + 2:
        window_length = polyorder + 3
        if window_length % 2 == 0:
            window_length += 1
    
    return savgol_filter(spectra, window_length, polyorder, deriv=1)


def second_derivative(spectra: np.ndarray, window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """
    二阶导数光谱 (Second Derivative)
    
    使用Savitzky-Golay卷积计算二阶导数。
    作用：更精确的峰位和宽度信息，对弱吸收更敏感。
    
    二阶导数光谱的特点：
    - 峰位对应导数谷底
    - 半峰宽与峰强度相关
    - 能识别更细微的光谱特征
    
    适用于：矿物鉴定、精细结构分析、弱吸收检测。
    
    Args:
        spectra: 光谱矩阵 (N, D)
        window_length: 窗口大小（必须是奇数），默认11
        polyorder: 多项式阶数（必须小于窗口大小），默认2
    
    Returns:
        二阶导数光谱矩阵
    
    Note:
        二阶导数对参数选择更敏感，建议先平滑再求导。
    """
    # 确保window_length是奇数且>=polyorder+2
    if window_length % 2 == 0:
        window_length += 1
    if window_length < polyorder + 2:
        window_length = polyorder + 3
        if window_length % 2 == 0:
            window_length += 1
    
    return savgol_filter(spectra, window_length, polyorder, deriv=2)


def sg_smoothing(spectra: np.ndarray, window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """
    Savitzky-Golay卷积平滑
    
    使用多项式拟合局部光谱进行平滑去噪。
    优点：保持峰位和峰形，减少信号失真。
    
    原理：
    用窗口内的数据拟合多项式，用多项式在中心点的值替代原始值。
    
    参数选择建议：
    - 窗口大小：5-25个点，太大损失信息
    - 多项式阶数：2-4阶，阶数太高过拟合，太低平滑过度
    
    适用于：噪声去除、基线平滑。
    
    Args:
        spectra: 光谱矩阵 (N, D)
        window_length: 窗口大小（必须是奇数），默认11
        polyorder: 多项式阶数，默认2
    
    Returns:
        平滑后的光谱矩阵
    
    Example:
        >>> spectra = np.random.rand(100, 500)
        >>> spectra_smooth = sg_smoothing(spectra, window_length=15, polyorder=2)
    """
    # 确保window_length是奇数
    if window_length % 2 == 0:
        window_length += 1
    if window_length > spectra.shape[1]:
        window_length = spectra.shape[1] if spectra.shape[1] % 2 == 1 else spectra.shape[1] - 1
    if window_length < polyorder + 2:
        window_length = polyorder + 3
        if window_length % 2 == 0:
            window_length += 1
    
    return savgol_filter(spectra, window_length, polyorder)


def normalize(spectra: np.ndarray) -> np.ndarray:
    """
    Min-Max归一化
    
    将光谱缩放到[0, 1]范围，便于比较和模型训练。
    
    公式：x_norm = (x - x_min) / (x_max - x_min)
    
    适用于：数据对比、神经网络输入预处理。
    
    Args:
        spectra: 光谱矩阵 (N, D)
    
    Returns:
        归一化后的光谱矩阵
    
    Note:
        对异常值敏感，建议先剔除异常样本。
    """
    min_val = np.min(spectra, axis=1, keepdims=True)
    max_val = np.max(spectra, axis=1, keepdims=True)
    
    # 避免除以零
    range_val = max_val - min_val
    range_val[range_val == 0] = 1
    
    return (spectra - min_val) / range_val


def detrend(spectra: np.ndarray, order: int = 1) -> np.ndarray:
    """
    去趋势处理
    
    从光谱中减去线性或多项式基线，消除基线漂移。
    
    原理：
    对每个波段位置，用最小二乘法拟合基线，
    从原始光谱中减去拟合值。
    
    适用于：消除仪器漂移、样品放置位置差异导致的基线偏移。
    常与SNV联合使用（SNV+Detrending）。
    
    Args:
        spectra: 光谱矩阵 (N, D)
        order: 多项式阶数，默认1（线性）
    
    Returns:
        去趋势后的光谱矩阵
    
    Example:
        >>> spectra = np.random.rand(100, 500)
        >>> spectra_detrended = detrend(spectra, order=1)
    """
    n_samples, n_wavelengths = spectra.shape
    x = np.arange(n_wavelengths)
    
    spectra_detrended = np.zeros_like(spectra)
    
    for i in range(n_samples):
        # 多项式拟合
        coeffs = np.polyfit(x, spectra[i], order)
        baseline = np.polyval(coeffs, x)
        
        # 减去基线
        spectra_detrended[i] = spectra[i] - baseline
    
    return spectra_detrended


def apply_preprocessing(spectra: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """
    统一预处理接口
    
    根据方法名调用对应的预处理函数。
    
    Args:
        spectra: 光谱矩阵 (N, D)
        method: 预处理方法名称
            - "原始光谱" / "raw": 返回原始光谱
            - "SNV": 标准正态变量变换
            - "MSC": 多元散射校正
            - "一阶导数" / "first_deriv": 一阶导数
            - "二阶导数" / "second_deriv": 二阶导数
            - "SG平滑" / "sg_smooth": Savitzky-Golay平滑
            - "归一化" / "normalize": Min-Max归一化
            - "去趋势" / "detrend": 去趋势处理
        **kwargs: 传递给具体预处理函数的参数
    
    Returns:
        预处理后的光谱矩阵
    
    Example:
        >>> spectra = np.random.rand(100, 500)
        >>> spectra_snv = apply_preprocessing(spectra, "SNV")
        >>> spectra_deriv = apply_preprocessing(spectra, "一阶导数", window_length=15)
    """
    method_map = {
        "原始光谱": lambda x, **kw: x,
        "raw": lambda x, **kw: x,
        "SNV": snv,
        "MSC": msc,
        "一阶导数": first_derivative,
        "first_deriv": first_derivative,
        "first_derivative": first_derivative,
        "二阶导数": second_derivative,
        "second_deriv": second_derivative,
        "second_derivative": second_derivative,
        "SG平滑": sg_smoothing,
        "sg_smooth": sg_smoothing,
        "savgol": sg_smoothing,
        "归一化": normalize,
        "normalize": normalize,
        "去趋势": detrend,
        "detrend": detrend,
    }
    
    method_key = method.strip()
    if method_key not in method_map:
        raise ValueError(f"未知预处理方法: {method}。支持的选项: {list(method_map.keys())}")
    
    # 过滤kwargs，只传目标函数接受的参数
    import inspect
    func = method_map[method_key]
    valid_params = set(inspect.signature(func).parameters.keys()) - {'spectra'}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    
    return func(spectra, **filtered_kwargs)


def preprocess_pipeline(spectra: np.ndarray, methods: list, **kwargs) -> np.ndarray:
    """
    预处理流水线
    
    按顺序应用多个预处理方法。
    
    Args:
        spectra: 光谱矩阵 (N, D)
        methods: 预处理方法列表，如 ["SG平滑", "SNV"]
        **kwargs: 传递给预处理函数的参数
    
    Returns:
        预处理后的光谱矩阵
    
    Example:
        >>> spectra = np.random.rand(100, 500)
        >>> # 先平滑去噪，再做SNV
        >>> spectra_processed = preprocess_pipeline(
        ...     spectra, 
        ...     ["SG平滑", "SNV"],
        ...     window_length=11
        ... )
    """
    result = spectra.copy()
    for method in methods:
        result = apply_preprocessing(result, method, **kwargs)
    return result


def get_preprocessing_params(method: str) -> dict:
    """
    获取预处理方法的推荐参数
    
    Args:
        method: 预处理方法名称
    
    Returns:
        推荐参数字典
    """
    default_params = {
        "SNV": {},
        "MSC": {},
        "一阶导数": {"window_length": 11, "polyorder": 2},
        "二阶导数": {"window_length": 11, "polyorder": 2},
        "SG平滑": {"window_length": 11, "polyorder": 2},
        "归一化": {},
        "去趋势": {"order": 1},
    }
    
    return default_params.get(method, {})


# 导出预处理方法列表
PREPROCESSING_METHODS = [
    "原始光谱",
    "SNV", 
    "MSC",
    "一阶导数",
    "二阶导数",
    "SG平滑",
    "归一化",
    "去趋势"
]
