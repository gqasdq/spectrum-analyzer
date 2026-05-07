# -*- coding: utf-8 -*-
"""
预处理模块测试
"""

import numpy as np
import pytest
from src.preprocessing import (
    snv, msc, first_derivative, second_derivative,
    sg_smoothing, normalize, detrend, apply_preprocessing,
    preprocess_pipeline, get_preprocessing_params,
    PREPROCESSING_METHODS
)


class TestSNV:
    """测试SNV（标准正态变量变换）"""
    
    def test_output_shape(self):
        """输出形状应与输入一致"""
        spectra = np.random.rand(10, 100)
        result = snv(spectra)
        assert result.shape == spectra.shape
    
    def test_mean_zero(self):
        """处理后每条光谱均值应为0"""
        spectra = np.random.rand(10, 100)
        result = snv(spectra)
        means = np.mean(result, axis=1)
        np.testing.assert_array_almost_equal(means, 0, decimal=10)
    
    def test_std_one(self):
        """处理后每条光谱标准差应为1"""
        spectra = np.random.rand(10, 100)
        result = snv(spectra)
        stds = np.std(result, axis=1)
        np.testing.assert_array_almost_equal(stds, 1, decimal=10)


class TestMSC:
    """测试MSC（多元散射校正）"""
    
    def test_output_shape(self):
        """输出形状应与输入一致"""
        spectra = np.random.rand(10, 100)
        result = msc(spectra)
        assert result.shape == spectra.shape
    
    def test_positive_values(self):
        """MSC处理后大多数值应为正（允许少量负值）"""
        spectra = np.random.rand(10, 100) + 0.1
        result = msc(spectra)
        # MSC校正后大多数值应为正，允许少量负值
        assert np.mean(result > 0) > 0.9


class TestDerivatives:
    """测试导数处理"""
    
    def test_first_derivative_shape(self):
        """一阶导数输出形状与输入一致"""
        spectra = np.random.rand(10, 100)
        result = first_derivative(spectra)
        assert result.shape == spectra.shape
    
    def test_second_derivative_shape(self):
        """二阶导数输出形状与输入一致"""
        spectra = np.random.rand(10, 100)
        result = second_derivative(spectra)
        assert result.shape == spectra.shape
    
    def test_window_length_even(self):
        """偶数窗口自动转为奇数"""
        spectra = np.random.rand(10, 100)
        result = first_derivative(spectra, window_length=10)
        assert result.shape == spectra.shape


class TestSGSmoothing:
    """测试Savitzky-Golay平滑"""
    
    def test_output_shape(self):
        """平滑后形状与输入一致"""
        spectra = np.random.rand(10, 100)
        result = sg_smoothing(spectra)
        assert result.shape == spectra.shape
    
    def test_reduces_noise(self):
        """平滑应降低噪声"""
        np.random.seed(42)
        x = np.linspace(0, 10, 100)
        signal = np.sin(x)
        noise = np.random.normal(0, 0.1, 100)
        spectra = signal + noise
        
        original_std = np.std(spectra)
        smoothed = sg_smoothing(spectra.reshape(1, -1))[0]
        smoothed_std = np.std(smoothed)
        
        assert smoothed_std < original_std


class TestNormalize:
    """测试归一化"""
    
    def test_output_shape(self):
        """输出形状与输入一致"""
        spectra = np.random.rand(10, 100)
        result = normalize(spectra)
        assert result.shape == spectra.shape
    
    def test_range_0_1(self):
        """归一化后值应在[0,1]范围内"""
        spectra = np.random.rand(10, 100)
        result = normalize(spectra)
        assert np.all(result >= 0)
        assert np.all(result <= 1)
    
    def test_single_sample(self):
        """单样本处理"""
        spectrum = np.random.rand(100)
        result = normalize(spectrum.reshape(1, -1))[0]
        assert result.min() >= 0
        assert result.max() <= 1


class TestDetrend:
    """测试去趋势"""
    
    def test_output_shape(self):
        """输出形状与输入一致"""
        spectra = np.random.rand(10, 100)
        result = detrend(spectra)
        assert result.shape == spectra.shape
    
    def test_removes_linear_trend(self):
        """应去除线性趋势"""
        x = np.arange(100)
        # 添加线性趋势
        spectra = np.array([0.01 * x + 0.5 + np.random.rand(100) * 0.1])
        result = detrend(spectra)
        # 去趋势后均值的起始和结束应接近
        assert abs(result[0, 0] - result[0, -1]) < 0.1


class TestApplyPreprocessing:
    """测试统一预处理接口"""
    
    def test_raw_spectrum(self):
        """原始光谱应保持不变"""
        spectra = np.random.rand(10, 100)
        result = apply_preprocessing(spectra, "原始光谱")
        np.testing.assert_array_almost_equal(result, spectra)
    
    def test_unknown_method_raises(self):
        """未知方法应抛出异常"""
        spectra = np.random.rand(10, 100)
        with pytest.raises(ValueError):
            apply_preprocessing(spectra, "未知方法")
    
    def test_all_methods_available(self):
        """所有预定义方法都应该可用"""
        spectra = np.random.rand(5, 50)
        for method in PREPROCESSING_METHODS:
            if method != "原始光谱":
                result = apply_preprocessing(spectra, method)
                assert result.shape == spectra.shape


class TestPipeline:
    """测试预处理流水线"""
    
    def test_pipeline_order(self):
        """测试流水线顺序处理"""
        spectra = np.random.rand(10, 100)
        
        # 先平滑后SNV
        result = preprocess_pipeline(spectra, ["SG平滑", "SNV"])
        assert result.shape == spectra.shape
        
        # 各步骤独立应用应该得到相同结果
        step1 = sg_smoothing(spectra)
        step2 = snv(step1)
        np.testing.assert_array_almost_equal(result, step2)


class TestGetParams:
    """测试获取推荐参数"""
    
    def test_returns_dict(self):
        """应返回参数字典"""
        params = get_preprocessing_params("SNV")
        assert isinstance(params, dict)
    
    def test_derivative_params(self):
        """导数方法应返回window_length和polyorder"""
        params = get_preprocessing_params("一阶导数")
        assert "window_length" in params
        assert "polyorder" in params


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
