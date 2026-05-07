# -*- coding: utf-8 -*-
"""
集中配置管理 - 大地科学配色
"""

# API配置
DASHSCOPE_API_KEY_ENV = "DASHSCOPE_API_KEY"
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DASHSCOPE_MODEL = "qwen-plus"
DASHSCOPE_EMBEDDING_MODEL = "text-embedding-v2"

# 数据配置
DEFAULT_DATA_PATH = "data/soil_data.csv"
CACHE_DIR = "data/cache"

# 模型配置
DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_FOLDS = 5
MODEL_CONFIGS = {
    "PLSR": {"n_components": 10},
    "RF": {"n_estimators": 100, "max_depth": None},
    "SVR": {"kernel": "rbf", "C": 1.0},
}

# 预处理配置
PREPROCESSING_METHODS = [
    "原始光谱", "SNV", "MSC", "一阶导数", "二阶导数", 
    "SG平滑", "归一化", "去趋势"
]

# UI配置
APP_TITLE = "光谱智析"
APP_SUBTITLE = "土壤光谱数据分析平台"

# 盐渍化分级标准
SALT_LEVELS = [
    (0, 2, "非盐渍化", "sage"),
    (2, 4, "轻度盐渍化", "gold"),
    (4, 8, "中度盐渍化", "gold"),
    (8, 16, "重度盐渍化", "terracotta"),
    (16, float('inf'), "盐土", "terracotta"),
]
