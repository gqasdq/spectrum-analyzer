# -*- coding: utf-8 -*-
"""
RAG检索引擎 - 基于通义千问Embedding的知识库检索
使用FAISS向量索引实现高效相似度检索

特性：
- 懒加载：只在首次调用search_knowledge时才构建索引
- 索引缓存：构建后的索引保存到本地文件，下次启动直接加载（毫秒级）

从rag_engine.py迁移，导入路径已更新。
"""

import os
import faiss
import numpy as np
from openai import OpenAI

# 导入知识库
from src.knowledge_base import KNOWLEDGE_CHUNKS, format_knowledge_as_text

# 导入配置
from config import CACHE_DIR, DASHSCOPE_API_KEY_ENV, DASHSCOPE_BASE_URL, DASHSCOPE_EMBEDDING_MODEL


# =============================================================================
# 全局变量：RAG引擎状态（用于懒加载控制）
# =============================================================================

_rag_initialized = False
_rag_cache = {
    'texts': None,
    'index': None,
    'chunks': None
}

# 缓存文件路径
INDEX_CACHE_PATH = os.path.join(CACHE_DIR, "knowledge_faiss.index")
TEXT_CACHE_PATH = os.path.join(CACHE_DIR, "knowledge_texts.npz")


# =============================================================================
# 通义千问Embedding客户端
# =============================================================================

def get_embedding_client():
    """
    获取通义千问Embedding客户端（不缓存，避免在import时触发API调用）
    
    Returns:
        OpenAI客户端，或None
    """
    api_key = os.getenv(DASHSCOPE_API_KEY_ENV)
    if not api_key:
        return None
    return OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)


def get_embedding(text: str, client) -> np.ndarray | None:
    """
    使用通义千问text-embedding-v2获取文本向量
    
    Args:
        text: 要向量化的文本
        client: OpenAI客户端（dashscope）
    
    Returns:
        numpy array: 1024维向量，或None（如果失败）
    """
    if client is None:
        return None
    
    try:
        response = client.embeddings.create(
            model=DASHSCOPE_EMBEDDING_MODEL,
            input=text
        )
        return np.array(response.data[0].embedding, dtype=np.float32)
    except Exception as e:
        print(f"Embedding失败: {e}")
        return None


def get_embeddings_batch(texts: list, client, batch_size: int = 20) -> np.ndarray | None:
    """
    批量获取文本向量（更高效）
    
    Args:
        texts: 文本列表
        client: OpenAI客户端
        batch_size: 每批数量
    
    Returns:
        numpy array: (n, 1024) 向量矩阵
    """
    if client is None:
        return None
    
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        try:
            response = client.embeddings.create(
                model=DASHSCOPE_EMBEDDING_MODEL,
                input=batch
            )
            embeddings = [np.array(item.embedding, dtype=np.float32) for item in response.data]
            all_embeddings.extend(embeddings)
        except Exception as e:
            print(f"批量Embedding失败（批次{i//batch_size}）: {e}")
            for _ in batch:
                all_embeddings.append(np.zeros(1024, dtype=np.float32))
    
    return np.stack(all_embeddings) if all_embeddings else None


# =============================================================================
# RAG引擎懒加载与索引缓存
# =============================================================================

def _try_load_cache():
    """
    尝试从本地缓存加载索引（毫秒级加载）
    
    Returns:
        tuple: (texts, index, chunks) 或 None
    """
    global _rag_cache
    
    if not os.path.exists(INDEX_CACHE_PATH) or not os.path.exists(TEXT_CACHE_PATH):
        return None
    
    try:
        index = faiss.read_index(INDEX_CACHE_PATH)
        cache_data = np.load(TEXT_CACHE_PATH, allow_pickle=True)
        texts = list(cache_data['texts'])
        chunk_ids = list(cache_data['chunk_ids'])
        
        chunks_map = {c['id']: c for c in KNOWLEDGE_CHUNKS}
        chunks = [chunks_map[cid] for cid in chunk_ids if cid in chunks_map]
        
        print(f"RAG索引从缓存加载完成（{index.ntotal}条记录）")
        return texts, index, chunks
        
    except Exception as e:
        print(f"缓存加载失败: {e}")
        return None


def _save_cache(texts: list, index, chunks: list) -> None:
    """
    将索引保存到本地缓存
    
    Args:
        texts: 知识文本列表
        index: FAISS索引
        chunks: 知识块列表
    """
    global _rag_cache
    
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        faiss.write_index(index, INDEX_CACHE_PATH)
        chunk_ids = [c['id'] for c in chunks]
        np.savez(TEXT_CACHE_PATH, texts=texts, chunk_ids=chunk_ids)
        print(f"RAG索引已缓存到 {CACHE_DIR}/")
    except Exception as e:
        print(f"缓存保存失败: {e}")


def _build_rag_index():
    """
    构建RAG索引（首次调用时执行，会调用API生成embedding）
    
    Returns:
        tuple: (texts, index, chunks)
    """
    global _rag_cache, _rag_initialized
    
    client = get_embedding_client()
    
    if client is None:
        print("警告: 未配置DASHSCOPE_API_KEY，RAG功能不可用")
        return None, None, None
    
    texts = [format_knowledge_as_text(chunk) for chunk in KNOWLEDGE_CHUNKS]
    
    print(f"正在构建RAG索引（共{len(texts)}个知识块）...")
    embeddings = get_embeddings_batch(texts, client)
    
    if embeddings is None:
        print("Embedding生成失败")
        return None, None, None
    
    print(f"Embedding生成完成，维度: {embeddings.shape}")
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    print(f"知识库索引构建完成，共{index.ntotal}条记录")
    
    _save_cache(texts, index, KNOWLEDGE_CHUNKS)
    
    _rag_cache = {
        'texts': texts,
        'index': index,
        'chunks': KNOWLEDGE_CHUNKS
    }
    _rag_initialized = True
    
    return texts, index, KNOWLEDGE_CHUNKS


def init_rag_engine():
    """
    初始化RAG引擎（懒加载模式）
    
    Returns:
        tuple: (知识库文本列表, FAISS索引, 知识块元数据列表)
    """
    global _rag_cache, _rag_initialized
    
    if _rag_initialized:
        return _rag_cache['texts'], _rag_cache['index'], _rag_cache['chunks']
    
    result = _try_load_cache()
    if result is not None:
        texts, index, chunks = result
        _rag_cache = {'texts': texts, 'index': index, 'chunks': chunks}
        _rag_initialized = True
        return texts, index, chunks
    
    return _build_rag_index()


def is_rag_ready() -> bool:
    """
    检查RAG引擎是否已就绪
    
    Returns:
        bool: True表示已就绪
    """
    return _rag_initialized and _rag_cache['index'] is not None


def search_knowledge(query: str, top_k: int = 3) -> list:
    """
    搜索最相关的知识片段
    
    Args:
        query: 用户查询文本
        top_k: 返回前k个最相关结果
    
    Returns:
        list: 包含top_k个字典的列表
    """
    texts, index, chunks = init_rag_engine()
    
    if texts is None or index is None:
        return []
    
    client = get_embedding_client()
    if client is None:
        return []
    
    query_embedding = get_embedding(query, client)
    
    if query_embedding is None:
        return []
    
    query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
    distances, indices = index.search(query_embedding, min(top_k, index.ntotal))
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(texts):
            results.append({
                "text": texts[idx],
                "chunk": chunks[idx],
                "distance": float(distances[0][i]),
                "rank": i + 1
            })
    
    return results


def search_knowledge_with_threshold(query: str, top_k: int = 3, max_distance: float = 100.0) -> list:
    """
    带距离阈值过滤的知识检索
    
    Args:
        query: 用户查询
        top_k: 返回数量
        max_distance: 最大距离阈值
    
    Returns:
        list: 过滤后的结果列表
    """
    results = search_knowledge(query, top_k * 2)
    filtered = [r for r in results if r["distance"] < max_distance]
    return filtered[:top_k]


def format_results_for_context(results: list) -> str:
    """
    将检索结果格式化为上下文文本
    
    Args:
        results: search_knowledge的返回结果
    
    Returns:
        str: 格式化的上下文文本
    """
    if not results:
        return "【无可用专业知识】"
    
    context_parts = ["【相关专业知识】", "-" * 40]
    
    for i, result in enumerate(results, 1):
        chunk = result["chunk"]
        context_parts.append(f"\n参考{i}: {chunk['title']}")
        context_parts.append(f"分类: {chunk['category']}")
        content = chunk['content']
        context_parts.append(content[:500] + "..." if len(content) > 500 else content)
        context_parts.append("-" * 40)
    
    return "\n".join(context_parts)


def get_knowledge_summary() -> dict:
    """
    获取知识库摘要信息
    
    Returns:
        dict: 包含分类统计等信息
    """
    categories = {}
    for chunk in KNOWLEDGE_CHUNKS:
        cat = chunk["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append({
            "id": chunk["id"],
            "title": chunk["title"]
        })
    
    return categories


def get_all_categories() -> list:
    """获取所有知识分类"""
    return list(set(chunk["category"] for chunk in KNOWLEDGE_CHUNKS))


def get_knowledge_by_category(category: str) -> list:
    """获取指定分类的所有知识块"""
    return [chunk for chunk in KNOWLEDGE_CHUNKS if chunk["category"] == category]


if __name__ == "__main__":
    print("测试RAG检索引擎（懒加载模式）...")
    
    test_queries = [
        "什么是PLSR？",
        "土壤盐渍化分级标准",
        "光谱预处理方法有哪些",
    ]
    
    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"查询: {query}")
        print('='*50)
        
        results = search_knowledge(query, top_k=2)
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"\n结果{i} (距离: {result['distance']:.2f}):")
                print(f"标题: {result['chunk']['title']}")
                print(f"分类: {result['chunk']['category']}")
        else:
            print("未找到相关知识")
