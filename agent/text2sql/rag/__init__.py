"""
RAG 增强检索模块
实现术语检索和训练示例检索
"""

__all__ = ["retrieve_terminologies", "retrieve_training_examples"]


def retrieve_terminologies(*args, **kwargs):
    from agent.text2sql.rag.terminology_retriever import retrieve_terminologies as _impl

    return _impl(*args, **kwargs)


def retrieve_training_examples(*args, **kwargs):
    from agent.text2sql.rag.training_retriever import retrieve_training_examples as _impl

    return _impl(*args, **kwargs)
