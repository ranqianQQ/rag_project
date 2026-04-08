from langchain_chroma import Chroma
import config_data as config

# 把本地的 Chroma 向量库封装成一个“可检索器”服务，方便在 RAG 里直接拿来查相似文本。

"""
干什么

    定义一个类，名字叫 VectorStoreService。

为什么这样写

    因为作者想把“向量库初始化 + 检索器获取”这两件事封装起来。
    以后别的地方只需要：

    VectorStoreService(...).get_retriever()

    就能直接拿到检索器，不用每次都重新写一遍 Chroma 初始化代码。
"""
class VectorStoreService(object):
    def __init__(self, embedding):
        """
        :param embedding: 嵌入模型的传入
        """
        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

    """
    as_retriever(...) 是什么意思

        相当于说：
        把 Chroma 包装成一个“查资料工具”
        以后你不用直接管底层向量搜索细节，只需要问它：
        retriever.invoke("我的问题")
        它就会返回最相关的文档。
    """
    """
    1. self.vector_store 是什么

        它是底层的 Chroma 向量库对象。
        它更像“数据库本体”。

        它负责的是：
            连接本地向量库
            管理 collection
            存向量
            做相似度搜索
        也就是说，它能力更底层、更全。

    2. retriever 是什么

        retriever 是一个更高一层的东西，你可以把它理解成：

        专门负责“拿用户问题去查相关文档”的检索器

        它不关心你底层是不是 Chroma、FAISS、Milvus。
        它只关心一件事：

        给我一个查询，我返回相关文档。

        所以 retriever 更像一个统一的查询接口。
    """
    def get_retriever(self):
        """把底层细节藏起来，对外只暴露“检索文档”这个能力。
        返回向量检索器，方便加入chain"""
        return self.vector_store.as_retriever(search_kwargs={"k": config.similarity_threshold})


if __name__ == '__main__':
    from langchain_community.embeddings import DashScopeEmbeddings
    retriever = VectorStoreService(DashScopeEmbeddings(model="text-embedding-v4")).get_retriever()

    res = retriever.invoke("我的体重180斤，尺码推荐")
    print(res)

