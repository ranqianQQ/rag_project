
md5_path = "./md5.text"  # 存在文件的“指纹” 用于判断是否处理过


# Chroma
# rag 不是文件夹名，是 Chroma 里这批向量数据的集合名
collection_name = "rag"  
persist_directory = "./chroma_db"  # 存储向量库的位置


# spliter
chunk_size = 1000
# 相邻两个文本块之间，保留 100 个字符左右的重叠。为什么要重叠？因为如果完全不重叠，文本在切块边界处可能会断得很难受。
chunk_overlap = 100  
separators = ["\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""]
max_split_char_number = 1000        # 文本分割的阈值

#
similarity_threshold = 1            # 检索返回匹配的文档数量

embedding_model_name = "text-embedding-v4"
chat_model_name = "qwen3-max"

session_config = {
        "configurable": {
            "session_id": "user_001",
        }
    }
