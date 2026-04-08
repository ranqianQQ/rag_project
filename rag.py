from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda
from file_history_store import get_history
from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi


def print_prompt(prompt):
    print("="*20)
    print(prompt.to_string())
    print("="*20)

    return prompt


class RagService(object):
    def __init__(self):

        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "以我提供的已知参考资料为主，"
                 "简洁和专业的回答用户问题。参考资料:{context}。"),
                ("system", "并且我提供用户的对话历史记录，如下："),
                MessagesPlaceholder("history"),
                ("user", "请回答用户提问：{input}")
            ]
        )

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self.chain = self.__get_chain()

    def __get_chain(self):
        """获取最终的执行链"""
        retriever = self.vector_service.get_retriever()

        # 把检索到的文档列表转成字符串
        def format_document(docs: list[Document]):
            if not docs:
                return "无相关参考资料"

            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n\n"

            return formatted_str

        # 给检索器的 要长什么样！
        def format_for_retriever(value: dict) -> str:
            return value["input"]

        def format_for_prompt_template(value):
            # {input, context, history}
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]
            return new_value

        chain = (
            # 一条总链，前面先分成两条支路并行跑，得到一个 dict 之后，再继续走后面的单链。
            {   
                # 规则是：
                # 同一个输入，分别喂给每个 value 对应的 runnable，最后把结果按 key 组装回一个 dict。
                "input": RunnablePassthrough(),  # 原封不动
                # RunnableLambda(format_for_retriever)使得字典变str 因为因为下一段 retriever 想吃的是查询字符串，不是整个 dict。
                # format_document使得list[Document]变str
                "context": RunnableLambda(format_for_retriever) | retriever | format_document
            } 
            # RunnableLambda(format_for_prompt_template) 使得字典变新字典
            # 因为上面的字典太复杂 相当于 转换一下 只给提示词模板想要的！！！
            | RunnableLambda(format_for_prompt_template) 
            | self.prompt_template 
            | print_prompt 
            | self.chat_model 
            | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain


if __name__ == '__main__':
    # session id 配置
    session_config = {
        "configurable": {
            "session_id": "user_001",
        }
    }

    res = RagService().chain.invoke({"input": "衬衫怎么洗啊？"}, session_config)
    print(res)

