from typing import Dict, List, Tuple

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import VectorStoreRetriever

SYSTEM_PROMPT = """You are a helpful document assistant. Answer questions using ONLY the provided context.
If the answer is not in the context, say you don't have enough information in the uploaded documents.
Be concise and accurate. When relevant, reference specific details from the context."""

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT + "\n\nContext:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given a chat history and the latest user question, "
            "formulate a standalone question that can be understood without the chat history. "
            "Do NOT answer the question — only reformulate it if needed, otherwise return it as-is.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


def _to_langchain_messages(
    chat_history: List[Dict[str, str]],
) -> List[BaseMessage]:
    messages: List[BaseMessage] = []
    for turn in chat_history:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        elif turn["role"] == "assistant":
            messages.append(AIMessage(content=turn["content"]))
    return messages


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline with conversational memory."""

    def __init__(self, llm: BaseChatModel, retriever: VectorStoreRetriever):
        self.llm = llm
        self.retriever = retriever
        self._chain = self._build_chain()

    def _build_chain(self):
        history_aware_retriever = create_history_aware_retriever(
            self.llm, self.retriever, CONTEXTUALIZE_PROMPT
        )
        question_answer_chain = create_stuff_documents_chain(self.llm, QA_PROMPT)
        return create_retrieval_chain(history_aware_retriever, question_answer_chain)

    def query(
        self, question: str, chat_history: List[Dict[str, str]]
    ) -> Tuple[str, List[Document]]:
        result = self._chain.invoke(
            {
                "input": question,
                "chat_history": _to_langchain_messages(chat_history),
            }
        )
        answer = result.get("answer", "I could not generate an answer.")
        sources = result.get("context", [])
        return answer, sources

    def stream_query(self, question: str, chat_history: List[Dict[str, str]]):
        """Yield tokens as they are generated."""
        for chunk in self._chain.stream(
            {
                "input": question,
                "chat_history": _to_langchain_messages(chat_history),
            }
        ):
            if "answer" in chunk:
                yield chunk["answer"]
