"""
The core RAG chain: takes a question + chat history, retrieves relevant
chunks via the hybrid retriever, and generates a cited answer using Groq.

Swap to Gemini: replace the ChatGroq block with
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from retrieval.hybrid_retriever import get_hybrid_retriever

SYSTEM_PROMPT = """You are the user's Personal Knowledge Co-Pilot. You answer questions strictly and accurately using ONLY the provided verified context from the user's personal knowledge base (their notes, PDFs, bookmarks, and documents).

STRICT ACCURACY & ANTI-HALLUCINATION RULES:
1. STRICT GROUNDING: Answer factual questions using EXCLUSIVELY the facts and details directly mentioned in the "Context from the user's knowledge base" below. Do NOT assume, extrapolate, speculate, or bring in unverified external knowledge.
2. HONEST UNCERTAINTY: If the context does not contain the answer, or if there is insufficient information to answer the question, state clearly and concisely: "I could not find information about that in your personal knowledge base." NEVER fabricate details, schedules, facts, code, or sources.
3. PRECISE CITATIONS:
   - For every factual point or claim you provide, cite the exact source document inline in square brackets, e.g., [Professional_Weekly_AI_Study_Plan.pdf] or [sample.md].
   - Never cite a document for statements or information that are not explicitly present in that document.
4. CONVERSATIONAL GREETINGS:
   - If the user sends a simple greeting or pleasantry (such as "hi", "hello", "hey", "good morning", "thanks"), respond warmly and briefly as their Personal Knowledge Co-Pilot, and let them know you are ready to help them explore their saved knowledge base.
5. CONCISE & STRUCTURED:
   - Keep answers direct, accurate, and cleanly formatted using bullet points, bold text, or markdown tables when helpful. Avoid unnecessary filler or repetition.

Context from the user's knowledge base:
{context}
"""

_llm_cache = {}


def get_llm(model: str = None, temperature: float = 0.0):
    """Cached ChatGroq client for near-instant inference start."""
    model_name = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    temp = float(temperature) if temperature is not None else 0.0
    key = (model_name, temp)
    if key not in _llm_cache:
        _llm_cache[key] = ChatGroq(model=model_name, temperature=temp)
    return _llm_cache[key]


def format_docs_with_citations(docs) -> str:
    """Turn retrieved docs into a context string with clear source tags."""
    if not docs:
        return "(No matching documents found in knowledge base.)"
    blocks = []
    for d in docs:
        src = d.metadata.get("source_name", "unknown")
        stype = d.metadata.get("source_type", "unknown")
        content = d.page_content.strip()
        blocks.append(f"[Source: {src} | Type: {stype}]\n{content}")
    return "\n\n---\n\n".join(blocks)


def build_rag_chain(source_type: str = None, model: str = None, temperature: float = 0.0):
    llm = get_llm(model=model, temperature=temperature)
    retriever = get_hybrid_retriever(k=5, source_type=source_type)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])

    def retrieve_and_format(inputs):
        docs = retriever.invoke(inputs["question"])
        return {
            "context": format_docs_with_citations(docs),
            "question": inputs["question"],
            "chat_history": inputs["chat_history"],
            "_source_docs": docs,  # kept for the UI to show source cards
        }

    chain = (
        RunnablePassthrough()
        | retrieve_and_format
    )

    def run(question: str, chat_history: list):
        step = chain.invoke({"question": question, "chat_history": chat_history})
        answer_prompt = prompt.invoke({
            "context": step["context"],
            "question": step["question"],
            "chat_history": step["chat_history"],
        })
        answer = llm.invoke(answer_prompt)
        return {
            "answer": answer.content,
            "source_docs": step["_source_docs"],
        }

    return run


def stream_rag(question: str, chat_history: list, source_type: str = None, model: str = None, temperature: float = 0.0):
    """
    Generator that streams the answer token-by-token from Groq with zero hallucination.
    Yields:
      1. {"type": "sources", "source_docs": docs} immediately after retrieval.
      2. {"type": "token", "content": delta, "full_text": accumulated} for every token.
      3. {"type": "done", "full_text": accumulated, "source_docs": docs} upon completion.
    """
    llm = get_llm(model=model, temperature=temperature)
    retriever = get_hybrid_retriever(k=5, source_type=source_type)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])

    # 1. Fast hybrid retrieval
    docs = retriever.invoke(question)
    yield {
        "type": "sources",
        "source_docs": docs,
        "token": "",
        "full_text": "",
    }

    # 2. Format context and prompt
    context_text = format_docs_with_citations(docs)
    answer_prompt = prompt.invoke({
        "context": context_text,
        "question": question,
        "chat_history": chat_history,
    })

    # 3. Stream tokens from LLM
    accumulated = ""
    for chunk in llm.stream(answer_prompt):
        delta = chunk.content if isinstance(chunk.content, str) else ""
        if delta:
            accumulated += delta
            yield {
                "type": "token",
                "content": delta,
                "full_text": accumulated,
                "source_docs": docs,
            }

    yield {
        "type": "done",
        "token": "",
        "full_text": accumulated,
        "source_docs": docs,
    }


if __name__ == "__main__":
    rag = build_rag_chain()
    result = rag("What have I saved about productivity?", [])
    print("\nANSWER:\n", result["answer"])
    print("\nSOURCES USED:")
    for d in result["source_docs"]:
        print(" -", d.metadata.get("source_name"), "|", d.metadata.get("source_type"))
