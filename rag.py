"""
============================================================
  RAG Chatbot with Conversational Memory
  Built with LangChain 1.x (LCEL), FAISS, HuggingFace Embeddings
============================================================

WHAT IS RAG?
  Retrieval-Augmented Generation (RAG) is a technique where we:
  1. Store documents as numerical vectors (embeddings) in a vector DB.
  2. At query time, find the most relevant chunks via similarity search.
  3. Pass those chunks + the user question to an LLM to generate an answer.

  This grounds the LLM's answers in YOUR documents, reducing hallucination.

LANGCHAIN 1.x NOTE:
  LangChain 1.x uses LCEL (LangChain Expression Language) with the pipe
  operator (|) to compose chains. The old ConversationalRetrievalChain and
  ConversationBufferMemory were removed; we now use:
    - RunnableWithMessageHistory  (wraps any chain with session memory)
    - ChatMessageHistory           (stores the in-memory conversation turns)
"""

import os
from dotenv import load_dotenv

# ── Document loading ──────────────────────────────────────
from langchain_community.document_loaders import TextLoader

# ── Text splitting ────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Embeddings (free, local — no API key needed) ──────────
# HuggingFace's sentence-transformers library converts text into
# fixed-size numerical vectors. Similar sentences produce similar vectors.
# Model: all-MiniLM-L6-v2 is only ~22 MB but excellent for semantic search.
from langchain_huggingface import HuggingFaceEmbeddings

# ── Vector store ──────────────────────────────────────────
# FAISS (Facebook AI Similarity Search) stores and searches embeddings
# extremely efficiently, even with millions of vectors, all in memory.
from langchain_community.vectorstores import FAISS

# ── LLM ──────────────────────────────────────────────────
from langchain_openai import ChatOpenAI

# ── Core primitives ───────────────────────────────────────
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

# ── In-memory conversation history (replaces ConversationBufferMemory) ──
# ChatMessageHistory keeps a list of HumanMessage / AIMessage objects for
# ONE session. RunnableWithMessageHistory injects this list into the chain
# automatically on every call.
from langchain_community.chat_message_histories import ChatMessageHistory

# ── Load environment variables from .env ──────────────────
load_dotenv()

# ===========================================================
# CONFIGURATION
# ===========================================================

DATA_FOLDER     = "data"          # folder containing .txt knowledge files
CHUNK_SIZE      = 500             # max characters per chunk
CHUNK_OVERLAP   = 100             # overlap keeps context at chunk boundaries
TOP_K           = 3               # number of chunks to retrieve per query
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL       = "gpt-4o-mini"  # OpenAI model (change to gpt-3.5-turbo if needed)


# ===========================================================
# STEP 1 — LOAD DOCUMENTS
# ===========================================================
def load_documents(data_path: str = DATA_FOLDER) -> list[Document]:
    """
    Load all .txt files from the data folder.

    LangChain's TextLoader reads a plain text file and wraps its content
    in a Document object. Each Document has two fields:
      - page_content : the raw text string
      - metadata     : a dict (e.g. {"source": "data/doc1.txt"})

    Returns a list of Document objects — one per file (before splitting).
    """
    print("\n[LOADING] Reading documents from folder:", data_path)

    documents = []

    for filename in sorted(os.listdir(data_path)):
        if filename.endswith(".txt"):
            filepath = os.path.join(data_path, filename)
            # TextLoader reads the file; encoding="utf-8" handles special chars
            loader = TextLoader(filepath, encoding="utf-8")
            loaded = loader.load()          # returns a list of Documents
            documents.extend(loaded)
            print(f"  ✔ Loaded: {filename}  ({len(loaded[0].page_content)} chars)")

    print(f"[LOADING] Total documents loaded: {len(documents)}")
    return documents


# ===========================================================
# STEP 2 — SPLIT DOCUMENTS INTO CHUNKS
# ===========================================================
def split_documents(documents: list[Document]) -> list[Document]:
    """
    Split large documents into smaller, overlapping chunks.

    WHY CHUNK?
    - LLMs have a limited context window (max tokens they can read at once).
    - Smaller chunks make similarity search more precise: we retrieve only
      the paragraph most relevant to the question, not an entire document.
    - Overlap (chunk_overlap) ensures that a sentence at a boundary isn't
      cut in half — it appears in both adjacent chunks for continuity.

    RecursiveCharacterTextSplitter tries to split on paragraph breaks
    (\\n\\n), then sentences (\\n), then words — always staying ≤ chunk_size.
    """
    print(f"\n[SPLITTING] chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents(documents)

    print(f"[SPLITTING] {len(documents)} document(s) → {len(chunks)} chunks")
    return chunks


# ===========================================================
# STEP 3 — CREATE VECTOR STORE (FAISS)
# ===========================================================
def create_vectorstore(chunks: list[Document]) -> tuple[FAISS, HuggingFaceEmbeddings]:
    """
    Embed every chunk and store it in a FAISS vector database.

    WHAT ARE EMBEDDINGS?
    - An embedding model converts text into a list of numbers (a vector).
    - Example: "What is Python?" → [0.12, -0.45, 0.89, ...] (384 numbers)
    - Texts with similar *meaning* produce vectors that are numerically
      close together in this high-dimensional space.

    FAISS.from_documents():
    - Calls the embedding model on every chunk in parallel.
    - Builds an efficient index over all resulting vectors.
    - Returns a vectorstore we can query with similarity_search().

    HOW SIMILARITY SEARCH WORKS:
    - The query is embedded into a vector.
    - FAISS computes the cosine distance between the query vector and
      every stored chunk vector.
    - The top-k closest chunks are returned as the most relevant context.
    """
    print(f"\n[EMBEDDING] Loading model: {EMBEDDING_MODEL}")
    print("[EMBEDDING] (First run downloads ~22 MB — please wait...)")

    # HuggingFaceEmbeddings runs entirely on your CPU — no API key needed.
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print(f"[EMBEDDING] Encoding {len(chunks)} chunks into vectors...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    print(f"[EMBEDDING] Vector store built with {len(chunks)} vectors.")
    return vectorstore, embeddings


# ===========================================================
# STEP 4 — BUILD THE RAG CHAIN (LCEL style, LangChain 1.x)
# ===========================================================
def build_rag_chain(vectorstore: FAISS, embeddings: HuggingFaceEmbeddings):
    """
    Assemble the full conversational RAG pipeline using LCEL.

    LCEL (LangChain Expression Language) composes steps with the pipe
    operator (|).  Each step's output becomes the next step's input.

    Pipeline per turn:
      ┌──────────────┐     ┌───────────────┐     ┌───────────┐
      │  User Query  │────▶│ FAISS Retrieval│────▶│ GPT (LLM) │──▶ Answer
      └──────────────┘     └───────────────┘     └───────────┘
             │                                        ▲
             └────────── Chat History ────────────────┘

    MEMORY vs. RETRIEVAL (key distinction for learners):
    - RETRIEVAL answers "what do the docs say?" by searching FAISS.
    - MEMORY answers "what did WE say?" by reading past conversation turns.
    Both are fed into the LLM prompt on every query.

    RunnableWithMessageHistory wraps the chain so that it automatically:
      1. Loads past messages from ChatMessageHistory for the session.
      2. Appends the new Human + AI messages after each call.
    """
    # ── Build the Local LLM ──────────────────────────────────────────────────
    # User's OpenAI key has insufficient quota. We use a free local model
    # (google/flan-t5-base) via transformers pipeline for true offline execution.
    print("\n[CHAIN] Initialising Local LLM (google/flan-t5-base)...")
    print("[CHAIN] (This downloads ~990 MB on the first run — please wait...)")
    
    from transformers import pipeline
    from langchain_huggingface import HuggingFacePipeline

    try:
        pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=100
        )
        llm = HuggingFacePipeline(pipeline=pipe)
    except Exception as e:
        print(f"\n❌ Error loading local LLM: {e}")
        print("Please ensure you have internet access for the initial download.")
        return None, None, None

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    # ── System prompt ──────────────────────────────────────────────────────
    # {chat_history} will be filled by RunnableWithMessageHistory.
    # {context}      will be filled by the retriever's output.
    # {question}     is the current user query.
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant that answers questions based ONLY on the "
         "provided context. If the answer is not present in the retrieved context, "
         "reply: 'I don't know.'\n\n"
         "Context:\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    # ── Helper: format retrieved document objects into plain text ──────────
    def format_docs(docs: list[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    # ── LCEL chain (without history wrapping) ──────────────────────────────
    rag_chain = (
        RunnablePassthrough.assign(
            context=RunnableLambda(lambda x: format_docs(retriever.invoke(x["question"])))
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    # ── In-memory session store ─────────────────────────────────────────────
    # A dict mapping session_id → ChatMessageHistory.
    session_store: dict[str, ChatMessageHistory] = {}

    def get_session_history(session_id: str) -> ChatMessageHistory:
        if session_id not in session_store:
            session_store[session_id] = ChatMessageHistory()
        return session_store[session_id]

    # ── Wrap chain with automatic message history management ───────────────
    chain_with_history = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    print("[CHAIN] RAG chain with conversational memory ready.")
    return chain_with_history, retriever, session_store


# ===========================================================
# BONUS — STORE CONVERSATION TURN BACK INTO VECTOR STORE
# ===========================================================
def store_chat_in_vectorstore(
    vectorstore: FAISS,
    question: str,
    answer: str,
) -> None:
    """
    BONUS FEATURE: After each turn, store the Q&A pair as a new document
    in the FAISS index. This means future queries can retrieve past
    conversations as additional context — useful in long sessions.
    """
    turn_text = f"User asked: {question}\nAssistant answered: {answer}"
    turn_doc = Document(
        page_content=turn_text,
        metadata={"source": "conversation_history"},
    )
    # add_documents() re-embeds the text and inserts it into the live index.
    vectorstore.add_documents([turn_doc])


# ===========================================================
# STEP 5 — INTERACTIVE CLI CHAT LOOP
# ===========================================================
def chat_loop(chain_with_history, retriever, vectorstore: FAISS) -> None:
    """
    Multi-turn conversational CLI interface.

    On each turn:
      1. Embed the query → FAISS retrieves top-k chunks.
      2. LLM reads: system prompt + context chunks + chat history + query.
      3. LLM produces a grounded answer.
      4. We print the answer AND the retrieved chunks (BONUS).
      5. The Q&A pair is stored back into FAISS (BONUS).
      6. RunnableWithMessageHistory saves this turn automatically.
    """
    SESSION_ID = "main_session"   # single session for this CLI run

    print("\n" + "═" * 60)
    print("  🤖  RAG Chatbot with Conversational Memory  ")
    print("  📚  Knowledge base loaded | Type 'exit' to quit")
    print("═" * 60 + "\n")

    while True:
        # ── Get user input ─────────────────────────────────────
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        if not query:
            continue

        if query.lower() in ("exit", "quit", "bye"):
            print("\nGoodbye! 👋")
            break

        # ── Retrieve relevant chunks FIRST so we can display them ─────────
        # We call the retriever directly here (it will also be called
        # inside the chain, but we need the Document objects for display).
        source_docs = retriever.invoke(query)

        # ── Run the RAG chain with history ────────────────────────────────
        # config["configurable"]["session_id"] tells RunnableWithMessageHistory
        # which ChatMessageHistory object to use.
        answer = chain_with_history.invoke(
            {"question": query},
            config={"configurable": {"session_id": SESSION_ID}},
        )

        # ── Print the answer ───────────────────────────────────
        print(f"\n🤖 Bot: {answer}\n")

        # ── BONUS: Print retrieved chunks ──────────────────────
        print(f"  🔍 Retrieved {len(source_docs)} chunk(s) for this query:")
        print("  " + "─" * 54)
        for i, doc in enumerate(source_docs, start=1):
            source = doc.metadata.get("source", "unknown")
            preview = doc.page_content[:200].replace("\n", " ")
            print(f"  [{i}] Source: {os.path.basename(source)}")
            print(f"       Preview: {preview}...")
        print()

        # ── BONUS: Store this turn in the vector store ──────────
        store_chat_in_vectorstore(vectorstore, query, answer)


# ===========================================================
# MAIN ENTRY POINT
# ===========================================================
def main():
    """
    Orchestrates the full RAG pipeline:
      load → split → embed → build chain → chat
    """
    print("\n" + "═" * 60)
    print("  RAG CHATBOT — Starting Up  (LangChain 1.x / LCEL)")
    print("═" * 60)

    # Step 1: Load raw documents from disk
    documents = load_documents(DATA_FOLDER)

    # Step 2: Split into overlapping chunks for better retrieval
    chunks = split_documents(documents)

    # Step 3: Embed chunks and build FAISS vector store
    vectorstore, embeddings = create_vectorstore(chunks)

    # Step 4: Build the conversational RAG chain (LCEL)
    chain_with_history, retriever, session_store = build_rag_chain(vectorstore, embeddings)

    if chain_with_history is None:
        print("\n[ERROR] Failed to initialize the local LLM. Exiting.")
        return

    print("\n[READY] All systems go! Entering chat loop.\n")

    # Step 5: Start the interactive CLI loop
    chat_loop(chain_with_history, retriever, vectorstore)


if __name__ == "__main__":
    main()
