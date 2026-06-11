# 🤖 RAG Chatbot with Conversational Memory

A fully functional **Retrieval-Augmented Generation (RAG)** chatbot built with
LangChain, FAISS, and HuggingFace Embeddings — designed as a clear, educational
implementation for learning how RAG pipelines work.

---

## 📁 Project Structure

```text
rag chatbot/
├── data/
│   ├── doc1.txt        ← Knowledge: LangChain overview
│   ├── doc2.txt        ← Knowledge: RAG concepts
│   └── doc3.txt        ← Knowledge: FAISS & vector databases
├── rag.py              ← Main chatbot script (single file)
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## 🚀 How to Run

### Step 1 — Activate your virtual environment

```powershell
cd "d:\rag chatbot"
.\venv\Scripts\activate
```

### Step 2 — Install dependencies

```powershell
pip install -r requirements.txt
```

> ⚠️ If you see an error like `ModuleNotFoundError: No module named 'langchain_huggingface'` or
> `ModuleNotFoundError: No module named 'transformers'`, it means the
> required packages weren’t installed (or your virtual environment isn’t
> activated). Running the previous command again or installing those
> packages manually will fix it:
>
> ```powershell
> pip install langchain-huggingface transformers
> ```


> **Note:** On first run, `sentence-transformers` and the local LLM (`google/flan-t5-base`) will download (~1 GB total). This only happens once. After that, the system runs 100% offline.

### Step 3 — Run the chatbot

```powershell
python rag.py
```

---

## 💬 Example Multi-Turn Conversation

```
═══════════════════════════════════════════════════════════
  RAG CHATBOT — Starting Up
═══════════════════════════════════════════════════════════

[LOADING]  Reading documents from folder: data
  ✔ Loaded: doc1.txt  (1021 chars)
  ✔ Loaded: doc2.txt  (987 chars)
  ✔ Loaded: doc3.txt  (1143 chars)
[LOADING]  Total documents loaded: 3

[SPLITTING] chunk_size=500, chunk_overlap=100
[SPLITTING] 3 document(s) → 12 chunks

[EMBEDDING] Loading model: sentence-transformers/all-MiniLM-L6-v2
[EMBEDDING] Encoding 12 chunks into vectors...
[EMBEDDING] Vector store built with 12 vectors.

[CHAIN]  Initialising LLM and memory...
[CHAIN]  RAG chain ready.

[READY]  All systems go! Entering chat loop.

════════════════════════════════════════════════════════════
  🤖  RAG Chatbot with Conversational Memory
  📚  Knowledge base loaded | Type 'exit' to quit
════════════════════════════════════════════════════════════

You: What is LangChain?

🤖 Bot: LangChain is an open-source framework designed to help developers
build applications powered by large language models (LLMs). It provides
modular components that can be chained together to create sophisticated
AI-powered pipelines, and it supports many LLM providers like OpenAI,
Anthropic, and HuggingFace through a consistent interface.

  🔍 Retrieved 3 chunk(s) for this query:
  ──────────────────────────────────────────────────────
  [1] Source: doc1.txt
       Preview: LangChain is an open-source framework designed to help
       developers build applications powered by large language models...
  [2] Source: doc1.txt
       Preview: LangChain also supports conversational memory. Memory
       components allow an LLM to retain context across multiple turns...
  [3] Source: doc2.txt
       Preview: Retrieval-Augmented Generation (RAG) is an AI architecture
       that improves the quality and factual accuracy of LLM responses...

You: Does it support memory?

🤖 Bot: Yes, LangChain supports conversational memory. Components like
ConversationBufferMemory store the full conversation history, while
ConversationSummaryMemory stores a summarized version to save tokens.
This allows the LLM to retain context across multiple turns of a
conversation.

You: What is the capital of France?

🤖 Bot: I don't know. The retrieved context does not contain information
about the capital of France.

You: exit

Goodbye! 👋
```

---

## 🧠 How the RAG Pipeline Works

```
                   ┌─────────────┐
                   │  Documents  │  (doc1.txt, doc2.txt, doc3.txt)
                   └──────┬──────┘
                          │ Split into chunks (500 chars, 100 overlap)
                          ▼
                   ┌─────────────┐
                   │  Embeddings │  (HuggingFace all-MiniLM-L6-v2)
                   └──────┬──────┘
                          │ Store as 384-dim vectors
                          ▼
                   ┌─────────────┐
                   │    FAISS    │  (in-memory vector database)
                   └──────┬──────┘
                          │
           ┌──────────────┼──────────────────────┐
           │              │                      │
    User Query     Chat History            top-k Chunks
           │              │                      │
           └──────────────▼──────────────────────┘
                          │
                   ┌──────▼──────┐
                   │  LLM (GPT)  │  gpt-4o-mini
                   └──────┬──────┘
                          │
                   ┌──────▼──────┐
                   │   Answer    |
                   └─────────────┘
```

| Stage | Tool | Purpose |
|-------|------|---------|
| Load | `TextLoader` | Read `.txt` files into `Document` objects |
| Split | `RecursiveCharacterTextSplitter` | Chunk docs for precise retrieval |
| Embed | `HuggingFaceEmbeddings` | Convert text → numeric vectors |
| Store | `FAISS` | Index and search embeddings efficiently |
| Chain | `ConversationalRetrievalChain` | Orchestrate retrieval + generation |
| Memory | `ConversationBufferMemory` | Remember previous conversation turns |

---

## ✨ Bonus Features Implemented

| Feature | Details |
|---------|---------|
| **Chunk display** | Retrieved chunks printed with source file + 200-char preview |
| **Chat injection** | Each Q&A turn stored back into FAISS for future context |
| **Stage logging** | `[LOADING]` → `[SPLITTING]` → `[EMBEDDING]` → `[CHAIN]` → `[READY]` |
| **Custom prompt** | "If the answer is not in the context, say you don't know" |
| **Clean functions** | `load_documents()`, `split_documents()`, `create_vectorstore()`, `build_rag_chain()`, `chat_loop()` |
