# RAG — Data Extraction with LLMs

A Retrieval-Augmented Generation (RAG) pipeline that extracts information from PDF documents using **Groq (Llama 3.3 70B)** as the LLM and **HuggingFace embeddings** for semantic search.

---

## What is RAG?

RAG is a technique that combines **document retrieval** with **LLM generation**:

```
PDF -> Split into chunks -> Embed chunks -> Store in Vector DB
                                                |
User Question -> Embed question -> Find similar chunks -> LLM generates answer
```

---

## Project Structure

```
RAG_LLMS/
|
├── data/
│   └── Oppenheimer-2006-Applied_Cognitive_Psychology.pdf
|
├── vectorstore_chroma/        # Persistent ChromaDB vector store
|
├── data_extraction_llms.ipynb # Main notebook
├── .env                       # API keys (not committed)
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Component | Tool |
|---|---|
| LLM | Groq — `llama-3.3-70b-versatile` |
| Embeddings | HuggingFace — `all-MiniLM-L6-v2` |
| Vector Store | ChromaDB (local, persistent) |
| PDF Loader | LangChain `PyPDFLoader` |
| Text Splitter | `RecursiveCharacterTextSplitter` |
| Framework | LangChain + LCEL |

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/rag-llms.git
cd rag-llms
```

### 2. Create and activate a virtual environment
```bash
python -m venv rag-env

# Windows
rag-env\Scripts\activate

# Mac/Linux
source rag-env/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
Create a `.env` file in the root directory:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get your free Groq API key at [console.groq.com](https://console.groq.com)

---

## Requirements

```txt
langchain
langchain-community
langchain-text-splitters
langchain-groq
langchain-huggingface
sentence-transformers
chromadb
pypdf
python-dotenv
pandas
streamlit
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## Pipeline Steps

### 1. Load PDF
```python
loader = PyPDFLoader('data/your_document.pdf')
pages = loader.load()
```

### 2. Split into chunks
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " "]
)
chunks = text_splitter.split_documents(pages)
```

### 3. Create embeddings and store in ChromaDB
```python
embedding_func = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = create_vectorstore(chunks, embedding_func, "vectorstore_chroma")
```
> Duplicate chunks are prevented using `uuid5` — same content always generates the same ID, so ChromaDB never stores the same chunk twice across runs.

### 4. Retrieve relevant chunks
```python
retriever = vectorstore.as_retriever(search_type="similarity")
relevant_chunks = retriever.invoke("Your question here")
```

### 5. Generate answer with Groq LLM
```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_template
    | llm
)
answer = rag_chain.invoke("What is the title of this paper?")
```

---

## Duplicate Prevention

ChromaDB is persistent — running the pipeline multiple times would normally store duplicate chunks. This is solved by:

1. Generating a **deterministic UUID** for each chunk based on its content
2. Checking existing IDs in ChromaDB before adding
3. Only inserting chunks with **new IDs**

```python
ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content)) for doc in chunks]
existing_ids = set(vectorstore.get()["ids"])
# Only add chunks not already in the DB
```

---

## Key Design Decisions

- **Groq over OpenAI** — Groq provides free access to powerful open-source models like Llama 3.3 70B with extremely fast inference
- **HuggingFace Embeddings** — Free, local, no API key required. Runs directly on your machine
- **ChromaDB** — Lightweight local vector database, no cloud setup needed
- **chunk_overlap=200** — Ensures context is not lost at chunk boundaries

---

## Known Limitations

- The model may confuse the **journal name** ("APPLIED COGNITIVE PSYCHOLOGY") with the paper title — fixed by improving the prompt template
- ChromaDB's `.persist()` method is **deprecated** in versions >= 0.4.0 — persistence is now automatic
- HuggingFace models are downloaded on first run — requires internet connection initially

---

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key from console.groq.com |

---

## Acknowledgements

- [LangChain](https://python.langchain.com/) — LLM framework
- [Groq](https://console.groq.com/) — Free LLM inference
- [HuggingFace](https://huggingface.co/) — Free embedding models
- [ChromaDB](https://www.trychroma.com/) — Local vector database
