# RAG Personal Resource Assistant

A **Retrieval Augmented Generation (RAG)** system that lets you ask natural language questions over your own PDF documents. Built with LangChain, Cohere, and ChromaDB — this project indexes research papers into a local vector database and uses an LLM to generate accurate, context-grounded answers.

---

## What is RAG and Why Does it Exist?

Large Language Models (LLMs) are trained on general internet text up to a knowledge cutoff date. They don't know about your private documents, domain-specific papers, or internal company data.

**RAG solves this** by retrieving the most relevant passages from your documents and feeding them as context to the LLM before it generates an answer.

```
Without RAG:   Question ──► LLM ──► Answer (from training memory only, may hallucinate)

With RAG:      Question ──► Search your docs ──► Relevant passage
                                                         +
                                                   Question ──► LLM ──► Accurate Answer
```

The LLM never guesses — it reads the right passage from your documents first, then answers.

---

## System Architecture

```mermaid
flowchart LR
    subgraph KB["Knowledge Base"]
        P1["Transformers paper\n1706.03762v7.pdf"]
        P2["YOLO paper\n1506.02640v5.pdf"]
    end

    subgraph INGEST["Indexing Pipeline (run once)"]
        EX["pdfminer\nText extraction"]
        CH["RecursiveCharacterTextSplitter\nChunking"]
        EM["CohereEmbeddings\nembed-english-v3.0"]
        DB[("ChromaDB\nVector Store")]
    end

    subgraph QUERY["Query Pipeline (every request)"]
        Q["User Question"]
        RT["Retriever\nSimilarity search"]
        PR["ChatPromptTemplate\nContext + Question"]
        LM["ChatCohere\ncommand-r-plus-08-2024"]
        AN["Answer"]
    end

    KB --> EX --> CH --> EM --> DB
    Q --> RT
    DB --> RT
    RT --> PR
    Q --> PR
    PR --> LM --> AN
```

---

## Tools & Technologies

### LangChain

LangChain is the **orchestration framework** that connects all components into a single pipeline. It provides:

- `ChatPromptTemplate` — defines the prompt structure with dynamic placeholders for `{context}` and `{question}`
- `RunnableParallel` — runs the retriever and passthrough simultaneously on the same input
- `RunnablePassthrough` — forwards the original question unchanged through the pipeline
- `StrOutputParser` — converts the LLM's response object into a plain string
- The `|` pipe operator — chains components so the output of each step becomes the input of the next

Without LangChain, you'd have to manually wire each component, handle batching, and implement streaming yourself.

---

### Cohere

Cohere is used for **two distinct roles** in this project:

| Role | Model | Purpose |
|---|---|---|
| Embeddings | `embed-english-v3.0` | Converts text → 1024-dimensional vectors |
| LLM | `command-r-plus-08-2024` | Reads context + generates the final answer |

`temperature=0` on the LLM ensures fully deterministic, consistent outputs — ideal for factual Q&A over documents.

---

### ChromaDB

ChromaDB is the **vector database** that stores and searches your document chunks. Key properties:

- Stores both the vector (numbers) and the original text together
- Persists to disk — you only need to index your PDFs once
- Uses **cosine similarity** to find the most relevant chunks for any query
- Returns a relevance score alongside each result so you can filter low-quality matches

---

### pdfminer

`pdfminer.six` is a Python library for **extracting raw text from PDF files**. It handles:

- Multi-column layouts
- Mixed fonts and special characters
- Tables and headers
- Page numbers and footnotes

After extraction, newlines from PDF line-wrapping are removed by joining on spaces, turning the document into a single clean string ready for chunking.

---

### Embeddings (Core Concept)

An embedding converts any piece of text into a fixed-length list of numbers (a vector) that captures its **semantic meaning**:

```
"The transformer uses attention"      →  [0.12, -0.45, 0.87, ...]  ← 1024 numbers
"Attention mechanism in neural nets"  →  [0.11, -0.43, 0.85, ...]  ← very similar!
"Chocolate cake recipe"               →  [0.92,  0.21, -0.54, ...]  ← very different
```

Similar meaning → similar vectors → close together in vector space. This is how ChromaDB finds relevant passages without needing exact keyword matches — it understands *meaning*, not just words.

---

## How It Works — Step by Step

### Phase 1: Document Ingestion (Run Once)

```mermaid
flowchart TD
    A["PDF file\n1706.03762v7.pdf"] --> B["extract_text_pdf_miner()\nraw text string"]
    B --> C["Clean text\njoin splitlines into one string"]
    C --> D["RecursiveCharacterTextSplitter\nchunk_size=2048 · chunk_overlap=512"]
    D --> E1["Document\npage_content: chunk 1\nmetadata: source=pdf_name"]
    D --> E2["Document\npage_content: chunk 2\nmetadata: source=pdf_name"]
    D --> EN["Document\npage_content: chunk N\nmetadata: source=pdf_name"]
    E1 & E2 & EN --> F["CohereEmbeddings\nconvert each chunk → 1024-dim vector"]
    F --> G["Chroma.from_documents()\nsave vectors + text to /content/chroma_db"]
```

**Why chunking?** You cannot embed an entire 15-page paper as a single vector — that loses all granularity. Each chunk must represent a focused, searchable idea.

**Why 512-character overlap?** Ensures context at chunk boundaries is never lost. If a key sentence starts near the end of chunk 1, it is fully captured in both chunk 1 and chunk 2.

**RecursiveCharacterTextSplitter** splits intelligently — it first tries paragraph breaks, then sentence breaks, then word breaks, and only splits mid-word as a last resort. This preserves natural language boundaries.

---

### Phase 2: Query Pipeline (Every Request)

```mermaid
flowchart TD
    IN["User input\n'What is YOLO?'"] --> PAR

    subgraph PAR["RunnableParallel — runs both simultaneously"]
        RET["vectordb.as_retriever()\nembeds question → searches ChromaDB\nreturns top-k matching chunks"]
        PASS["RunnablePassthrough()\npasses original question unchanged"]
    end

    PAR --> DICT["{'context': top-k chunks, 'question': 'What is YOLO?'}"]
    DICT --> PROMPT["ChatPromptTemplate\nAnswer the question below using the context:\nContext: {context}\nQuestion: {question}\nAnswer:"]
    PROMPT --> LLM["ChatCohere\ncommand-r-plus-08-2024 · temperature=0"]
    LLM --> PARSER["StrOutputParser\nextracts plain text from AIMessage"]
    PARSER --> OUT["'YOLO (You Only Look Once) is a real-time\nobject detection system...'"]
```

**`RunnableParallel`** is the key to RAG. It runs the retriever and passthrough at the same time, then merges results into a dictionary. The prompt template fills `{context}` with the retrieved chunks and `{question}` with the original query.

**`vectordb.as_retriever()`** internally:
1. Embeds the question using the same Cohere model
2. Computes cosine similarity between the question vector and all stored chunk vectors
3. Returns the top-k most similar chunks as context

---

## Project Structure

```
├── RAG_Personal_Resource_Assistant.ipynb    # Main notebook
├── requirements.txt                         # Python dependencies
├── README.md
└── chroma_db/                               # ChromaDB vector store (generated after indexing)
    ├── chroma.sqlite3
    └── ...
```

---

## Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/rag-personal-resource-assistant.git
cd rag-personal-resource-assistant
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Get a Cohere API key**

Sign up for a free key at [dashboard.cohere.com](https://dashboard.cohere.com). If running on Google Colab, add it as a secret named `COHERE_KEY`.

If running locally:
```python
import os
os.environ["COHERE_API_KEY"] = "your_api_key_here"
```

**4. Run the notebook top to bottom**

The notebook will automatically download the two research papers, index them into ChromaDB, and set up the query chain.

---

## Usage

### Single question — `.invoke()`

```python
response = chain.invoke("What is YOLO?")
print(response)
```

Passes one question through the full pipeline and waits for the complete answer.

---

### Multiple questions — `.batch()`

```python
responses = chain.batch([
    "What is the Transformer architecture?",
    "How is YOLO different from Transformers?"
])

for response in responses:
    print(response)
    print()
```

Processes all questions **in parallel** — significantly faster than calling `.invoke()` multiple times in a loop.

---

### Streaming — `.stream()`

```python
for chunk in chain.stream("What are the 3 vectors in Transformer architecture?"):
    print(chunk, flush=True, end="")
```

Prints the answer **token by token** as it is generated — ideal for building chat interfaces where you want the user to see the response appear in real time rather than waiting for the full output.

---

## Configuration

| Parameter | Value | Description |
|---|---|---|
| `chunk_size` | 2048 | Maximum characters per document chunk |
| `chunk_overlap` | 512 | Overlap between consecutive chunks to avoid boundary loss |
| `embedding model` | `embed-english-v3.0` | Cohere model for converting text to 1024-dim vectors |
| `llm model` | `command-r-plus-08-2024` | Cohere's most capable generation model |
| `temperature` | 0 | Deterministic output — same question always gives same answer |
| `persist_directory` | `/content/chroma_db` | Where ChromaDB saves the vector index to disk |

---

## Using Your Own PDFs

Replace the `wget` download commands with your own files:

```python
pdf_files = [
    "/content/your_document_1.pdf",
    "/content/your_document_2.pdf",
]

for pdf_name in pdf_files:
    with open(pdf_name, 'rb') as f:
        text = extract_text_pdf_miner(f)
        cleaned_text = " ".join(text.split("\n"))
        docs = []
        for chunk in splitter.split_text(cleaned_text):
            docs.append(Document(page_content=chunk, metadata={"source": pdf_name}))
    Chroma.from_documents(documents=docs, persist_directory=persist_directory, embedding=embedding)
```

Then ask any question about your documents through the same chain.

---

## Limitations

- The system retrieves top-k chunks by cosine similarity — if your question is vague, retrieved chunks may not be perfectly relevant
- `embed-english-v3.0` works best for English-language documents
- ChromaDB is a local vector store — for production use consider Pinecone, Weaviate, or pgvector
- The LLM can only answer based on retrieved context — questions outside the document scope may return limited answers

---

## References

- [LangChain Documentation](https://docs.langchain.com)
- [Cohere API Reference](https://docs.cohere.com)
- [ChromaDB Documentation](https://docs.trychroma.com)
- [Attention Is All You Need — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)
- [You Only Look Once — Redmon et al., 2015](https://arxiv.org/abs/1506.02640)
- [RAG — Lewis et al., 2020](https://arxiv.org/abs/2005.11401)

---

## Author

Built as part of a Gen AI learning journey, exploring retrieval augmented generation for question-answering over private document collections.
