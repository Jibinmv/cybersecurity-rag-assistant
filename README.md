# 🛡️ Cybersecurity RAG Assistant

### A Local AI-Powered Cybersecurity Knowledge Assistant Using Retrieval-Augmented Generation

An intelligent, locally running question-answering system that retrieves relevant information from cybersecurity PDF documents and generates context-aware answers using Large Language Models (LLMs).

Built with **Python, FAISS, Sentence Transformers, Ollama and Llama 3.2**, this project demonstrates an end-to-end Retrieval-Augmented Generation (RAG) pipeline without requiring paid LLM APIs.

---

## 📌 Overview

The Cybersecurity RAG Assistant allows users to interact with cybersecurity documentation through natural-language questions.

Instead of searching through lengthy PDF documents manually, users can ask questions and receive answers generated from relevant document passages.

The application uses semantic search to retrieve relevant text chunks from a FAISS vector database and provides the retrieved context to a locally running LLM through Ollama.

The initial implementation uses the **Offenso Cybersecurity Handbook** as its source document.

## ✨ Features

- **PDF Text Extraction:** Extracts document content using PyMuPDF.
- **Intelligent Text Chunking:** Splits extracted PDF content into smaller overlapping text segments.
- **Embedding Generation:** Converts text chunks into numerical vector representations using Sentence Transformers.
- **Vector Database:** Stores and searches document embeddings using FAISS.
- **Semantic Search:** Retrieves relevant document passages based on the meaning of user questions.
- **Local LLM Integration:** Uses Ollama to run Llama 3.2 locally.
- **Context-Aware Answers:** Generates responses using retrieved document content.
- **Source References:** Displays retrieved chunk information and original PDF page numbers.
- **Interactive Terminal:** Supports continuous question-answering sessions.
- **Database Statistics:** Displays vector database information through the terminal.

## 🏗️ System Architecture

```text
                  SOURCE PDF
                      |
                      v
               PDF TEXT EXTRACTION
                   PyMuPDF
                      |
                      v
                 TEXT CHUNKING
                      |
                      v
              EMBEDDING GENERATION
           Sentence Transformers
                      |
                      v
               FAISS VECTOR DB
               + chunks.json
                      |
                      |
          USER ENTERS A QUESTION
                      |
                      v
              QUESTION EMBEDDING
                      |
                      v
              FAISS SIMILARITY
                  SEARCH
                      |
                      v
             TOP-K CHUNKS RETRIEVAL
                      |
                      v
             CONTEXT + USER QUERY
                      |
                      v
               OLLAMA LOCAL LLM
                 Llama 3.2
                      |
                      v
              GENERATED ANSWER
                      |
                      v
          ANSWER + SOURCE PAGE NUMBERS
```

## ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS CPU | Vector similarity search |
| NumPy | Numerical computations |
| JSON | Chunk and metadata storage |
| Ollama | Local LLM execution |
| Llama 3.2 1B | Answer generation |

## 📂 Project Structure

```text
cybersecurity-rag-assistant/
│
├── data/
│   └── .gitkeep
│
├── vectorstore/
│   └── .gitkeep
│
├── ingest.py
├── RAG.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Generated files:**

```text
data/
    Offenso-Handbook.pdf

vectorstore/
    index.faiss
    chunks.json
```

The source PDF and generated vector database are kept locally rather than committed to GitHub.

## 🚀 Getting Started

### 1. Prerequisites

Make sure you have installed:

- Python 3.11 or later
- Git
- Ollama
- Visual Studio Code (recommended)

### 2. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/cybersecurity-rag-assistant.git

cd cybersecurity-rag-assistant
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the local LLM

Install Ollama from:

https://ollama.com/download

Download Llama 3.2 1B:

```bash
ollama pull llama3.2:1b
```

Verify the installation:

```bash
ollama list
```

### 6. Add your source PDF

Place your authorized cybersecurity PDF inside:

```text
data/Offenso-Handbook.pdf
```

The original source document is not included in this repository.

### 7. Generate the vector database

Run:

```bash
python ingest.py
```

This process:

1. Extracts text from the PDF.
2. Divides the text into chunks.
3. Generates embeddings.
4. Creates the FAISS vector index.
5. Saves the text chunks and metadata in JSON.

### 8. Start the RAG chatbot

Make sure Ollama is running.

Execute:

```bash
python RAG.py
```

The interactive terminal will start.

## 💬 Example Usage

```text
CYBERSECURITY RAG CHATBOT

RAG System Ready! Ask me questions about your PDF.

Commands:
  info - Database statistics
  bye  - Exit chatbot

Your question: What is ethical hacking?

Searching and generating answer...

Found 3 relevant chunks:

Chunk 1: Score 0.824 (Page 42)
Chunk 2: Score 0.791 (Page 43)
Chunk 3: Score 0.752 (Page 41)

Answer:

Ethical hacking is an authorized security
testing process used to identify weaknesses
in computer systems and applications.

Sources: PDF Pages 42, 43
```

*Illustrative output. Actual answers, similarity scores and page numbers depend on the source PDF and retrieval results.*

## 📊 Initial Implementation Results

The initial ingestion of the Offenso Cybersecurity Handbook produced:

| Metric | Result |
|---|---:|
| Extracted PDF pages | 203 |
| Generated text chunks | 237 |
| Generated embeddings | 237 |
| Embedding dimensions | 384 |
| Retrieval strategy | FAISS similarity search |
| Retrieved chunks per query | 3 |

These results describe the initial test document and configuration.

## 🔍 How RAG Works

The application follows three main stages:

### 1. Retrieval

The user's question is converted into an embedding. FAISS searches the vector database and retrieves the most relevant document chunks.

### 2. Augmentation

The retrieved text chunks are combined with the original question to construct a context-rich prompt.

### 3. Generation

Ollama runs Llama 3.2 locally and generates an answer using the supplied context.

## 🔒 Privacy and Local Execution

- No paid OpenAI API key is required.
- Document processing runs locally.
- Embeddings are generated locally after the model is downloaded.
- Vector search is performed locally.
- LLM inference is performed locally through Ollama.

Initial model downloads require an internet connection. Once the required models are downloaded, the core question-answering workflow can run offline.

## 🛣️ Future Improvements

Planned enhancements:

- [ ] Streamlit-based web interface.
- [ ] Multiple PDF upload and document management.
- [ ] Advanced recursive text chunking.
- [ ] Hybrid search using BM25 and FAISS.
- [ ] Cross-encoder reranking.
- [ ] Conversation memory and follow-up questions.
- [ ] Improved source citations.
- [ ] Retrieval relevance thresholds and hallucination handling.
- [ ] Response-time monitoring and analytics.
- [ ] RAG evaluation using Precision@K, Recall@K and MRR.

## 🎯 Project Objectives

- Explore Retrieval-Augmented Generation architectures.
- Implement semantic document retrieval.
- Integrate locally hosted Large Language Models.
- Develop a privacy-conscious document question-answering system.
- Understand the complete PDF-to-LLM processing pipeline.

## 🤝 Contributions

Contributions, suggestions and improvements are welcome.

Feel free to fork the repository and submit a pull request.

## 📄 License

This project is intended for educational and research purposes.

A suitable open-source license can be added after confirming the licensing of all code and dependencies. Source-document copyright remains with its respective owner.

---

**Built with Python, FAISS, Sentence Transformers and Ollama.**
