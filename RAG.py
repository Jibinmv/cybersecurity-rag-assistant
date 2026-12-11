
import os
import json
import faiss
import numpy as np
import ollama

from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

VECTOR_DIR = "vectorstore"

INDEX_PATH = os.path.join(VECTOR_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(VECTOR_DIR, "chunks.json")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2:1b"

TOP_K = 3


# ==========================================
# RAG SYSTEM
# ==========================================

class CybersecurityRAG:

    def __init__(self):

        print("\nLoading embedding model...")

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Loading FAISS database...")

        if not os.path.exists(INDEX_PATH):
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_PATH}"
            )

        if not os.path.exists(CHUNKS_PATH):
            raise FileNotFoundError(
                f"Chunks file not found: {CHUNKS_PATH}"
            )

        self.index = faiss.read_index(INDEX_PATH)

        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        # Support either a list or a dictionary
        if isinstance(self.chunks, dict):
            self.chunks = self.chunks.get(
                "chunks", self.chunks.get("documents", [])
            )

        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"Database mismatch! Vectors: {self.index.ntotal}, "
                f"Chunks: {len(self.chunks)}"
            )

        if self.index.d != 384:
            raise ValueError(
                f"Embedding dimension mismatch: {self.index.d}"
            )

        print(
            f"\nDatabase loaded: {len(self.chunks)} "
            f"chunks from your PDF"
        )

        print("RAG system initialized successfully!")

    # ======================================
    # GET CHUNK TEXT
    # ======================================

    def get_text(self, chunk):

        if isinstance(chunk, str):
            return chunk

        for key in ["text", "content", "chunk", "page_content"]:
            if key in chunk:
                return str(chunk[key])

        return str(chunk)

    # ======================================
    # GET PAGE NUMBER
    # ======================================

    def get_page(self, chunk):

        if not isinstance(chunk, dict):
            return "Unknown"

        for key in ["page", "page_number", "page_num"]:
            if key in chunk:
                return chunk[key]

        metadata = chunk.get("metadata", {})

        if isinstance(metadata, dict):
            return metadata.get(
                "page", metadata.get("page_number", "Unknown")
            )

        return "Unknown"

    # ======================================
    # RETRIEVAL
    # ======================================

    def retrieve(self, question):

        query_embedding = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            min(TOP_K, self.index.ntotal)
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            results.append({
                "text": self.get_text(self.chunks[idx]),
                "page": self.get_page(self.chunks[idx]),
                "score": float(score)
            })

        return results

    # ======================================
    # GENERATE ANSWER USING OLLAMA
    # ======================================

    def generate_answer(self, question, results):

        context = ""

        for i, item in enumerate(results, start=1):

            context += f"""
CHUNK {i}
PDF PAGE: {item['page']}
CONTENT:
{item['text']}

"""

        prompt = f"""
You are a helpful cybersecurity assistant.

Answer the user's question using ONLY the
provided PDF context.

RULES:

1. Use the PDF context as your primary source.
2. Do not invent information.
3. Explain concepts in simple English.
4. Give detailed answers when the context supports them.
5. If the answer is unavailable, clearly say:
   "The provided PDF does not contain enough
   information to answer this question."
6. Mention relevant PDF page numbers.
7. Do not confuse retrieved information with facts
   that are not present in the PDF.

PDF CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0.2,
                "num_ctx": 4096,
                "num_predict": 512
            }
        )

        return response["message"]["content"]

    # ======================================
    # DATABASE INFORMATION
    # ======================================

    def database_info(self):

        print("\n" + "=" * 65)
        print("DATABASE INFORMATION")
        print("=" * 65)

        print("Total chunks:", len(self.chunks))
        print("Total vectors:", self.index.ntotal)
        print("Vector dimensions:", self.index.d)
        print("Embedding model:", EMBEDDING_MODEL)
        print("LLM model:", LLM_MODEL)

        print("=" * 65)

    # ======================================
    # INTERACTIVE TERMINAL
    # ======================================

    def chat(self):

        print("\n" + "=" * 75)

        print("CYBERSECURITY RAG CHATBOT")

        print("=" * 75)

        print("\nRAG System Ready! Ask me questions about your PDF.")

        print("\nCommands:")
        print("  info  - Database statistics")
        print("  bye   - Exit chatbot")

        print("\n" + "=" * 75)

        while True:

            question = input(
                "\nYour question: "
            ).strip()

            if not question:
                continue

            if question.lower() in [
                "bye", "quit", "exit", "q"
            ]:

                print("\nThank you for using Cybersecurity RAG!")
                break

            if question.lower() == "info":

                self.database_info()
                continue

            try:

                print("\nSearching and generating answer...")

                # Retrieve relevant chunks
                results = self.retrieve(question)

                if not results:

                    print("No relevant chunks found.")
                    continue

                # Display retrieved chunks
                print(
                    f"\nFound {len(results)} relevant chunks:"
                )

                for i, item in enumerate(results, start=1):

                    print(
                        f"Chunk {i}: "
                        f"Score {item['score']:.3f} "
                        f"(Page {item['page']})"
                    )

                # Generate answer
                answer = self.generate_answer(
                    question,
                    results
                )

                print("\nAnswer:")
                print("-" * 65)
                print(answer)
                print("-" * 65)

                # Display source pages
                pages = sorted(
                    set(
                        str(item["page"])
                        for item in results
                    )
                )

                print(
                    "\nSources: PDF Page No : "
                    + ", ".join(pages)
                )

            except Exception as e:

                print(f"\nError: {e}")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    try:

        rag = CybersecurityRAG()

        rag.chat()

    except Exception as e:

        print("\nApplication Error:", e)
