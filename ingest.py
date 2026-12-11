
import os
import json
import fitz
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

PDF_PATH = "data/Offenso-Handbook.pdf"

VECTOR_DIR = "vectorstore"

CHUNK_SIZE = 2400
CHUNK_OVERLAP = 400

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------
# 1. EXTRACT TEXT FROM PDF
# ---------------------------------------

def extract_pdf(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    document = fitz.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text").strip()

        if text:

            pages.append({
                "page": page_number,
                "text": text
            })

    document.close()

    return pages


# ---------------------------------------
# 2. SPLIT TEXT INTO CHUNKS
# ---------------------------------------

def split_text(text):

    chunks = []

    start = 0

    while start < len(text):

        end = min(
            start + CHUNK_SIZE,
            len(text)
        )

        if end < len(text):

            # Prefer ending at a paragraph boundary
            boundary = text.rfind(
                "\n",
                start + CHUNK_SIZE // 2,
                end
            )

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(
            start + 1,
            end - CHUNK_OVERLAP
        )

    return chunks


# ---------------------------------------
# 3. PROCESS PDF PAGES
# ---------------------------------------

def create_chunks(pages):

    all_chunks = []

    for page_data in pages:

        page_chunks = split_text(
            page_data["text"]
        )

        for chunk in page_chunks:

            all_chunks.append({

                "text": chunk,

                "page": page_data["page"]

            })

    return all_chunks


# ---------------------------------------
# 4. GENERATE EMBEDDINGS
# ---------------------------------------

def create_embeddings(chunks):

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("\nGenerating embeddings...")

    embeddings = model.encode(

        texts,

        batch_size=16,

        show_progress_bar=True,

        convert_to_numpy=True,

        normalize_embeddings=True

    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    return embeddings


# ---------------------------------------
# 5. CREATE FAISS DATABASE
# ---------------------------------------

def save_vector_database(chunks, embeddings):

    os.makedirs(
        VECTOR_DIR,
        exist_ok=True
    )

    dimension = embeddings.shape[1]

    # Inner product on normalized vectors
    # gives cosine similarity

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    faiss.write_index(

        index,

        os.path.join(
            VECTOR_DIR,
            "index.faiss"
        )

    )

    with open(

        os.path.join(
            VECTOR_DIR,
            "chunks.json"
        ),

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nVector database saved successfully!")


# ---------------------------------------
# MAIN FUNCTION
# ---------------------------------------

def main():

    print("=" * 65)

    print("       CYBERSECURITY RAG - PDF INGESTION")

    print("=" * 65)

    print("\nExtracting PDF text...")

    pages = extract_pdf(PDF_PATH)

    print("Total extracted pages:", len(pages))

    print("\nCreating text chunks...")

    chunks = create_chunks(pages)

    print("Total chunks:", len(chunks))

    if not chunks:
        raise ValueError(
            "No text was extracted from the PDF."
        )

    print("\nGenerating embeddings...")

    embeddings = create_embeddings(chunks)

    print("\nEmbedding shape:", embeddings.shape)

    print("\nCreating FAISS vector database...")

    save_vector_database(
        chunks,
        embeddings
    )

    print("\n" + "=" * 65)

    print("       INGESTION COMPLETED SUCCESSFULLY")

    print("=" * 65)

    print("Pages:", len(pages))

    print("Chunks:", len(chunks))

    print("Vectors:", embeddings.shape[0])

    print("Vector dimensions:", embeddings.shape[1])

    print("\nSaved files:")

    print("vectorstore/index.faiss")

    print("vectorstore/chunks.json")


if __name__ == "__main__":

    main()
