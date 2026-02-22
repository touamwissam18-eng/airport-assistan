from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

import config

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


# ------------------------------------------------
# Ingestion 
# ------------------------------------------------

@dataclass(frozen=True)
class IngestionStats:
    pdf_count: int
    page_count: int


def find_pdfs(data_path: str) -> List[Path]:
   
    data_dir = Path(data_path)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable: {data_dir.resolve()}")

    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"Aucun fichier .pdf trouvé dans: {data_dir.resolve()}\n"
            f" Mets au moins un PDF dans le dossier data/ puis réessaie."
        )

    return pdfs


def load_pdf_pages(pdf_path: Path) -> List[Document]:
    
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    
    for d in pages:
        d.metadata["source"] = pdf_path.name  

    return pages


def load_all_documents(data_path: str) -> tuple[List[Document], IngestionStats]:
   
    pdf_files = find_pdfs(data_path)

    all_docs: List[Document] = []
    for pdf in pdf_files:
        all_docs.extend(load_pdf_pages(pdf))

    stats = IngestionStats(pdf_count=len(pdf_files), page_count=len(all_docs))
    return all_docs, stats

#TEST

def main_loader_only() -> None:
    docs, stats = load_all_documents(config.DATA_PATH)

    print("LOADER OK")
    print(f"- PDFs trouvés: {stats.pdf_count}")
    print(f"- Pages (Documents) chargées: {stats.page_count}")

   
    first = docs[0]
    print("\n--- Exemple metadata (doc 0) ---")
    print(first.metadata)
    print("\n--- Début texte (doc 0) ---")
    print(first.page_content[:300])

# ------------------------------------------------
# Chunking 
# ------------------------------------------------

def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
   
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être strictement inférieur à chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(docs)
    return chunks


#TEST

def main_loader_then_chunking() -> None:
    docs, stats = load_all_documents(config.DATA_PATH)

    chunks = chunk_documents(
        docs=docs,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )

    print("CHUNKING OK")
    print(f"- PDFs: {stats.pdf_count}")
    print(f"- Pages: {stats.page_count}")
    print(f"- Chunks: {len(chunks)}")

   
    c0 = chunks[0]
    print("\n--- Chunk 0 metadata ---")
    print(c0.metadata)
    print("\n--- Chunk 0 (début) ---")
    print(c0.page_content[:350])

   
    if len(chunks) > 1:
        c1 = chunks[1]
        overlap = config.CHUNK_OVERLAP
        print("\n--- Vérification overlap (fin chunk0 vs début chunk1) ---")
        print("Fin chunk0:")
        print(c0.page_content[-overlap:])
        print("\nDébut chunk1:")
        print(c1.page_content[:overlap])

# ------------------------------------------------
# Embeddings 
# ------------------------------------------------

def create_embeddings_model(model_name: str) -> OllamaEmbeddings:
    
    return OllamaEmbeddings(model=model_name)

#TEST
def main_loader_chunking_then_embedding_test() -> None:
    docs, stats = load_all_documents(config.DATA_PATH)

    chunks = chunk_documents(
        docs=docs,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )

    emb = create_embeddings_model(config.EMBEDDING_MODEL)

 
    text = chunks[0].page_content
    vec = emb.embed_query(text)

    print(" EMBEDDING OK")
    print(f"- PDFs: {stats.pdf_count}")
    print(f"- Pages: {stats.page_count}")
    print(f"- Chunks: {len(chunks)}")
    print(f"- Dimension vecteur: {len(vec)}")
    print(f"- Début vecteur: {vec[:8]}")

# ------------------------------------------------
# Chroma Vector Database
# ------------------------------------------------

def create_vector_db(chunks: list[Document], embedding_model) -> Chroma:
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=config.VECTOR_DB_PATH,
        collection_name="airport_docs"
    )

    return db


#TEST
def main_full_ingestion() -> None:
    docs, stats = load_all_documents(config.DATA_PATH)

    chunks = chunk_documents(
        docs,
        config.CHUNK_SIZE,
        config.CHUNK_OVERLAP
    )

    emb_model = create_embeddings_model(config.EMBEDDING_MODEL)

    db = create_vector_db(chunks, emb_model)

    print(" VECTOR DB CRÉÉE")
    print(f"- PDFs: {stats.pdf_count}")
    print(f"- Pages: {stats.page_count}")
    print(f"- Chunks: {len(chunks)}")
    print(f"- DB stockée dans: {config.VECTOR_DB_PATH}")

#TEST
def load_vector_db() -> Chroma:
    emb_model = create_embeddings_model(config.EMBEDDING_MODEL)

    db = Chroma(
        persist_directory=config.VECTOR_DB_PATH,
        collection_name="airport_docs",
        embedding_function=emb_model,
    )
    return db

#TEST

def test_similarity_search(query: str, k: int = 3) -> None:
    db = load_vector_db()
    results = db.similarity_search(query, k=k)

    print("similarity_search OK")
    print(f"Question: {query}")
    print(f"Top K: {k}")

    for i, doc in enumerate(results, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")
        print(f"\n--- Résultat {i} | source={source} page={page} ---")
        print(doc.page_content[:350])


if __name__ == "__main__":
   main_full_ingestion()
