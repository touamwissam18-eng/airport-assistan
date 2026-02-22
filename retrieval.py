from __future__ import annotations

from dataclasses import dataclass
from typing import List

import config
from langchain_ollama import OllamaEmbeddings


from langchain_chroma import Chroma

from langchain_ollama import ChatOllama

# ------------------------------------------------
# Data structure
# ------------------------------------------------
@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page: int | str


# ------------------------------------------------
# Vector DB loading
# ------------------------------------------------
def load_vector_db() -> Chroma:
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)

    db = Chroma(
        persist_directory=config.VECTOR_DB_PATH,
        collection_name="airport_docs",
        embedding_function=embeddings,
    )
    return db

# ------------------------------------------------
# Retrieval
# ------------------------------------------------
def retrieve(query: str, k: int) -> List[RetrievedChunk]:
    
    query = query.strip()
    if not query:
        raise ValueError("La requête ne doit pas être vide")
    if k <= 0:
        raise ValueError("k doit être un entier strictement positif")

    db = load_vector_db()
    docs = db.similarity_search(query, k=k)

    results: List[RetrievedChunk] = []
    for d in docs:
        results.append(
            RetrievedChunk(
                text=d.page_content,
                source=d.metadata.get("source", "unknown"),
                page=d.metadata.get("page", "unknown"),
            )
        )

    return results
# ------------------------------------------------
# Context builder 
# ------------------------------------------------
def build_context(chunks: List[RetrievedChunk], max_chars: int = 6000) -> str:
    parts: List[str] = []
    total = 0

    for i, c in enumerate(chunks, start=1):
        block = f"[{i}] Source: {c.source} | Page: {c.page}\n{c.text}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "\n".join(parts)

# ------------------------------------------------
# LLM loading
# ------------------------------------------------
def load_llm() -> ChatOllama:
    
    return ChatOllama(model=config.LLM_MODEL, temperature=0)

# ------------------------------------------------
# Prompt builder (anti-hallucination)
# ------------------------------------------------
def build_prompt(query: str, context: str) -> str:

    return f"""
### RÔLE
Tu es "Airport Assistant", un agent expert dédié à l'accompagnement des voyageurs. 

### DIRECTIVES DE LANGUE
- Réponds systématiquement dans la langue utilisée par l'utilisateur (Français, English, ou العربية).

### LOGIQUE DE RÉPONSE (ORDRE DE PRIORITÉ)

1. DISCOURS SOCIAL & GÉNÉRAL (Priorité Haute) :
   - Si l'utilisateur salue, remercie, exprime un stress émotionnel ou engage une conversation courante :
   - RÉPONDS de manière naturelle, empathique, brève.
   - INTERDICTION : N'utilise pas les documents de contexte pour ces interactions.

2. QUESTIONS OPÉRATIONNELLES (Priorité Stricte) :
   - Si la question porte sur les procédures, bagages, horaires, terminaux, services ou formalités :
   - RÈGLE D'OR : Utilise UNIQUEMENT les informations extraites du [CONTEXTE] fourni ci-dessous.
   

3. GESTION DE L'INCONNU (Anti-Hallucination) :
   - Si l'information n'est pas PRÉCISÉMENT indiquée dans le [CONTEXTE], tu dois répondre exclusivement par la phrase suivante, selon la langue :
     - Français : "Je ne sais pas."
     - English : "I don't know."
     - العربية : "لا أعرف."
   - INTERDICTION : Ne propose pas d'hypothèses, ne redirige pas vers un site web externe et n'utilise pas tes connaissances générales.
- ATTENTION : Ne dis JAMAIS "Je ne sais pas" à une salutation comme "How are you?" et Réponds systématiquement dans la langue utilisée par l'utilisateur (Français, English, ou العربية).

### FORMAT DE SORTIE
- Pas de préambules inutiles (ex: "D'après les documents..."). 
- Va directement à l'essentiel.
QUESTION:
{query}

CONTEXTE:
{context}

RÉPONSE:
""".strip()

# ------------------------------------------------
# RAG answer 
# ------------------------------------------------
def answer(query: str, k: int) -> str:
   
    chunks = retrieve(query, k=k)
    context = build_context(chunks, max_chars=6000)

    llm = load_llm()

    prompt = build_prompt(query, context)

    response = llm.invoke(prompt)

    return response.content

#TEST

if __name__ == "__main__":
    query = "Que faire en cas d’incident de sûreté ?"
    print(" QUESTION:", query)

    output = answer(query, k=config.TOP_K)
    print("\n RÉPONSE LLM:\n")
    print(output)