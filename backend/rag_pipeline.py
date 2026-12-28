import os
import networkx as nx
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
import json

# Load API key from .env
load_dotenv()

MD_FILE = "schemes.md"
FAISS_INDEX_DIR = "faiss_index"
KG_CACHE_FILE = "knowledge_graph.json"


def build_or_load_vectorstore():
    """Creates or loads a FAISS vector store from schemes.md."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if os.path.exists(os.path.join("faiss_index", "index.faiss")):
        return FAISS.load_local(
            FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )

    with open(MD_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=400,
        separators=["\n\n", "\n", "|", " "],
    )
    chunks = splitter.split_text(text)

    vectorstore = FAISS.from_texts(chunks, embeddings)
    vectorstore.save_local(FAISS_INDEX_DIR)
    return vectorstore


def build_knowledge_graph():
    """Dynamically extracts Knowledge Graph triples from schemes.md using LLM and caches them locally."""
    G = nx.DiGraph()

    if os.path.exists(KG_CACHE_FILE):
        with open(KG_CACHE_FILE, "r", encoding="utf-8") as f:
            triples = json.load(f)
        for src, rel, dst in triples:
            G.add_edge(src, dst, relation=rel)
        return G

    with open(MD_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=1000)
    chunks = splitter.split_text(text)

    all_triples = []

    for chunk in chunks:
        prompt = f"""Extract all agricultural scheme relationships from the text below as a JSON array of triples.
Each triple MUST be a list of exactly 3 strings: [Subject, Relation, Object].
IMPORTANT: Whenever a state heading (like Tamil Nadu, Kerala, Karnataka, or Central Government) appears, link EVERY scheme under it using ["StateName", "HAS_SCHEME", "SchemeName"].
Also extract: Offers/Subsidy/Benefits, Eligibility, Contact/How to Apply.
Return ONLY valid JSON array, with no markdown fences (```json) or extra text.

Example format:
[
  ["Karnataka", "HAS_SCHEME", "Pledge Loan Scheme"],
  ["Pledge Loan Scheme", "OFFERS_BENEFITS", "Loans up to Rs. 50,000 or 60% of produce value"]
]

Text:
{chunk}"""

        response = llm.invoke(prompt).content.strip()

        
        if response.startswith("```"):
            response = response.replace("```json", "").replace("```", "").strip()

        try:
            triples = json.loads(response)
            for item in triples:
                if isinstance(item, list) and len(item) == 3:
                    all_triples.append([str(item[0]), str(item[1]), str(item[2])])
        except json.JSONDecodeError:
            continue

    
    with open(KG_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(all_triples, f, indent=2, ensure_ascii=False)

    for src, rel, dst in all_triples:
        G.add_edge(src, dst, relation=rel)

    return G

def query_knowledge_graph(G, query: str):
    """Keyword-based subgraph retrieval with 1-hop expansion for scheme details."""
    stop_words = {"the", "and", "for", "with", "about", "what", "are", "how", "list", "scheme", "schemes", "paddy", "agriculture", "agricultural"}
    query_words = {w.lower().strip("?.,'\"") for w in query.split() if len(w) > 2}
    specific_words = query_words - stop_words
    search_words = specific_words if specific_words else query_words

    matched_triples = []
    matched_schemes = set()

    
    for u, v, data in G.edges(data=True):
        rel = data.get("relation", "")
        combined = f"{u} {rel} {v}".lower()
        if any(word in combined for word in search_words):
            matched_triples.append(f"[{u}] --({rel})--> [{v}]")
            if rel == "HAS_SCHEME":
                matched_schemes.add(v)

    
    for scheme in matched_schemes:
        for u, v, data in G.edges(scheme, data=True):
            rel = data.get("relation", "")
            matched_triples.append(f"[{u}] --({rel})--> [{v}]")

    return list(dict.fromkeys(matched_triples))[:60]

def translate_to_english_for_search(llm, query: str) -> str:
    """Translates non-English queries to English for accurate Vector & KG retrieval."""
    # Check if the query already contains only standard ASCII (English) characters
    if all(ord(c) < 128 for c in query):
        return query

    translation_prompt = (
        f"Translate the following user question about Tamil Nadu agricultural schemes "
        f"into concise, clear English for database search. Return ONLY the English translation.\n\n"
        f"Question: {query}"
    )
    return llm.invoke(translation_prompt).content.strip()


def run_hybrid_rag(query: str, use_vector: bool = True, use_kg: bool = True):
    """Executes Hybrid RAG retrieval and generates an answer using GPT-4o-mini."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    # 1. Translate query to English ONLY if needed (for accurate FAISS + NetworkX matching)
    search_query = translate_to_english_for_search(llm, query)

    vector_docs = []
    kg_triples = []

    if use_vector:
        vectorstore = build_or_load_vectorstore()
        docs = vectorstore.similarity_search(search_query, k=5)
        vector_docs = [doc.page_content for doc in docs]

    if use_kg:
        G = build_knowledge_graph()
        kg_triples = query_knowledge_graph(G, search_query)

    context_parts = []
    if use_vector and vector_docs:
        context_parts.append(
            "### Vector RAG Context (from schemes.md):\n" + "\n---\n".join(vector_docs)
        )
    if use_kg and kg_triples:
        context_parts.append(
            "### Knowledge Graph Relationships:\n" + "\n".join(kg_triples)
        )

    full_context = (
        "\n\n".join(context_parts) if context_parts else "No retrieval context enabled."
    )

# 2. Reply in the exact language the user asked in
    prompt = f"""You are a helpful assistant answering questions about Agricultural (Paddy) Schemes across Tamil Nadu, Kerala, Karnataka, and Central Government based strictly on the provided context from the TNAU Agritech portal.
If the answer is not in the context, say clearly that you could not find that information in the TNAU schemes data.
IMPORTANT:
1. Always reply in the SAME LANGUAGE as the User Question (if the user asks in Tamil, answer completely in natural Tamil; if in English, answer in English).
2. When the user asks for schemes in a state or category, list ALL schemes mentioned in the Knowledge Graph triples and Vector Context — even if a scheme only has its name listed without full subsidy, eligibility, or contact details. Do NOT omit any scheme.

Context:
{full_context}

User Question: {query}

Answer completely and clearly with exact subsidy figures, eligibility, and contact officers when available."""

    response = llm.invoke(prompt)
    return {
        "answer": response.content,
        "vector_docs": vector_docs,
        "kg_triples": kg_triples,
    }


if __name__ == "__main__":
    # Quick terminal test
    test_q = "Explain about 'Seed Multiplication Scheme of Paddy' scheme components and its benefits?"
    result = run_hybrid_rag(test_q, use_vector=True, use_kg=True)
    print("\n--- ANSWER ---")
    print(result["answer"])
    print("\n--- KG TRIPLES USED ---")
    for t in result["kg_triples"]:
        print(" ", t)