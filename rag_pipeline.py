import os
import networkx as nx
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

# Load API key from .env
load_dotenv()

MD_FILE = "schemes.md"
FAISS_INDEX_DIR = "faiss_index"


def build_or_load_vectorstore():
    """Creates or loads a FAISS vector store from schemes.md."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if os.path.exists(FAISS_INDEX_DIR):
        return FAISS.load_local(
            FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )

    with open(MD_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", "|", " "],
    )
    chunks = splitter.split_text(text)

    vectorstore = FAISS.from_texts(chunks, embeddings)
    vectorstore.save_local(FAISS_INDEX_DIR)
    return vectorstore


def build_knowledge_graph():
    """Builds a structured NetworkX Knowledge Graph for key TNAU Paddy Schemes."""
    G = nx.DiGraph()

    # Entities and relationships derived directly from schemes.md
    triples = [
        # Seed Multiplication Scheme of Paddy
        ("Seed Multiplication Scheme of Paddy", "OFFERS_SUBSIDY", "Premium Rs.2/- per kg for Certified class seeds"),
        ("Seed Multiplication Scheme of Paddy", "ELIGIBILITY", "Farmers producing and supplying seeds to Dept of Agriculture on contract basis; preference to farm women groups and FIGs"),
        ("Seed Multiplication Scheme of Paddy", "CONTACT_OFFICER", "Assistant Agricultural Officer (Village) / Assistant Seed Officer (Block) / ADA (Block) / Joint Director of Agriculture (District)"),

        # Cereals Development Programme - Paddy
        ("Quality Seed Distribution (Seed Village Concept)", "OFFERS_SUBSIDY", "Rs.5 per kg of paddy seeds or 50% cost whichever is less"),
        ("Quality Seed Distribution (Seed Village Concept)", "ELIGIBILITY", "All farmers; preference to Small/Marginal women farmers; 30% allocation to SC/ST"),
        ("Quality Seed Distribution (Seed Village Concept)", "CONTACT_OFFICER", "Assistant Agricultural Officer at Village Level"),

        ("Demonstrations on SRI (Macro Management)", "OFFERS_SUBSIDY", "Rs.3000 per demonstration of 0.4 Ha (seed, conoweeder, marker, bio-fertilizers, micronutrients)"),
        ("Demonstrations on SRI (Macro Management)", "ELIGIBILITY", "All districts except Chennai, Nilgiris, Nagapattinam, Tiruvarur, Sivagangai, Ramanathapuram, Pudukkottai"),
        ("Demonstrations on SRI (Macro Management)", "CONTACT_OFFICER", "Assistant Seed Officer / Deputy Agricultural Officer / Agricultural Officer (Block)"),

        # IAMWARM
        ("IAMWARM", "OFFERS_SUBSIDY", "Paddy SRI (1 ha) 100% subsidy or Rs.6,000/-"),
        ("IAMWARM", "ELIGIBILITY", "All farmers through Water Users' Association (Phase I, II, III)"),
        ("IAMWARM", "CONTACT_OFFICER", "Assistant Agricultural Officer (Village) / Joint Director of Agriculture (District)"),

        # Seed Village Scheme
        ("Seed Village Scheme", "OFFERS_SUBSIDY", "Foundation/Certified seeds at 50% cost; Storage bin Rs.3000 (20 qtl) or Rs.1500 (10 qtl) / 33% cost"),
        ("Seed Village Scheme", "ELIGIBILITY", "Farmers willing to produce quality seeds for own use and distribution"),
        ("Seed Village Scheme", "CONTACT_OFFICER", "Assistant Agricultural Officer (Village) / ADA (Block) / Joint Director (District)"),

        # NFSM Rice
        ("NFSM Rice", "OFFERS_SUBSIDY", "Transplanter Rs.70,000 or 50% cost; Conoweeder Rs.3000; SRI demo Rs.3000; Hybrid rice seed subsidy Rs.2000/qtl"),
        ("NFSM Rice", "ELIGIBILITY", "Nagapattinam, Pudukkottai, Ramnad, Sivaganga, Tiruvarur districts; max 5 ha per farmer; 33% SF/MF/Women, 16% SC, 8% ST"),
        ("NFSM Rice", "CONTACT_OFFICER", "Assistant Agricultural Officer (Village) / ADA (Block) / Joint Director of Agriculture (District)"),

        # Farm Mechanisation
        ("Agricultural Mechanisation Programme", "OFFERS_SUBSIDY", "25% of cost of machinery/implements (Tractors, Power Tillers, Transplanters, Reapers) or GoI ceiling"),
        ("Agricultural Mechanisation Programme", "ELIGIBILITY", "All districts except Chennai"),
        ("Agricultural Mechanisation Programme", "CONTACT_OFFICER", "Assistant Executive Engineer, AED / Executive Engineer, AED / Chief Engineer, AED Chennai"),

        ("Replacement of Old Pumpsets", "OFFERS_SUBSIDY", "Below 5HP: Rs.3500/50% (SC/ST), Rs.2500/25% (Others); 5HP+: Rs.6000/50% (SC/ST), Rs.5000/25% (Others)"),
        ("Replacement of Old Pumpsets", "ELIGIBILITY", "Farmers with old inefficient electrical pumpsets in all districts except Chennai"),
        ("Replacement of Old Pumpsets", "CONTACT_OFFICER", "Assistant Executive Engineer, AED / Executive Engineer, AED"),

        # Central Schemes
        ("Kisan Credit Card Scheme (KCCS)", "OFFERS_SUBSIDY", "Min credit limit Rs.3000; valid 3 years; insurance Rs.50,000 (death) / Rs.25,000 (disability)"),
        ("Kisan Credit Card Scheme (KCCS)", "ELIGIBILITY", "Agriculture clients with good track record for the last two years"),

        ("NAIS (National Agricultural Insurance Scheme)", "OFFERS_SUBSIDY", "50% premium subsidy for small and marginal farmers"),
        ("NAIS (National Agricultural Insurance Scheme)", "ELIGIBILITY", "All loanee and non-loanee farmers regardless of holding size"),
        ("NAIS (National Agricultural Insurance Scheme)", "CONTACT_OFFICER", "General Insurance Corporation of India (GIC)"),
    ]

    for src, rel, dst in triples:
        G.add_edge(src, dst, relation=rel)

    return G

def query_knowledge_graph(G, query: str):
    """Simple keyword-based subgraph retrieval from the Knowledge Graph."""
    query_words = {w.lower() for w in query.split() if len(w) > 2}
    matched_triples = []

    for u, v, data in G.edges(data=True):
        rel = data.get("relation", "")
        combined = f"{u} {rel} {v}".lower()
        if any(word in combined for word in query_words):
            matched_triples.append(f"[{u}] --({rel})--> [{v}]")

    # Remove duplicates while preserving order
    return list(dict.fromkeys(matched_triples))[:12]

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
        docs = vectorstore.similarity_search(search_query, k=3)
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
    prompt = f"""You are a helpful assistant answering questions about Tamil Nadu Agricultural (Paddy) Schemes based strictly on the provided context.
If the answer is not in the context, say clearly that you could not find that information in the TNAU schemes data.
IMPORTANT: Always reply in the SAME LANGUAGE as the User Question (if the user asks in Tamil, answer completely in natural Tamil; if in English, answer in English).

Context:
{full_context}

User Question: {query}

Answer concisely and clearly with exact subsidy figures, eligibility, and officers when available."""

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