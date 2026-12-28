import streamlit as st
import os
import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://tnau-backend:8000/ask")

st.set_page_config(
    page_title="TN Agri Schemes Hybrid RAG Chatbot",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Tamil Nadu Paddy Schemes — Hybrid RAG Chatbot")
st.caption("Powered by TNAU Agritech Portal | FAISS Vector RAG + NetworkX Knowledge Graph")

# Sidebar controls (Toggle buttons as required by the assignment)
with st.sidebar:
    st.header("⚙️ Retrieval Settings")
    use_vector = st.toggle("Enable Vector RAG (FAISS)", value=True)
    use_kg = st.toggle("Enable Knowledge Graph (NetworkX)", value=True)

    st.divider()
    st.markdown(
        """
        **Try sample questions:**
        - *Explain about Seed Multiplication Scheme of Paddy, components and benefits.*
        - *What subsidy is available for a transplanter under NFSM Rice and whom should I contact?*
        - *What are the benefits under Replacement of Old Pumpsets?*
        - *Tell me about Kisan Credit Card Scheme (KCCS).*
        """
    )

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            col1, col2 = st.columns(2)
            with col1:
                with st.expander(f"📄 Vector RAG Sources ({len(msg.get('vector_docs', []))})"):
                    for i, doc in enumerate(msg.get("vector_docs", []), 1):
                        st.markdown(f"**Chunk {i}:**\n```text\n{doc}\n```")
            with col2:
                with st.expander(f"🕸️ Knowledge Graph Triples ({len(msg.get('kg_triples', []))})"):
                    for t in msg.get("kg_triples", []):
                        st.markdown(f"- `{t}`")

# Chat input
if prompt := st.chat_input("Ask about Tamil Nadu Paddy Schemes..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not use_vector and not use_kg:
            st.warning("Please enable at least one retrieval source (Vector RAG or Knowledge Graph) in the sidebar.")
        else:
            with st.spinner("Searching schemes with Hybrid RAG..."):
                try:
                 response = requests.post(
                     BACKEND_URL,
                     json={"query": prompt, "use_vector": use_vector, "use_kg": use_kg},
                     timeout=60,
                 )
                 response.raise_for_status()
                 result = response.json()
                except requests.exceptions.RequestException as e:
                  st.error(f"Backend API error: {e}")
                  st.stop()
             
            st.markdown(result["answer"])

            col1, col2 = st.columns(2)
            with col1:
                with st.expander(f"📄 Vector RAG Sources ({len(result['vector_docs'])})"):
                    if result["vector_docs"]:
                        for i, doc in enumerate(result["vector_docs"], 1):
                            st.markdown(f"**Chunk {i}:**\n```text\n{doc}\n```")
                    else:
                        st.info("Vector RAG is disabled or returned no chunks.")

            with col2:
                with st.expander(f"🕸️ Knowledge Graph Triples ({len(result['kg_triples'])})"):
                    if result["kg_triples"]:
                        for t in result["kg_triples"]:
                            st.markdown(f"- `{t}`")
                    else:
                        st.info("Knowledge Graph is disabled or returned no matching triples.")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "vector_docs": result["vector_docs"],
                    "kg_triples": result["kg_triples"],
                }
            )