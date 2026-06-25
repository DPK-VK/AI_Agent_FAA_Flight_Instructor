import streamlit as st
from agent import FAAGeminiAgent

st.set_page_config(page_title="FAA Flight Expert Agent", layout="wide", page_icon="✈️")

st.title("✈️ FAA Flight Instructor Expert Agent")
st.caption("Ask me question about flight training, FAA regulations, and aviation safety!")

# Cache agent instantiation resource to avoid reloading the database on every render cycle
@st.cache_resource
def initialize_rag_agent():
    return FAAGeminiAgent()

try:
    agent = initialize_rag_agent()
except Exception as e:
    st.error("⚠️ Local Vector Database not detected. Please make sure to place your PDF and execute `python ingest.py` first!")
    st.stop()

# Replicating the Starter Sample Prompts from the tutorial module
st.write("💡 **Suggested Starting Prompts:**")
col1, col2, col3 = st.columns(3)
suggested_query = None

if col1.button("What are hazardous attitudes and their antidotes?"):
    suggested_query = "What are hazardous attitudes and their antidotes?"
if col2.button("What are the typical causes of carburetor icing?"):
    suggested_query = "What are the typical causes of carburetor icing?"
if col3.button("Can you explain the PAVE checklists?"):
    suggested_query = "Can you explain the PAVE checklists?"

# Retain Session Memory History arrays 
if "messages" not in st.session_state:
    st.session_state.messages = []

# Output conversation stream history frames
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("📚 View Ontology Context / Document Citations"):
                for doc, meta in msg["sources"]:
                    st.markdown(f"**Chunk ID Reference Line:** {meta['chunk_number']}")
                    st.text(doc)

# Accept input submissions
user_input = st.chat_input("Ask your flight training question here...")
query = suggested_query or user_input

if query:
    # Update Session Arrays 
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
        
    # Process through RAG Agent Pipeline
    with st.chat_message("assistant"):
        with st.spinner("Analyzing manual layout structure and reasoning answers..."):
            answer, sources = agent.run_agent(query)
            st.markdown(answer)
            with st.expander("📚 View Ontology Context / Document Citations"):
                for doc, meta in sources:
                    st.markdown(f"**Chunk ID Reference Line:** {meta['chunk_number']}")
                    st.text(doc)
                    
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})