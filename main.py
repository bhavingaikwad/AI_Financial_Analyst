# import streamlit as st
# from langchain_chroma import Chroma
# from langchain_community.embeddings import HuggingFaceEmbeddings

# # --- PAGE SETUP ---
# st.set_page_config(page_title="AI Financial Analyst", page_icon="🤖")
# st.title("🤖 AI Financial Analyst (Search Mode)")
# st.markdown("⚠️ **API Limits Hit:** Running in **Offline Search Mode**.")

# # --- LOAD LOCAL DATABASE (No API Key Needed) ---
# @st.cache_resource
# def load_vector_db():
#     # Use Local CPU Model (Free)
#     embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#     vector_db = Chroma(persist_directory="chroma_db", embedding_function=embedding_function)
#     return vector_db

# # --- MAIN LOGIC ---
# try:
#     db = load_vector_db()
    
#     # UI: Input
#     user_question = st.text_input("Search the 10-K Report:")

#     if user_question:
#         with st.spinner("Searching database..."):
#             # 1. Search the database for the 3 best matches
#             results = db.similarity_search(user_question, k=3)
            
#             # 2. Display Results
#             st.success(f"Found {len(results)} relevant sections!")
            
#             for i, doc in enumerate(results):
#                 with st.expander(f"📄 Result {i+1} (Click to Expand)", expanded=True):
#                     st.markdown(f"**Content:**\n{doc.page_content}")
#                     st.caption("Source: Apple 10-K")

# except Exception as e:
#     st.error(f"Error: {e}")

import streamlit as st
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- 1. CONFIGURATION ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Please set it in your .env file or environment variables.")
    st.stop()
st.set_page_config(page_title="AI Financial Analyst", page_icon="🤖", layout="wide")

st.title("🤖 AI Financial Analyst (Dynamic RAG)")
st.caption("Forensic Intelligence Engine using Dynamic Similarity Thresholding for multi-paragraph evidence.")
st.divider()

# --- 2. VECTOR DATABASE ENGINE ---
@st.cache_resource
def load_vector_db():
    """Connects to the local Chroma database using Semantic Embeddings."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(persist_directory="chroma_db", embedding_function=embeddings)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# --- 3. DYNAMIC ANALYST LOGIC ---
try:
    db = load_vector_db()
    
    # 2026 Forensic Model: Llama 3.3 70B
    llm = ChatGroq(
        temperature=0, 
        model_name="llama-3.3-70b-versatile", 
        groq_api_key=GROQ_API_KEY
    )

    template = """
    You are an expert Financial Crimes Investigator. Answer the query using ONLY the context provided.
    
    Context: {context}
    
    Question: {question}
    
    Rules:
    - Summarize findings concisely.
    - Use tables for all numerical data.
    - If data is missing, state: "Data not found in current 10-K context."
    """
    
    prompt = ChatPromptTemplate.from_template(template)

    # UI: Sidebar for Parameter Tuning
    with st.sidebar:
        st.header("⚙️ Engine Controls")
        # Threshold allows the model to pull 1 or 10 chunks depending on relevance
        min_confidence = st.slider("Similarity Threshold", 0.0, 1.0, 0.35, 
                                   help="Lower = broader search; Higher = stricter match.")
        st.divider()
        st.success("Database: Online")
        st.info("Mode: Dynamic Thresholding")

    query = st.text_input("Analyze Financial Data:", placeholder="Enter your forensic query...")

    if query:
        with st.spinner("🔍 Scanning for relevant evidence clusters..."):
            # DYNAMIC RETRIEVER: No longer fixed at k=4
            retriever = db.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "score_threshold": min_confidence, # Dynamic cutoff
                    "k": 10                            # Hard ceiling for safety
                }
            )
            
            # Fetch Docs with Scores for the UI
            scored_docs = db.similarity_search_with_relevance_scores(query, k=10)
            # Filter based on the sidebar threshold
            filtered_docs = [doc for doc, score in scored_docs if score >= min_confidence]
            
            if not filtered_docs:
                st.warning(f"No evidence met the {min_confidence*100}% threshold. Try lowering the Similarity Threshold in the sidebar.")
            else:
                # Execute RAG Chain
                chain = (
                    {"context": lambda x: format_docs(filtered_docs), "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )
                
                report = chain.invoke(query)
                
                st.subheader("📊 Executive Summary")
                st.markdown(report)

                # DYNAMIC EVIDENCE AUDIT
                with st.expander(f"📚 Forensic Audit Trail ({len(filtered_docs)} Sections Found)"):
                    for i, (doc, score) in enumerate(scored_docs):
                        if score >= min_confidence:
                            st.write(f"**Section {i+1} | Confidence: {score:.2%}**")
                            st.info(doc.page_content)
                            st.divider()

except Exception as e:
    st.error(f"Engine Error: {e}")