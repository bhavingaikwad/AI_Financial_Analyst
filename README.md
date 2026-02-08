# 🤖 AI Financial Analyst: Dynamic Forensic RAG

A high-precision Intelligence Engine designed for automated forensic analysis of SEC 10-K filings. This system utilizes **Dynamic Similarity Thresholding** to provide logically grounded answers from complex financial documents.

## 🕵️‍♂️ Forensic Features
* **Dynamic Context Windows:** Unlike static RAG systems, this engine utilizes a similarity score threshold to dynamically expand or contract the evidence pool based on query complexity.
* **Logical Grounding:** Implements "Evidence Chunks" for source verification, ensuring every analyst finding is backed by a direct excerpt from the 10-K filing.
* **Advanced Reasoning:** Powered by **Llama-3.3-70B** via the Groq Inference Engine for superior year-over-year (YoY) financial calculations.

## 📊 Performance Metrics
* **Retriever Precision:** Optimized via `all-MiniLM-L6-v2` embeddings for high semantic accuracy.
* **Inference Speed:** Sub-second response times using the Groq LPU (Language Processing Unit).

## 🚀 Deployment & Setup
1. **Ingestion:** Run `python ingest_data.py` to process the `apple_10k_2025.pdf` and build the local `chroma_db`.
2. **Launch:** Start the dashboard with `python -m streamlit run main.py`.
3. **Audit:** Use the sidebar slider to adjust the **Similarity Threshold** for stricter or broader evidence retrieval.