# MultiPDFChat: Document Interaction Simplified (RAG + Gemini + Streamlit)

**MultiPDFChat** is a Retrieval-Augmented Generation (RAG) application that lets users ask natural-language questions across multiple PDF documents using **Google Gemini**, **FAISS** vector search, and **Streamlit**, along with optional **input, retrieval, and output guardrails**.

Instead of relying only on a language model's training data or plain keyword search, the app extracts text from uploaded PDFs, splits it into overlapping chunks, stores vector embeddings locally in FAISS, retrieves matching context for a user's question, and asks Gemini to generate a grounded answer.

## Key Features
- **Multi-PDF Ingestion & Chunking:** Extracts text from multiple PDF files with `pypdf` and splits long text into overlapping chunks using `RecursiveCharacterTextSplitter`.
- **Local Vector Search:** Converts text chunks into embeddings with Gemini and indexes them locally using `FAISS` so repeated queries search fast without re-processing PDFs every time.
- **Grounded Q&A with Anti-Hallucination Prompting:** Instructs Gemini to answer using the retrieved context and say `"answer is not available in the context"` when information is missing.
- **Interactive Streamlit UI & CLI:** Includes a web interface (`app.py`) with sidebar PDF uploads, topic settings, and session chat history, plus a terminal script (`main.py`).
- **Three-Stage Guardrails (`guardrails.py`):**
  - **Input Guardrail:** Checks whether a question logically relates to your allowed topic before searching PDFs.
  - **Retrieval Guardrail:** Filters retrieved chunks using a similarity score threshold so weak matches do not trigger blind guesses.
  - **Output Guardrail:** Audits the generated answer against the retrieved context to catch unverified details.

## Project Structure
- `app.py` — Streamlit web application with PDF upload sidebar, guardrails, and chat history.
- `main.py` — Command-line RAG pipeline for testing and running Q&A in the terminal.
- `guardrails.py` — Input relevance check, similarity threshold retrieval check, and output context verification.
- `requirements.txt` — Python dependencies required to run the project.
- `.gitignore` — Excludes `.env`, virtual environments, cache folders, local FAISS index files, and PDFs from Git.

## Prerequisites
- **Python 3.10+** (tested with virtual environments in VS Code).
- **Google Gemini API Key:** You must get an API key from Google AI Studio and place it inside a local `.env` file before running the app.

## Setup & Installation

1. **Clone the repository and open the project folder:**
   ```bash
   git clone [https://github.com/Khnabdullah/multipdfchat-rag-gemini.git](https://github.com/Khnabdullah/multipdfchat-rag-gemini.git)
   cd multipdfchat-rag-gemini
