import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Import the 3 guardrails from guardrails.py
from guardrails import (
    is_query_relevant,
    retrieve_with_guardrail,
    verify_output_guardrail,
)

# 1. Load Gemini API key securely from .env
load_dotenv()
if not os.environ.get("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY not found. Please check your .env file.")
    st.stop()

INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"


# 2. Extract text from uploaded PDF files
def get_pdf_text(pdf_files):
    text = ""
    for pdf in pdf_files:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


# 3. Split text into overlapping chunks
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=1000,
    )
    return splitter.split_text(text)


# 4. Generate embeddings and save FAISS vector store locally
def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(INDEX_PATH)


# 5. Build the modern QA chain with strict anti-hallucination prompt
def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context.
    If the answer is not in the context, say "answer is not available in the context".

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    model = ChatGoogleGenerativeAI(model=CHAT_MODEL)
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )
    return prompt | model | StrOutputParser()


# 6. Search FAISS with Retrieval Guardrail + generate draft answer
def chat_with_pdf(question, min_score_threshold=0.50):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    db = FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # Guardrail #2 (Retrieval): Filter out low-relevance chunks
    context = retrieve_with_guardrail(
        db,
        question,
        min_score_threshold=min_score_threshold,
    )
    if context is None:
        return None, None

    chain = get_conversational_chain()
    draft_answer = chain.invoke({"context": context, "question": question})
    return context, draft_answer


# ==========================================
# STREAMLIT WEB INTERFACE
# ==========================================

# App Title
st.title("Chat with Your Multiple PDFs using RAG and Gemini")

# Sidebar: File Upload Section
with st.sidebar:
    st.header("Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

    # Topic used by Guardrail #1 (Input Guardrail)
    expected_topic = st.text_input(
        "Allowed Topic (Input Guardrail)",
        value="YOLO object detection and Transformer neural networks",
    )

    if st.button("Process PDFs") and uploaded_files:
        with st.spinner("Reading and indexing your PDFs..."):
            raw_text = get_pdf_text(uploaded_files)
            chunks = get_text_chunks(raw_text)
            get_vector_store(chunks)
        st.success("PDFs processed and indexed successfully!")

# Initialize chat history in Session State
if "history" not in st.session_state:
    st.session_state.history = []

# Main Chat Section
st.header("Ask a Question")
question = st.text_input("Your Question")

# Handle Submit Button with all 3 guardrails
if st.button("Submit") and question:
    if not os.path.exists(INDEX_PATH):
        st.warning("Please upload and process at least one PDF first.")
    else:
        with st.spinner("Running guardrails and searching PDFs..."):
            # Guardrail #1 (Input): Block off-topic prompts before retrieval
            if not is_query_relevant(question, expected_topic=expected_topic):
                st.warning(
                    "Guardrail triggered: Please ask a question related to the uploaded documents."
                )
            else:
                context, draft_answer = chat_with_pdf(question)

                # Guardrail #2 (Retrieval): Stop if no chunk met the relevance score threshold
                if context is None:
                    st.warning(
                        "Guardrail triggered: I couldn't find enough relevant information in the PDFs."
                    )
                # Guardrail #3 (Output): Verify the answer is supported by retrieved context
                elif not verify_output_guardrail(context, draft_answer):
                    st.warning(
                        "Guardrail triggered: The generated response could not be verified against the PDF."
                    )
                else:
                    st.session_state.history.append((question, draft_answer))

# Display Chat History (latest first)
for q, a in st.session_state.history[::-1]:
    st.markdown(f"**Q:** {q}")
    st.markdown(f"**A:** {a}")
    st.markdown("---")