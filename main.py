import os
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
from guardrails import is_query_relevant, verify_output_guardrail

# STEP 4: Load Gemini API Key from .env
load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")

# Shared configuration constants
INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "models/gemini-embedding-001"  # Verify active ID in Google AI Studio if needed
CHAT_MODEL = "gemini-3.5-flash-lite"                  # Verify active ID in Google AI Studio if needed


# STEP 5: Extract Text from PDFs
def get_pdf_text(pdf_paths):
    text = ""
    for pdf_path in pdf_paths:
        pdf_reader = PdfReader(pdf_path)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


# STEP 6: Split Text into Chunks
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=1000,
    )
    chunks = text_splitter.split_text(text)
    return chunks


# STEP 7: Create Embeddings & Store in FAISS
def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(INDEX_PATH)
    return vector_store


# STEP 8: Create Conversational Chain (QA Logic)
def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details.
    If the answer is not in the provided context, just say "answer is not available in the context", don't provide the wrong answer.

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
    chain = prompt | model | StrOutputParser()
    return chain


# STEP 9: Handle User Questions
def user_input(user_question):
    if not is_query_relevant(
        user_question,
        expected_topic="YOLO object detection and Transformer neural networks",
    ):
        print("\nGuardrail triggered: Please ask a question related to the uploaded PDFs.")
        return
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    new_db = FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    docs = new_db.similarity_search(user_question)
    print(f"\n--- DEBUG: Retrieved {len(docs)} chunks ---")
    for i, doc in enumerate(docs, 1):
        print(f"[Chunk {i}] {doc.page_content[:200].replace(chr(10), ' ')}...")
    context = "\n\n".join(doc.page_content for doc in docs)

    chain = get_conversational_chain()
    response = chain.invoke({"context": context, "question": user_question})
    if not verify_output_guardrail(context, response):
        print("\nGuardrail triggered: The generated response could not be verified against the PDF.")
        return
    print("\nReply:\n", response)


# STEP 10: Main Orchestration Function
def main():
    print("Chat with MultiPDF File using Gemini Model")
    pdf_paths = ["pdf1.pdf", "pdf2.pdf"]

    if not os.path.exists(INDEX_PATH):
        print("Processing PDFs and creating index...")
        raw_text = get_pdf_text(pdf_paths)
        text_chunks = get_text_chunks(raw_text)
        get_vector_store(text_chunks)
        print("Index created.")
    else:
        print("Using existing index.")

    while True:
        user_question = input(
            "\nAsk a question from the PDF files (or type 'exit' to quit): "
        )
        if user_question.strip().lower() == "exit":
            print("Goodbye!")
            break
        if not user_question.strip():
            continue
        user_input(user_question)


if __name__ == "__main__":
    main()