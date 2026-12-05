import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=api_key)
GUARDRAIL_MODEL = "gemini-3.5-flash-lite"


# 1. Input Guardrail
def is_query_relevant(user_query, expected_topic="company policies and HR documents"):
    classification_prompt = f"""
    You are a strict guardrail system.
    A user has asked the following question: "{user_query}"
    Does this question logically relate to {expected_topic}?
    Reply with ONLY the word "YES" or "NO". Do not include any other text.
    """

    response = client.models.generate_content(
        model=GUARDRAIL_MODEL,
        contents=classification_prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )

    result = response.text.strip().upper()
    return result == "YES"


# 2. Retrieval Guardrail
def retrieve_with_guardrail(vector_database, user_query, min_score_threshold=0.65):
    results_with_scores = vector_database.similarity_search_with_relevance_scores(
        user_query,
        k=4,
    )

    valid_chunks = []
    for chunk, score in results_with_scores:
        if score >= min_score_threshold:
            valid_chunks.append(chunk.page_content)

    if not valid_chunks:
        return None

    return "\n\n".join(valid_chunks)


# 3. Output Guardrail
def verify_output_guardrail(retrieved_context, llm_generated_answer):
    evaluation_prompt = f"""
    You are an auditing AI.
    You must determine if the GENERATED_ANSWER is completely supported by the provided CONTEXT.
    If the answer includes facts or claims not found in the context, it is a failure.

    CONTEXT:
    {retrieved_context}

    GENERATED_ANSWER:
    {llm_generated_answer}

    Reply with ONLY "PASS" if it is fully supported, or "FAIL" if it hallucinated outside info.
    """

    response = client.models.generate_content(
        model=GUARDRAIL_MODEL,
        contents=evaluation_prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )

    result = response.text.strip().upper()
    return result == "PASS"


if __name__ == "__main__":
    # Test 1: Input Guardrail
    test_query = "What is the recipe for chocolate cake?"
    if is_query_relevant(test_query):
        print("Input Guardrail: Proceeding to search PDFs...")
    else:
        print("Input Guardrail triggered: Please ask a question related to the uploaded documents.")

    # Test 3: Output Guardrail
    actual_pdf_context = "Employees get 20 vacation days."
    draft_answer = "Employees get 20 vacation days. Also, the CEO loves playing golf."

    if verify_output_guardrail(actual_pdf_context, draft_answer):
        print("Output Guardrail: Bot:", draft_answer)
    else:
        print("Output Guardrail triggered: The generated response could not be verified against the PDF.")