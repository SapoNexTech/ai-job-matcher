# AI Job Matcher & Resume Ranker

An LLM-powered recruitment matching engine built with **Python**, **FastAPI**, and **Gemini API**.

## Features
- **Structured Resume Parsing:** Extracts candidate skills, experience level, and summary into strict JSON schemas.
- **Semantic Job Retrieval:** Computes dense vector embeddings (`text-embedding-004`) and ranks roles using cosine similarity.
- **Personalized Match Explanations:** Generates concise reasoning explaining why each role fits the candidate's profile.

## Setup & Run
```bash
pip install -r requirements.txt
# Create a .env file and add: GEMINI_API_KEY=your_api_key_here
uvicorn main:app --reload
