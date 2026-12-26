import os
import json
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Job Matcher & Resume Ranker")

# Gemini Client setup
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Sample jobs load karein
with open("jobs.json", "r", encoding="utf-8") as f:
    JOBS = json.load(f)


class ResumeRequest(BaseModel):
    resume_text: str
    top_k: int = 3


class ParsedResume(BaseModel):
    candidate_name: str
    skills: list[str]
    experience_level: str
    summary: str


def get_embedding(text: str) -> list[float]:
    """Text ko vector embedding me convert karta hai."""
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Do vectors ke beech similarity score (0 se 1) nikalta hai."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# Startup par sabhi jobs ke embeddings cache kar lein taaki search fast ho
JOB_EMBEDDINGS = {}
for job in JOBS:
    job_text = f"{job['title']} at {job['company']}. Skills: {', '.join(job['skills'])}. {job['description']}"
    JOB_EMBEDDINGS[job["id"]] = get_embedding(job_text)


@app.get("/")
def home():
    return {"status": "running", "project": "AI Job Matcher & Resume Ranker"}


@app.post("/match-jobs")
def match_jobs(request: ResumeRequest):
    if not request.resume_text.strip():
        raise HTTPException(status_code=400, detail="Resume text cannot be empty")

    # Step 1: Structured JSON Output se resume parse karein
    parse_prompt = f"Extract candidate profile details from this resume:\n\n{request.resume_text}"
    parsed_res = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=parse_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ParsedResume,
        ),
    )
    profile = json.loads(parsed_res.text)

    # Step 2: Semantic Search (Embeddings + Cosine Similarity)
    resume_vec = get_embedding(request.resume_text)
    scored_jobs = []
    for job in JOBS:
        score = cosine_similarity(resume_vec, JOB_EMBEDDINGS[job["id"]])
        scored_jobs.append((score, job))

    scored_jobs.sort(key=lambda x: x[0], reverse=True)
    top_matches = scored_jobs[: request.top_k]

    # Step 3: Har top match ke liye personalized explanation generate karein
    results = []
    for score, job in top_matches:
        reason_prompt = (
            f"Candidate Skills: {', '.join(profile['skills'])}\n"
            f"Candidate Summary: {profile['summary']}\n"
            f"Job Title: {job['title']} at {job['company']}\n"
            f"Job Description: {job['description']}\n\n"
            "Write a crisp 1-2 sentence explanation of why this candidate is a strong fit for this role."
        )
        reason_res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=reason_prompt,
        )
        results.append(
            {
                "job_id": job["id"],
                "title": job["title"],
                "company": job["company"],
                "location": job["location"],
                "match_score": round(score * 100, 2),
                "why_it_fits": reason_res.text.strip(),
            }
        )

    return {
        "parsed_profile": profile,
        "recommended_jobs": results,
    }