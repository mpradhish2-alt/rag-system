# RAG System

Answers questions from my own documents using Chroma and Gemini, built without a RAG framework.

The documents are fictional test data written with AI help, so the farm's details can only come from retrieval.

## How it works
1. **Chunk:** whole sentences packed into ~250 words (roughly 330 tokens) with up to 50 words of overlap.
2. **Embed and store:** `gemini-embedding-001` vectors in a local Chroma database.
3. **Retrieve:** the 6 chunks closest to the question.
4. **Generate:** Gemini answers from those chunks and cites them.

## Run
    pip install -r requirements.txt
    copy .env.example .env      # add your Gemini API key
    python rag.py ingest
    python rag.py compare

## With RAG vs without RAG
**Question:** How many hours did Pump 3 run in the Greenfield 2025 to 2026 season?

**Without RAG:** "I do not have access to specific operational data for the Greenfield 2025 to 2026 season..."

**With RAG:** "Pump 3 ran for 174 hours in the 2025 to 2026 season [greenfield_season_report.md #4]."

Full results are in [comparison.md](comparison.md).

## What I fixed
With ~350-word chunks, retrieval missed the Pump 3 figure, even with 6 chunks. Reducing chunks to ~250 words fixed it.