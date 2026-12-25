# Chat With Video (FastAPI UI)

1. `pip install -r requirements.txt`
2. Create `.env` with `GEMINI_API_KEY=your_key`
3. `uvicorn server:app --reload --port 8001`, then open http://127.0.0.1:8001
4. Benchmark: fill `questions.csv`, then `python benchmark.py <youtube_url>`
