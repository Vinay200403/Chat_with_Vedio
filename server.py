from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import core

app = FastAPI(title="Chat With Video")


class IndexIn(BaseModel):
    url: str


class AskIn(BaseModel):
    video_id: str
    question: str
    history: list[dict] = []


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/api/index")
def index(body: IndexIn):
    try:
        video_id = core.extract_video_id(body.url)
        collection = core.index_video_transcript(video_id)
    except Exception as e:
        raise HTTPException(400, str(e))
    starts = [m["start_seconds"] for m in collection.get()["metadatas"]]
    return {"video_id": video_id, "chunks": len(starts), "duration": max(starts) + 60}


@app.post("/api/ask")
def ask(body: AskIn):
    try:
        collection = core.client.get_collection(
            f"video_{body.video_id}", embedding_function=core.embedding_func)
        result = core.query_video(collection, body.question, history=body.history)
    except Exception as e:
        raise HTTPException(502, str(e))
    return {"answer": result["llm_answer"], "timings": result["timings"]}
