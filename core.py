import os
import re
import time
from types import SimpleNamespace

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi

# Load environment variables from the .env file
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")

ai_client = Groq(api_key=api_key, timeout=60, max_retries=0)

# Persistent ChromaDB client so vectors are saved locally
client = chromadb.PersistentClient(path="./chroma_db")
embedding_func = embedding_functions.DefaultEmbeddingFunction()


def extract_video_id(url: str) -> str:
    """Extracts the 11-character YouTube video ID from various URL formats."""
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    if not match:
        raise ValueError("Invalid YouTube URL provided.")
    return match.group(1)


def get_raw_transcript(video_id: str):
    """Fetch transcript using youtube-transcript-api 1.x.

    Tries preferred languages first, then falls back to any available
    transcript (manual or auto-generated).
    """
    api = YouTubeTranscriptApi()
    try:
        return api.fetch(video_id, languages=["en", "en-IN", "hi"]).to_raw_data()
    except Exception:
        transcript_list = api.list(video_id)
        first = next(iter(transcript_list))
        return first.fetch().to_raw_data()


def fetch_and_chunk_transcript(video_id: str, max_chunk_words: int = 150):
    """Fetch the transcript and chunk it, keeping each chunk's start time."""
    try:
        transcript = get_raw_transcript(video_id)
    except Exception as e:
        raise ValueError(f"Could not fetch transcript: {e}")

    chunks = []
    current_text = []
    word_count = 0
    chunk_start_time = 0.0

    for entry in transcript:
        if not current_text:
            chunk_start_time = entry["start"]

        current_text.append(entry["text"])
        word_count += len(entry["text"].split())

        if word_count >= max_chunk_words:
            chunks.append(
                {"text": " ".join(current_text), "start_seconds": int(chunk_start_time)}
            )
            current_text = []
            word_count = 0

    if current_text:
        chunks.append(
            {"text": " ".join(current_text), "start_seconds": int(chunk_start_time)}
        )

    return chunks


def index_video_transcript(video_id: str):
    """Index timestamped video chunks into a ChromaDB collection."""
    collection_name = f"video_{video_id}"

    collection = client.get_or_create_collection(
        name=collection_name, embedding_function=embedding_func
    )

    # Already indexed: skip
    if collection.count() > 0:
        return collection

    try:
        chunks = fetch_and_chunk_transcript(video_id)
        if not chunks:
            raise ValueError("The transcript was empty.")

        documents = [c["text"] for c in chunks]
        metadatas = [{"start_seconds": c["start_seconds"]} for c in chunks]
        ids = [f"chunk_{i}" for i in range(len(chunks))]

        collection.add(documents=documents, metadatas=metadatas, ids=ids)
    except Exception:
        # Don't leave an empty collection behind after a failed attempt
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
        raise

    return collection


def generate_with_retry(prompt: str, retries: int = 3):
    """Call Groq, retrying busy errors and then trying the fallback model."""
    last_error = None
    for model in filter(None, [MODEL_NAME, FALLBACK_MODEL]):
        for attempt in range(retries):
            start = time.perf_counter()
            try:
                r = ai_client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    reasoning_effort="low",  # for gpt-oss models
                    temperature=0
                )
                print(f"[groq] {model}: OK {time.perf_counter() - start:.1f}s", flush=True)
                return SimpleNamespace(text=r.choices[0].message.content)
            except Exception as e:
                last_error = e
                print(f"[groq] {model}: FAIL {type(e).__name__}: {str(e)[:150]}", flush=True)
                if getattr(e, "status_code", None) not in (429, 500, 502, 503):
                    break
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
    raise last_error

def _format_history(history, max_messages: int = 6) -> str:
    """Turn the last few chat messages into plain text for the prompt."""
    if not history:
        return ""
    lines = []
    for m in history[-max_messages:]:
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {m['content']}")
    return "\n".join(lines)


def _standalone_question(user_query: str, history) -> str:
    """Rewrite a follow-up into a standalone question for the vector search."""
    if not history:
        return user_query
    try:
        prompt = f"""Rewrite the user's latest message as a single standalone question
that can be understood without the conversation. Keep the original language.
If it is already standalone, return it unchanged. Return ONLY the question.
If the user refers to a numbered point, find that number in the last Assistant
reply and include its title in the question.

Conversation:
{_format_history(history)}

Latest message: {user_query}"""
        rewritten = generate_with_retry(prompt, retries=2).text.strip()
        return rewritten or user_query
    except Exception:
        return user_query


def query_video(collection, user_query: str, history=None, n_results: int = 4):
    """Retrieve relevant chunks and generate a grounded answer with Gemini.

    `history` is the earlier chat as a list of {"role", "content"} dicts, so
    follow-up questions work like a normal chat.
    """
    t0 = time.perf_counter()
    search_query = _standalone_question(user_query, history)
    t1 = time.perf_counter()
    print("[search]", search_query, flush=True) 
    if collection.count() <= 50:  # short video: send the whole transcript
        data = collection.get()
        pairs = sorted(zip(data["documents"], data["metadatas"]),
                       key=lambda p: p[1]["start_seconds"])
        results = {"documents": [[d for d, _ in pairs]],
                   "metadatas": [[m for _, m in pairs]]}
    else:  # long video: retrieve the closest sections
        results = collection.query(query_texts=[search_query], n_results=n_results)
    t2 = time.perf_counter()

    context_blocks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context_blocks.append(
            f'<segment timestamp="{meta["start_seconds"]}s">\n{doc}\n</segment>'
        )

    combined_context = "\n\n".join(context_blocks)
    history_text = _format_history(history)
    history_block = f"Conversation so far:\n{history_text}\n\n" if history_text else ""

    prompt = f"""
    You are a helpful assistant chatting with a user about a video.
    Answer using the transcript context below. Use the conversation so far to
    understand follow-up questions. If the context does not contain the answer,
    say so instead of guessing.
    If only some of the requested items are in the context, list only those. Never add inferred or placeholder items, and do not split one example into several.

    CRITICAL INSTRUCTION: You MUST cite the source of your information by appending
    the exact timestamp provided in the context in brackets, like this: [120s].
    Use the timestamp of the segment where the fact FIRST appears.
    Do not invent timestamps. Only use the timestamps provided in the context blocks below.

    {history_block}Context:
    {combined_context}

    Question: {user_query}
    """

    response = generate_with_retry(prompt)
    t3 = time.perf_counter()
    timings = {"rewrite": t1 - t0, "retrieval": t2 - t1,
               "generation": t3 - t2, "total": t3 - t0}

    answer = response.text.replace("【", "[").replace("】", "]")
    
    return {"llm_answer": response.text, "raw_results": results, "timings": timings}
