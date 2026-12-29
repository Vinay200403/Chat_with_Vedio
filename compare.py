import runpy
import shutil
import sys
import time
from types import SimpleNamespace

import core

provider, url = sys.argv[1], sys.argv[2]

if provider == "gemini":
    import os
    from google import genai
    gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def generate(prompt, retries=3):
        for attempt in range(retries):
            try:
                return gemini.models.generate_content(model="gemini-3.8-flash", contents=prompt)
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)

    core.generate_with_retry = generate

original_query = core.query_video

def query_and_save(collection, question, **kwargs):
    result = original_query(collection, question, **kwargs)
    with open(f"answers_{provider}.txt", "a", encoding="utf-8") as f:
        f.write(f"Q: {question}\n{result['llm_answer']}\n\n")
    return result

core.query_video = query_and_save
sys.argv = ["benchmark.py", url]
runpy.run_path("benchmark.py", run_name="__main__")
shutil.copy("results.csv", f"results_{provider}.csv")