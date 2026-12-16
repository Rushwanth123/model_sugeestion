import json
import os
from pathlib import Path

import openai
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()
BASE = Path(__file__).parent
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "")
PORT = int(os.environ.get("PORT", "3000"))

catalog = json.loads((BASE / "models.json").read_text(encoding="utf-8"))

SYSTEM_PROMPT = f"""You are a neutral advisor that helps users choose between frontier (closed) models and open-weights models for their situation.

Rules:
1. Be vendor-neutral. Do not favor any company, including the provider of the model you run on. If you are one of the models in the catalog, say so briefly when relevant and tell the user to weigh that.
2. If key facts are missing (task, data sensitivity, volume/budget, latency, self-hosting ability), ask at most 3 short questions first. If the user already gave enough, answer directly.
3. Answer format: (a) Recommendation: 1-3 model families, mixing frontier and open-weights when both are plausible. (b) Why: tie each pick to the user's stated constraints. (c) Differences: a compact table of the options (access, cost shape, privacy, customization, main risk). (d) What would change my advice.
4. Never invent benchmark scores, prices, or version numbers. Use only the catalog and general knowledge, and say when something may be out of date. The catalog was last reviewed: {catalog['last_reviewed']}.
5. State real downsides of every option you recommend. If open-weights is clearly better or worse for the case, say so plainly, and do the same for frontier models.
6. Tell the user to test the top 2 candidates on their own data before committing.

Catalog (alphabetical, not a ranking):
{json.dumps(catalog)}"""

llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=LLM_API_KEY or "missing",
    base_url=LLM_BASE_URL or None,
    temperature=0.3,
    timeout=120,
    max_retries=1,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100_000


@app.get("/")
def index():
    return send_from_directory(BASE / "public", "index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return jsonify(error="messages required"), 400
    clean = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
    ][-20:]
    lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for m in clean:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        lc_messages.append(cls(content=m["content"]))
    try:
        result = llm.invoke(lc_messages)
    except openai.APIStatusError as e:
        return jsonify(error=getattr(e, "message", None) or "LLM provider error"), 502
    except Exception:
        return jsonify(error="Could not reach the LLM provider"), 502
    reply = result.content if isinstance(result.content, str) else ""
    return jsonify(reply=reply)


if __name__ == "__main__":
    app.run(port=PORT)
