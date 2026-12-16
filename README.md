# Model Advisor Chatbot

Recommends frontier (closed) or open-weights models for a described situation, with reasons and differences.

## Run
1. Python 3.10+.
2. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (any OpenAI-compatible API, including a local Ollama/vLLM server).
4. `python app.py`, then open http://localhost:3000.

## How it works
The Flask backend (`app.py`) calls the LLM through LangChain (`langchain-openai`'s `ChatOpenAI`), pointed at `LLM_BASE_URL`.

## Keeping it unbiased
- The system prompt in `app.py` requires vendor neutrality, trade-offs for every pick, and no invented benchmarks or prices.
- `models.json` lists models alphabetically, with strengths and limits for both groups. Update it and `last_reviewed` regularly.
- The LLM you run it on may belong to a vendor in the catalog. For the least conflict of interest, use a model from a vendor-neutral host, or compare answers from two different backing models.
