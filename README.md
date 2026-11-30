# YouTube RAG Chatbot

A conversational Retrieval-Augmented Generation (RAG) chatbot that answers questions grounded strictly in YouTube video transcripts, built with a **Two-Stage Retrieve-Then-Rerank** pipeline, a **Streamlit** web interface, and an automated **DeepEval** regression suite.

## Demo

![YouTube RAG Chatbot - Light Mode](assets/Script_loaded.png)

![YouTube RAG Chatbot - Dark Mode](assets/Q-A&Chunks.png)

## Key Features

- **Two-Stage Retrieve-Then-Rerank:** Fetches the top 10 candidate chunks with FAISS (`all-MiniLM-L6-v2`) and reranks them locally with a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to keep the top 6 highest-signal chunks.
- **Conversation Memory:** Rewrites follow-up questions into standalone queries using chat history before retrieval.
- **Transparent Grounding:** Displays the exact 6 reranked transcript chunks inside an expandable **Retrieved Context** section under every answer.
- **Polished Streamlit UI:** Supports full YouTube URLs or raw video IDs, embedded video previews, clickable starter prompts, pinned chat input, and native Light/Dark theming via `.streamlit/config.toml`.
- **Automated Evaluation Suite:** Includes a 24-case golden dataset (factual, reasoning, out-of-scope, and adversarial prompts) graded with DeepEval.

## Architecture

1. **Transcript Ingestion:** Fetches English/Hindi captions via `youtube-transcript-api` and splits them into 500-character chunks with 100-character overlap.
2. **Stage 1 — Vector Search:** Embeds chunks locally with Hugging Face `all-MiniLM-L6-v2` and retrieves `Fetch K = 10` candidates from FAISS.
3. **Stage 2 — Cross-Encoder Reranking:** Scores `(query, chunk)` pairs using `ms-marco-MiniLM-L-6-v2` and selects the `Top K = 6` chunks (~3,000 characters).
4. **Grounded Generation:** Uses `gemini-3.1-flash-lite` to answer strictly from the retrieved context and refuse out-of-scope questions.

## Evaluation Results (DeepEval — 24 Golden Cases)

Cutting chunk size from 1000 to 500 improved precision but caused an 18.1-point recall drop (`Candidate v1`). Adding a local Cross-Encoder reranker and restoring the context budget (`Top K = 6` in `Candidate v3`) recovered 100% of baseline recall (90.5% on answerable queries) while improving precision, relevancy, and faithfulness.

| Metric | Baseline (`1000/200`, K=3) | Candidate v1 (`500/100`, K=3) | Candidate v2 (`Fetch 10 -> K=4`) | **Candidate v3 (`Fetch 10 -> K=6`)** | Delta vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Faithfulness** | 0.9419 | 0.9569 | 0.9726 | **0.9641** | **+0.0222** |
| **Answer Relevancy** | 0.8378 | 0.8958 | 0.9190 | **0.9028** | **+0.0650** |
| **Contextual Precision** | 0.5451 | 0.5903 | 0.6030 | **0.6082** | **+0.0631** |
| **Contextual Recall** | 0.7917 | 0.6111 | 0.7083 | **0.7917** | **0.0000** |
| **P50 Latency** | — | 40.98s | 1.46s | **4.54s** | — |

## Project Structure

```text
## Project Structure

```text
YT_RAG_Chatbot/
├── assets/
│   ├── Script_loaded.png    # Video loaded & indexed UI screenshot
│   └── Q-A&Chunks.png       # Q&A with expanded reranked chunks
├── evals/
│   ├── golden_dataset.json  # 24 evaluation test cases
│   ├── metric_registry.json # Regression thresholds
│   ├── build_baseline.py    # Baseline aggregation script
│   ├── run_eval.py          # DeepEval runner
│   ├── compare.py           # Baseline vs. candidate comparison
│   ├── baseline.json        # Averaged baseline report
│   ├── baseline1.json       # Baseline run 1
│   ├── baseline2.json       # Baseline run 2
│   ├── candidate.json       # Candidate v1 report
│   ├── candidatev2.json     # Candidate v2 report
│   └── candidatev3.json     # Candidate v3 (production) report
├── .gitignore
├── app.py                   # Terminal (CLI) version
├── streamlit_app.py         # Main Streamlit web UI (keep only if present below requirements.txt)
├── requirements.txt
└── README.md
```
```

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/kaushalb26/RAG_YT_Chatbot.git
cd YT_RAG_Chatbot
python -m venv .venv
```

Activate the virtual environment and install packages:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
# Optional: only needed to run DeepEval LLM-as-a-judge scripts
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the App

**Web UI (Recommended):**
```bash
streamlit run streamlit_app.py
```
*(Switch between Light, Dark, and System themes via the top-right **⋮ -> Settings** menu.)*

**Terminal CLI Version:**
```bash
python app.py
```

**Compare Saved Evaluation Runs:**
```bash
cd evals
python compare.py
```

## Tech Stack

- **LLM:** Google Gemini (`gemini-3.1-flash-lite`) via `langchain-google-genai`
- **Orchestration:** LangChain
- **Vector Store & Embeddings:** FAISS + Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`)
- **Reranker:** Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Frontend:** Streamlit
- **Evaluation:** DeepEval