\# 💳 HDFC Credit Card Assistant (RAG Chatbot)



Ask questions about HDFC credit card fees, interest and rules, and get answers grounded in the official MITC document, with page citations.



!\[screenshot](screenshot.png)



\## Why

Card fees are buried in 50-page PDFs. A general LLM gives generic answers (e.g. "$30–40 late fee"). This bot answers from the bank's own document and cites the page.



\## How it works

PDF → clean → chunk (1000 chars, 150 overlap) → embed (Gemini) → ChromaDB

Question → MMR retrieval (top 6) → grounded prompt → Gemini → answer + sources



\## Evaluation

| Stage | Answer accuracy |

|---|---|

| Baseline | 78% |

| Stricter prompt + MMR retrieval | 89% |

| Corrected a wrong test label | 100% (12-question eval set) |



Retrieval hit rate: 100%. Includes out-of-scope questions to check the bot refuses instead of hallucinating.



\## Lessons learned

\- \*\*Data quality first:\*\* one PDF had about 61k characters per page from hidden text layers, which would have bloated the index 13×. Caught by profiling.

\- \*\*Resumable ingestion:\*\* stable chunk IDs and stale-chunk sync, safe under free-tier rate limits.

\- \*\*Separate retrieval from generation in evaluation\*\* to find where failures come from.

\- \*\*Validate the test set too:\*\* one "failure" was a wrong ground-truth label.



\## Tech stack

Python · LangChain · Gemini (LLM + embeddings) · ChromaDB · Streamlit



\## Run it

1\. `pip install -r requirements.txt`

2\. Add `GOOGLE\_API\_KEY=...` to a `.env` file

3\. Download the HDFC credit card MITC PDF into `data/`

4\. `python ingest.py` (build the index)

5\. `streamlit run app.py`

6\. `python evaluate.py` (run the evaluation)



\## Roadmap

Multi-bank comparison · fee-calculator tool (agentic) · accuracy dashboard · fee-change tracker

