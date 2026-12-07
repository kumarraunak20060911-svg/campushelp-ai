# CampusHelp AI — Lab Log

## Stage 2: Search Comparison (Top-3)

| Question | Keyword result | Semantic result | Hybrid result | Winner | One-line reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Q1: What is Form F1.3 used for? | good (`chunk_58`, `chunk_32`, `chunk_57`) | okay (`chunk_33`, `chunk_34`, `chunk_32`) | good (`chunk_58`, `chunk_32`, `chunk_33`) | Keyword / Hybrid | Exact token match on `F1.3` ranked `chunk_58` first in Keyword and Hybrid. |
| Q2: What happens if I miss an exam because I am sick? | okay (`chunk_8`, `chunk_30`, `chunk_16`) | good (`chunk_28`, `chunk_23`, `chunk_24`) | good (`chunk_8`, `chunk_28`, `chunk_30`) | Hybrid | Semantic search captured illness/make-up rules (`chunk_28`) while RRF retained exam context (`chunk_8`, `chunk_30`). |
| Q3: What happens if my attendance is below 75 percent and I get FA? | good (`chunk_22`, `chunk_23`, `chunk_15`) | good (`chunk_23`, `chunk_24`, `chunk_22`) | good (`chunk_23`, `chunk_22`, `chunk_18`) | Hybrid | Both exact (`75`, `FA`) and semantic attendance/FA chunks surfaced consistently at the top. |
| Q4: What is the hostel entry time? | good (`chunk_56`, `chunk_55`, `chunk_54`) | good (`chunk_56`, `chunk_55`, `chunk_52`) | good (`chunk_56`, `chunk_55`, `chunk_54`) | Hybrid | Both keyword and semantic retrievers surfaced `chunk_56` and `chunk_55` containing the hostel entry policy. |

## Stage 4: Stress Test & Analysis

### 1. No RAG Hallucination vs. RAG Grounding
* **Question:** `What is the hostel entry time?`
* **Observation:** Without RAG (`search_mode="none"`), the model answers from general priors or guesses without access to the rulebook's local rules. With Hybrid Search and the grounded prompt, CampusHelp AI restricts its answer to the retrieved handbook chunks and cites the chunk IDs used.

### 2. Keyword vs. Semantic vs. Hybrid
* **Where Keyword beat Semantic:** Exact identifiers and form codes such as `Form F1.3`, where exact lexical tokens match directly (`chunk_58` ranked #1 in BM25 vs. #3 in Semantic).
* **Where Semantic beat Keyword:** Paraphrased conceptual questions such as asking about being "sick" for an exam where meaning matters more than exact words (`chunk_28` ranked #1 in Semantic).
* **How Hybrid performed:** Reciprocal Rank Fusion (`k = 60`) merged both ranked lists so exact codes and conceptual matches both remained in the Top-3 without relying on a single retrieval method.

### 3. Refusal on Unanswerable Question
* **Question:** `Who won the 2026 Cricket World Cup?`
* **Observation:** Because the handbook is limited to NITK academic and hostel regulations and the system prompt instructs the model to answer only from the provided context, the RAG pipeline refuses with `'I could not find this information in the campus handbook.'` rather than answering from outside knowledge.

## Section II Takeaways (Gao et al., arXiv:2312.10997)

* **Indexing:** Splitting `campus_handbook.txt` into 500-character chunks with 50-character overlap and indexing them in both ChromaDB and BM25 mirrors the indexing phase that transforms raw documents into searchable representations.
* **Retrieval:** Comparing BM25 keyword search, dense vector retrieval, and RRF hybrid search reflects how hybrid retrieval combines exact lexical matching with dense semantic matching to improve recall across query types.
* **Generation:** Passing only Top-3 retrieved chunks labeled with Chunk IDs alongside a strict grounding and refusal instruction constrains generation to retrieved context and supports source citations.
