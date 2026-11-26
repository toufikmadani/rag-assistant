# Architecture

## 1. Indexing phase (`python main.py ingest`)
1. **Loader** (`loader.py`): reads every `.pdf`, `.txt`, `.md` file under `data/documents/`. Each PDF page becomes one `Document` with its page number.
2. **Chunker** (`chunker.py`): splits text into chunks of ~500 characters with 100 characters of overlap, cutting at sentence ends when possible so that ideas are not broken in the middle.
3. **Embedder** (`embedder.py`): converts each chunk to a 384-dimensional vector with `paraphrase-multilingual-MiniLM-L12-v2`. Vectors are L2-normalised, so inner product equals cosine similarity.
4. **Vector store** (`vector_store.py`): vectors go into a FAISS `IndexFlatIP`. The index (`faiss.index`) and metadata (`chunks.json`: text, source, page) are saved in `index/`.

## 2. Query phase (`python main.py ask "..."`)
1. The question is embedded with the same model.
2. FAISS returns the `top_k` (default 4) most similar chunks.
3. The chunks are inserted in a prompt that tells the LLM to answer **only** from the context and in the language of the question.
4. **LLM** (`llm.py`): Ollama generates the answer. If Ollama is unreachable, the pipeline returns the retrieved passages (retrieval-only mode).
5. The answer is returned with its sources (file, page, similarity score).

## 3. Design choices
| Choice | Reason |
|---|---|
| Multilingual embedding model | Documents and questions may be in Arabic, French or English |
| FAISS | Fast, local, no server needed |
| Ollama | Free, private, no API key |
| Retrieval-only fallback | The project stays demonstrable without a GPU/LLM |
| Context-only prompt | Reduces hallucinations |

## 4. Parameters
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: precision vs. context trade-off
- `TOP_K`: how many passages are given to the LLM
