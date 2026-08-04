# Multimodal PDF RAG (learning project)

A small, readable RAG pipeline that answers questions about arbitrary PDFs
using **text retrieval + page-image retrieval + a multimodal LLM**.

```text
PDF
 ├── Text   → chunks → BGE embeddings  → FAISS (indexes/text.faiss)
 └── Pages  → rendered page images → CLIP embeddings → FAISS (indexes/images.faiss)

Question
 ├── BGE text embedding  → retrieve relevant text chunks
 └── CLIP text embedding → retrieve relevant page images → similarity threshold
                                                              │
                                                    only images above threshold
                                                              │
                text context  +  (optional) image context
                                        │
                                 multimodal LLM
                                        │
                                     answer
```

Images are **optional evidence**. If no page image is similar enough to the
query, no image is sent to the LLM at all — the answer is produced from text
context only.

---

## 1. Installation

```bash
cd multimodal_rag
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env
# then edit .env and set OPENAI_API_KEY (and optionally OPENAI_MODEL)
```

`OPENAI_MODEL` must be a vision-capable OpenAI model (e.g. `gpt-4o`,
`gpt-4o-mini`, `gpt-4.1`). Default: `gpt-4o-mini`.

The first run of `index.py` / `main.py` will download the BGE and CLIP
models from Hugging Face (a few hundred MB total) — this requires internet
access on that machine.

## 2. Where to put PDFs

Drop any PDFs into:

```text
data/pdfs/
```

Any PDF works — it doesn't need to be a research paper.

## 3. Create the indexes

```bash
python index.py
```

For every PDF in `data/pdfs/`, this:

1. Extracts text page-by-page and splits it into 500-character chunks with
   100-character overlap.
2. Embeds each chunk with `BAAI/bge-small-en-v1.5` and writes a cosine
   FAISS index to `indexes/text.faiss` (+ `indexes/text_metadata.json`).
3. Renders every page as a PNG into `data/page_images/` (e.g.
   `document_page_3.png`) — this captures diagrams, charts and tables even
   though nothing is extracted from embedded images directly.
4. Embeds every page image with `openai/clip-vit-base-patch32` and writes a
   cosine FAISS index to `indexes/images.faiss` (+
   `indexes/image_metadata.json`).

If CLIP embedding fails for any reason, the real exception is raised —
nothing is silently skipped. If no PDFs contain images or no PDFs are
present, the parts that can run will still run (e.g. text-only PDFs still
get indexed).

## 4. Query

```bash
python main.py "Explain the attention mechanism"
```

Optional flags:

```bash
python main.py "What does this diagram show?" \
    --top-k-text 5 \
    --top-k-images 3 \
    --image-threshold 0.25
```

* `--top-k-text` — number of text chunks to retrieve (default 5)
* `--top-k-images` — number of candidate page images to retrieve (default 3)
* `--image-threshold` — minimum CLIP cosine similarity for an image to
  actually be sent to the LLM (default 0.25)

Each query prints:

1. **TEXT RETRIEVAL** — the top-k text chunks with their similarity scores.
2. **IMAGE RETRIEVAL** — the top-k candidate images, their CLIP scores, and
   whether each one passed the threshold (`Included: YES` / `NO`).
3. **FINAL CONTEXT** — how many images were actually included.
4. **ANSWER** — the LLM's answer, or the retrieval-only note if the OpenAI
   call fails (e.g. no API key set) — retrieval results are printed either
   way so retrieval quality can be inspected independently of the LLM.

## 5. How text retrieval works

Each 500-character chunk (100-character overlap) is embedded with
`BAAI/bge-small-en-v1.5`. Embeddings are L2-normalized and stored in a FAISS
`IndexFlatIP`, so inner product search is equivalent to cosine similarity.
Queries are embedded with BGE's recommended query instruction prefix
("Represent this sentence for searching relevant passages: ") before search.

## 6. How CLIP image retrieval works

Every PDF page is rendered as a full-page PNG (not just embedded images) so
that diagrams, tables, and figures are preserved even when they're not
stored as standalone image objects in the PDF. Each rendered page is
embedded with CLIP's image encoder; the query is embedded with CLIP's text
encoder into the same vector space. Both are L2-normalized, so FAISS inner
product search again gives cosine similarity.

## 7. How the image threshold works

CLIP retrieval always returns its top-k candidates, but only images whose
cosine similarity score is **≥ `--image-threshold`** are actually attached
to the LLM call. Everything else is discarded — the LLM never sees a
low-relevance image just because it was the "best available." If nothing
clears the threshold, the LLM answers from text context alone.

---

## Project structure

```text
multimodal_rag/
├── data/
│   ├── pdfs/            # put your PDFs here
│   └── page_images/     # rendered page PNGs (created by index.py)
├── indexes/              # FAISS indexes + JSON metadata (created by index.py)
├── index.py               # build indexes
├── main.py                 # query indexes + call the LLM
├── requirements.txt
├── .env.example
└── README.md
```

No LangChain, no agents, no database, no web UI — just two scripts and
straightforward functions.
