"""
main.py

Query the indexes built by index.py:

  1. Embed the query with BGE -> retrieve top-k text chunks.
  2. Embed the query with CLIP's text encoder -> retrieve top-k page images.
  3. Keep only images above --image-threshold.
  4. Send the question + text context + (optional) images to a multimodal
     OpenAI model.
  5. Print retrieval debug info and the final answer.

Run:
    python main.py "Explain the attention mechanism"
    python main.py "What does this diagram show?" --top-k-images 3 --image-threshold 0.3
"""

import os

# faiss and torch/transformers each bundle their own OpenMP runtime. Loading
# both in one process (as we do here) makes the runtime detect a duplicate
# libomp and abort with a segfault on macOS. These must be set BEFORE faiss,
# torch, or transformers are imported anywhere in the process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import base64
import json
from pathlib import Path

import faiss
import numpy as np
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

load_dotenv()

INDEX_DIR = Path("indexes")

TEXT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

DEFAULT_TOP_K_TEXT = 5
DEFAULT_TOP_K_IMAGES = 3
DEFAULT_IMAGE_THRESHOLD = 0.25

# BGE models are trained to use this instruction prefix on the *query* side
# only (not on the passages that were embedded during indexing).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

PROMPT_TEMPLATE = """Answer the user's question using the supplied context.

Use the text and images together when useful.

If an image is provided, only use it when it actually supports the answer.

If the supplied context is insufficient, say that the information is insufficient.

Do not invent information.

Cite text sources using [1], [2], etc.

Question:
{question}

Text context:
{text_context}
"""


# --------------------------------------------------------------------------
# Loading indexes
# --------------------------------------------------------------------------

def load_text_index():
    index_path = INDEX_DIR / "text.faiss"
    meta_path = INDEX_DIR / "text_metadata.json"

    if not index_path.exists() or not meta_path.exists():
        return None, None

    index = faiss.read_index(str(index_path))
    with open(meta_path) as f:
        metadata = json.load(f)
    return index, metadata


def load_image_index():
    index_path = INDEX_DIR / "images.faiss"
    meta_path = INDEX_DIR / "image_metadata.json"

    if not index_path.exists() or not meta_path.exists():
        return None, None

    index = faiss.read_index(str(index_path))
    with open(meta_path) as f:
        metadata = json.load(f)
    return index, metadata


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

def retrieve_text(query, index, metadata, top_k):
    if index is None or index.ntotal == 0:
        return []

    model = SentenceTransformer(TEXT_MODEL_NAME)
    query_vec = model.encode(
        [BGE_QUERY_INSTRUCTION + query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    top_k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        results.append({
            "text": meta["text"],
            "source": meta["source"],
            "page": meta["page"],
            "score": float(score),
        })
    return results


def retrieve_images(query, index, metadata, top_k, threshold):
    if index is None or index.ntotal == 0:
        return []

    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    clip_model.eval()

    inputs = clip_processor(text=[query], return_tensors="pt", padding=True)

    with torch.no_grad():
        text_features = clip_model.get_text_features(**inputs)

    query_vec = text_features[0].numpy().astype("float32")
    query_vec = query_vec / np.linalg.norm(query_vec)
    query_vec = query_vec.reshape(1, -1)

    top_k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        results.append({
            "path": meta["path"],
            "source": meta["source"],
            "page": meta["page"],
            "score": float(score),
            "included": bool(score >= threshold),
        })
    return results


# --------------------------------------------------------------------------
# LLM call
# --------------------------------------------------------------------------

def encode_image_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_text_context(text_results):
    if not text_results:
        return "(no relevant text found)"

    lines = []
    for i, r in enumerate(text_results, start=1):
        lines.append(f"[{i}] ({r['source']}, page {r['page']})\n{r['text']}")
    return "\n\n".join(lines)


def call_llm(question, text_results, included_images):
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment/.env file.")

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    text_context = build_text_context(text_results)
    prompt = PROMPT_TEMPLATE.format(question=question, text_context=text_context)

    content = [{"type": "text", "text": prompt}]
    for img in included_images:
        b64 = encode_image_base64(img["path"])
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}],
    )
    return response.choices[0].message.content


# --------------------------------------------------------------------------
# Debug printing
# --------------------------------------------------------------------------

def print_text_retrieval(text_results):
    print("\n================ TEXT RETRIEVAL ================\n")
    if not text_results:
        print("(no text results)")
        return
    for i, r in enumerate(text_results, start=1):
        print(f"[{i}] {r['source']}, page {r['page']}")
        print(f"Score: {r['score']:.2f}")
        print(r["text"])
        print()


def print_image_retrieval(image_results):
    print("================ IMAGE RETRIEVAL ================\n")
    if not image_results:
        print("(no image results)")
        return
    for i, r in enumerate(image_results, start=1):
        print(f"[{i}] {r['source']}, page {r['page']}")
        print(f"CLIP Score: {r['score']:.2f}")
        print(f"Included: {'YES' if r['included'] else 'NO'}")
        print()


def print_final_context(included_images):
    print("================ FINAL CONTEXT ================\n")
    print(f"Images included: {len(included_images)}\n")


def print_answer(answer):
    print("================ ANSWER ================\n")
    print(answer)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Query the multimodal PDF RAG system.")
    parser.add_argument("question", type=str, help="The question to ask.")
    parser.add_argument("--top-k-text", type=int, default=DEFAULT_TOP_K_TEXT)
    parser.add_argument("--top-k-images", type=int, default=DEFAULT_TOP_K_IMAGES)
    parser.add_argument("--image-threshold", type=float, default=DEFAULT_IMAGE_THRESHOLD)
    return parser.parse_args()


def main():
    args = parse_args()

    text_index, text_metadata = load_text_index()
    image_index, image_metadata = load_image_index()

    if text_index is None and image_index is None:
        print("No indexes found. Run `python index.py` first.")
        return

    text_results = retrieve_text(args.question, text_index, text_metadata, args.top_k_text)
    print_text_retrieval(text_results)

    image_results = retrieve_images(
        args.question, image_index, image_metadata, args.top_k_images, args.image_threshold
    )
    print_image_retrieval(image_results)

    included_images = [r for r in image_results if r["included"]]
    print_final_context(included_images)

    try:
        answer = call_llm(args.question, text_results, included_images)
        print_answer(answer)
    except Exception as e:
        print("================ ANSWER ================\n")
        print(f"Could not get an answer from the LLM: {e}")
        print("Retrieval results above are still valid and can be inspected independently.")


if __name__ == "__main__":
    main()
