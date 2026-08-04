# """
# index.py

# Builds the RAG indexes from every PDF in data/pdfs/:

#   1. Extract text from each page.
#   2. Split text into overlapping chunks -> embed with BGE -> FAISS text index.
#   3. Render every page to a PNG image -> embed with CLIP -> FAISS image index.

# Run:
#     python index.py
# """

# import os

# # faiss and torch/transformers each bundle their own OpenMP runtime. Loading
# # both in one process (as we do here) makes the runtime detect a duplicate
# # libomp and abort with a segfault on macOS. These must be set BEFORE faiss,
# # torch, or transformers are imported anywhere in the process.
# os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# os.environ.setdefault("OMP_NUM_THREADS", "1")
# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# import json
# from pathlib import Path

# import faiss
# import fitz  # PyMuPDF
# import numpy as np
# import torch
# from PIL import Image
# from sentence_transformers import SentenceTransformer
# from transformers import CLIPModel, CLIPProcessor

# # --------------------------------------------------------------------------
# # Config
# # --------------------------------------------------------------------------

# PDF_DIR = Path("data/pdfs")
# PAGE_IMAGES_DIR = Path("data/page_images")
# INDEX_DIR = Path("indexes")

# CHUNK_SIZE = 500
# CHUNK_OVERLAP = 100

# TEXT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# # Resolution used when rendering PDF pages to images.
# # 2.0 == 144 DPI (PyMuPDF default page is 72 DPI), a reasonable balance
# # between legibility for the LLM and file size.
# RENDER_ZOOM = 2.0


# # --------------------------------------------------------------------------
# # Text extraction + chunking
# # --------------------------------------------------------------------------

# def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
#     """Split text into overlapping character chunks."""
#     text = text.strip()
#     if not text:
#         return []

#     chunks = []
#     start = 0
#     step = chunk_size - overlap
#     while start < len(text):
#         chunk = text[start:start + chunk_size].strip()
#         if chunk:
#             chunks.append(chunk)
#         start += step
#     return chunks


# def extract_text_chunks(pdf_path):
#     """Extract text page-by-page from a PDF and split it into chunks.

#     Returns a list of dicts: {"text": ..., "source": ..., "page": ...}
#     """
#     chunks_meta = []
#     doc = fitz.open(pdf_path)
#     try:
#         for page_index in range(len(doc)):
#             page = doc[page_index]
#             page_text = page.get_text()
#             for chunk in chunk_text(page_text):
#                 chunks_meta.append({
#                     "text": chunk,
#                     "source": pdf_path.name,
#                     "page": page_index + 1,  # 1-indexed for humans
#                 })
#     finally:
#         doc.close()
#     return chunks_meta


# # --------------------------------------------------------------------------
# # Page rendering (images)
# # --------------------------------------------------------------------------

# def render_pages_to_images(pdf_path, output_dir=PAGE_IMAGES_DIR):
#     """Render every page of a PDF to a PNG file.

#     Returns a list of dicts: {"path": ..., "source": ..., "page": ...}
#     """
#     output_dir.mkdir(parents=True, exist_ok=True)
#     image_meta = []

#     doc = fitz.open(pdf_path)
#     try:
#         matrix = fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM)
#         stem = pdf_path.stem
#         for page_index in range(len(doc)):
#             page = doc[page_index]
#             pix = page.get_pixmap(matrix=matrix)

#             image_filename = f"{stem}_page_{page_index + 1}.png"
#             image_path = output_dir / image_filename
#             pix.save(str(image_path))

#             image_meta.append({
#                 "path": str(image_path),
#                 "source": pdf_path.name,
#                 "page": page_index + 1,
#             })
#     finally:
#         doc.close()

#     return image_meta


# # --------------------------------------------------------------------------
# # Text embeddings (BGE) -> FAISS
# # --------------------------------------------------------------------------

# def build_text_index(all_chunks_meta):
#     """Embed text chunks with BGE and build a cosine-similarity FAISS index."""
#     if not all_chunks_meta:
#         print("No text chunks found. Skipping text index.")
#         return

#     print(f"Loading text embedding model: {TEXT_MODEL_NAME}")
#     model = SentenceTransformer(TEXT_MODEL_NAME)

#     texts = [c["text"] for c in all_chunks_meta]
#     print(f"Embedding {len(texts)} text chunks...")
#     embeddings = model.encode(
#         texts,
#         batch_size=32,
#         show_progress_bar=True,
#         normalize_embeddings=True,  # so inner product == cosine similarity
#         convert_to_numpy=True,
#     ).astype("float32")

#     dim = embeddings.shape[1]
#     index = faiss.IndexFlatIP(dim)
#     index.add(embeddings)

#     INDEX_DIR.mkdir(parents=True, exist_ok=True)
#     faiss.write_index(index, str(INDEX_DIR / "text.faiss"))
#     with open(INDEX_DIR / "text_metadata.json", "w") as f:
#         json.dump(all_chunks_meta, f, indent=2)

#     print(f"Saved text index with {index.ntotal} vectors -> indexes/text.faiss")


# # --------------------------------------------------------------------------
# # Image embeddings (CLIP) -> FAISS
# # --------------------------------------------------------------------------

# def build_image_index(all_image_meta):
#     """Embed rendered page images with CLIP and build a cosine-similarity FAISS index."""
#     if not all_image_meta:
#         print("No page images found. Skipping image index.")
#         return

#     print(f"Loading CLIP model: {CLIP_MODEL_NAME}")
#     # Any failure here (e.g. bad download, missing dependency) should be
#     # visible, not swallowed.
#     clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
#     clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
#     clip_model.eval()

#     embeddings = []
#     print(f"Embedding {len(all_image_meta)} page images...")
#     for meta in all_image_meta:
#         image = Image.open(meta["path"]).convert("RGB")
#         inputs = clip_processor(images=image, return_tensors="pt")

#         with torch.no_grad():
#             image_features = clip_model.get_image_features(**inputs)

#         vec = image_features[0].numpy().astype("float32")
#         vec = vec / np.linalg.norm(vec)
#         embeddings.append(vec)

#     embeddings = np.stack(embeddings).astype("float32")

#     dim = embeddings.shape[1]
#     index = faiss.IndexFlatIP(dim)
#     index.add(embeddings)

#     INDEX_DIR.mkdir(parents=True, exist_ok=True)
#     faiss.write_index(index, str(INDEX_DIR / "images.faiss"))
#     with open(INDEX_DIR / "image_metadata.json", "w") as f:
#         json.dump(all_image_meta, f, indent=2)

#     print(f"Saved image index with {index.ntotal} vectors -> indexes/images.faiss")


# # --------------------------------------------------------------------------
# # Main
# # --------------------------------------------------------------------------

# def main():
#     PDF_DIR.mkdir(parents=True, exist_ok=True)
#     pdf_paths = sorted(PDF_DIR.glob("*.pdf"))

#     if not pdf_paths:
#         print(f"No PDFs found in {PDF_DIR}/. Add PDFs and re-run.")
#         return

#     print(f"Found {len(pdf_paths)} PDF(s): {[p.name for p in pdf_paths]}")

#     all_chunks_meta = []
#     all_image_meta = []

#     for pdf_path in pdf_paths:
#         print(f"\n--- Processing {pdf_path.name} ---")

#         chunks_meta = extract_text_chunks(pdf_path)
#         print(f"Extracted {len(chunks_meta)} text chunks.")
#         all_chunks_meta.extend(chunks_meta)

#         image_meta = render_pages_to_images(pdf_path)
#         print(f"Rendered {len(image_meta)} page images.")
#         all_image_meta.extend(image_meta)

#     print("\n--- Building text index ---")
#     build_text_index(all_chunks_meta)

#     print("\n--- Building image index ---")
#     build_image_index(all_image_meta)

#     print("\nDone.")


# if __name__ == "__main__":
#     main()


"""
index.py

Build RAG indexes from PDFs in data/pdfs/.

Text:
    PDF text -> overlapping chunks -> BGE embeddings -> FAISS

Images:
    Embedded PDF images -> CLIP embeddings -> FAISS

Run:
    python index.py
"""

import io
import json
import os
from pathlib import Path

# Important for macOS: avoid OpenMP/threading conflicts between
# FAISS, PyTorch, and tokenizers.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import fitz
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PDF_DIR = Path("data/pdfs")
IMAGE_DIR = Path("data/extracted_images")
INDEX_DIR = Path("indexes")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TEXT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"


# ---------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split text into overlapping character chunks.
    """

    text = " ".join(text.split())

    if not text:
        return []

    if overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    chunks = []

    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start += step

    return chunks


# ---------------------------------------------------------------------
# Extract text
# ---------------------------------------------------------------------

def extract_text_chunks(pdf_path):
    """
    Extract text from every page and split it into chunks.

    Each chunk stores:
        text
        source PDF
        page number
    """

    chunks = []

    document = fitz.open(pdf_path)

    try:
        for page_number, page in enumerate(document, start=1):

            text = page.get_text()

            page_chunks = chunk_text(text)

            for chunk in page_chunks:
                chunks.append(
                    {
                        "text": chunk,
                        "source": pdf_path.name,
                        "page": page_number,
                    }
                )

    finally:
        document.close()

    return chunks


# ---------------------------------------------------------------------
# Extract embedded images
# ---------------------------------------------------------------------

def extract_images_from_pdf(pdf_path):
    """
    Extract embedded raster images from a PDF.

    Each image is saved as PNG and gets metadata containing:
        path
        source PDF
        page number
    """

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    image_metadata = []

    document = fitz.open(pdf_path)

    try:

        for page_number, page in enumerate(document, start=1):

            # Keep track of xrefs already extracted from this page.
            # The same embedded image can occur multiple times.
            seen_xrefs = set()

            images = page.get_images(full=True)

            for image_number, image_info in enumerate(images, start=1):

                xref = image_info[0]

                if xref in seen_xrefs:
                    continue

                seen_xrefs.add(xref)

                try:
                    image_data = document.extract_image(xref)

                    image_bytes = image_data["image"]

                    image = Image.open(
                        io.BytesIO(image_bytes)
                    ).convert("RGB")

                    filename = (
                        f"{pdf_path.stem}"
                        f"_page_{page_number}"
                        f"_image_{image_number}.png"
                    )

                    image_path = IMAGE_DIR / filename

                    image.save(image_path, format="PNG")

                    image_metadata.append(
                        {
                            "path": str(image_path),
                            "source": pdf_path.name,
                            "page": page_number,
                        }
                    )

                except Exception as error:
                    print(
                        f"Could not extract image "
                        f"from {pdf_path.name}, page {page_number}: "
                        f"{error}"
                    )

    finally:
        document.close()

    return image_metadata


# ---------------------------------------------------------------------
# Build text FAISS index
# ---------------------------------------------------------------------

def build_text_index(text_metadata):
    """
    BGE embeddings -> normalized vectors -> FAISS inner-product index.
    """

    if not text_metadata:
        print("No text chunks found. Skipping text index.")
        return

    print(
        f"Loading text embedding model: "
        f"{TEXT_MODEL_NAME}"
    )

    model = SentenceTransformer(TEXT_MODEL_NAME)

    texts = [
        item["text"]
        for item in text_metadata
    ]

    print(
        f"Embedding {len(texts)} text chunks..."
    )

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(
        index,
        str(INDEX_DIR / "text.faiss")
    )

    with open(
        INDEX_DIR / "text_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            text_metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Saved text index: "
        f"{index.ntotal} vectors"
    )


# ---------------------------------------------------------------------
# Build image FAISS index
# ---------------------------------------------------------------------

def build_image_index(image_metadata):
    """
    CLIP image embeddings -> normalized vectors -> FAISS index.
    """

    if not image_metadata:
        print(
            "No embedded images found. "
            "Skipping image index."
        )
        return

    print(
        f"Loading CLIP model: "
        f"{CLIP_MODEL_NAME}"
    )

    clip_model = CLIPModel.from_pretrained(
        CLIP_MODEL_NAME
    )

    clip_processor = CLIPProcessor.from_pretrained(
        CLIP_MODEL_NAME
    )

    clip_model.eval()

    embeddings = []

    print(
        f"Embedding {len(image_metadata)} images..."
    )

    for i, metadata in enumerate(
        image_metadata,
        start=1,
    ):

        image_path = metadata["path"]

        try:
            image = Image.open(
                image_path
            ).convert("RGB")

            inputs = clip_processor(
                images=image,
                return_tensors="pt",
            )

            with torch.no_grad():

                image_features = (
                    clip_model.get_image_features(
                        **inputs
                    )
                )

            vector = (
                image_features[0]
                .cpu()
                .numpy()
                .astype("float32")
            )

            norm = np.linalg.norm(vector)

            if norm == 0:
                print(
                    f"Skipping zero-vector image: "
                    f"{image_path}"
                )
                continue

            vector = vector / norm

            embeddings.append(vector)

        except Exception as error:

            print(
                f"Could not embed image "
                f"{image_path}: {error}"
            )

        if i % 10 == 0 or i == len(image_metadata):
            print(
                f"Processed {i}/{len(image_metadata)} images"
            )

    if not embeddings:
        print(
            "No images could be embedded. "
            "Skipping image index."
        )
        return

    embeddings = np.stack(
        embeddings
    ).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(
        index,
        str(INDEX_DIR / "images.faiss")
    )

    with open(
        INDEX_DIR / "image_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            image_metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Saved image index: "
        f"{index.ntotal} vectors"
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    PDF_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pdf_paths = sorted(
        PDF_DIR.glob("*.pdf")
    )

    if not pdf_paths:

        print(
            f"No PDFs found in {PDF_DIR}/"
        )

        print(
            "Add PDF files and run "
            "`python index.py` again."
        )

        return

    print(
        f"Found {len(pdf_paths)} PDF(s)"
    )

    print()

    all_text_metadata = []
    all_image_metadata = []

    # -------------------------------------------------------------
    # Extract everything
    # -------------------------------------------------------------

    for pdf_path in pdf_paths:

        print(
            f"Processing: {pdf_path.name}"
        )

        text_metadata = (
            extract_text_chunks(pdf_path)
        )

        print(
            f"  Text chunks: "
            f"{len(text_metadata)}"
        )

        all_text_metadata.extend(
            text_metadata
        )

        image_metadata = (
            extract_images_from_pdf(pdf_path)
        )

        print(
            f"  Embedded images: "
            f"{len(image_metadata)}"
        )

        all_image_metadata.extend(
            image_metadata
        )

        print()

    # -------------------------------------------------------------
    # Build indexes
    # -------------------------------------------------------------

    print(
        "=============================="
    )

    print(
        "BUILDING TEXT INDEX"
    )

    print(
        "=============================="
    )

    build_text_index(
        all_text_metadata
    )

    print()

    print(
        "=============================="
    )

    print(
        "BUILDING IMAGE INDEX"
    )

    print(
        "=============================="
    )

    build_image_index(
        all_image_metadata
    )

    print()

    print(
        "=============================="
    )

    print("INDEXING COMPLETE")

    print(
        "=============================="
    )

    print(
        f"Text chunks: "
        f"{len(all_text_metadata)}"
    )

    print(
        f"Embedded images: "
        f"{len(all_image_metadata)}"
    )

    print(
        f"Indexes saved in: "
        f"{INDEX_DIR}/"
    )


if __name__ == "__main__":
    main()

