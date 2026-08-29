from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import re
import pickle
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF import PdfReader


# ============================================================
# MEDICAL RAG APPLICATION
# ============================================================

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHUNKS_FILE = os.path.join(BASE_DIR, "chunks.pkl")
INDEX_FILE = os.path.join(BASE_DIR, "medical.index")
DOCUMENTS_FOLDER = os.path.join(BASE_DIR, "documents")

os.makedirs(DOCUMENTS_FOLDER, exist_ok=True)


# ============================================================
# 1. LOAD EXISTING MEDICAL CHUNKS
# ============================================================

print("\n" + "=" * 60)
print("             MEDICAL RAG SYSTEM")
print("=" * 60)

print("\nLoading medical chunks...")

if os.path.exists(CHUNKS_FILE):
    with open(CHUNKS_FILE, "rb") as file:
        all_chunks = pickle.load(file)
else:
    all_chunks = []

print("Chunks loaded successfully!")
print("Number of chunks:", len(all_chunks))


# ============================================================
# 2. LOAD EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# ============================================================
# 3. LOAD FAISS INDEX
# ============================================================

print("\nLoading FAISS index...")

if os.path.exists(INDEX_FILE):
    index = faiss.read_index(INDEX_FILE)
    print("FAISS index loaded successfully!")
    print("Number of vectors:", index.ntotal)
else:
    dimension = embedding_model.get_sentence_embedding_dimension()
    index = faiss.IndexFlatL2(dimension)
    print("New FAISS index created!")


# ============================================================
# 4. LOAD AI GENERATION MODEL
# ============================================================

print("\nLoading AI generation model...")

MODEL_NAME = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

generation_model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME
)

print("AI generation model loaded successfully!")


# ============================================================
# 5. TEXT CLEANING
# ============================================================

def clean_text(text):
    """
    Clean extracted PDF text.
    """

    if not text:
        return ""

    text = text.replace("\x00", " ")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 6. CREATE CHUNKS FROM TEXT
# ============================================================

def create_chunks(text, chunk_size=700, overlap=100):
    """
    Split document text into smaller chunks.
    """

    text = clean_text(text)

    if not text:
        return []

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end]).strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# ============================================================
# 7. EXTRACT TEXT FROM PDF
# ============================================================

def extract_pdf_text(pdf_path):
    """
    Extract text from every page of a PDF.
    """

    text_parts = []

    reader = PdfReader(pdf_path)

    for page in reader.pages:

        try:
            page_text = page.extract_text()

            if page_text:
                text_parts.append(page_text)

        except Exception:
            continue

    return clean_text("\n".join(text_parts))


# ============================================================
# 8. SAVE DATABASE
# ============================================================

def save_database():
    """
    Save chunks and FAISS index to disk.
    """

    with open(CHUNKS_FILE, "wb") as file:
        pickle.dump(all_chunks, file)

    faiss.write_index(index, INDEX_FILE)

    print("\nDatabase saved successfully!")


# ============================================================
# 9. GET TEXT FROM A CHUNK
# ============================================================

def get_chunk_text(chunk):
    """
    Supports different chunk formats.
    """

    if isinstance(chunk, str):
        return chunk

    if isinstance(chunk, dict):

        for key in ["text", "content", "chunk", "page_content"]:

            if key in chunk:
                return str(chunk[key])

        return str(chunk)

    return str(chunk)


# ============================================================
# 10. GET SOURCE NAME
# ============================================================

def get_chunk_source(chunk):
    """
    Get document/source name from a chunk.
    """

    if isinstance(chunk, dict):

        for key in ["source", "filename", "file", "document"]:

            if key in chunk:
                return str(chunk[key])

    return "Medical document"


# ============================================================
# 11. FIND MOST RELEVANT SENTENCES
# ============================================================

def find_relevant_sentences(chunks, question):
    """
    Find sentences most closely related to the question.
    """

    question_words = set(
        re.findall(r"\b[a-zA-Z0-9]+\b", question.lower())
    )

    candidates = []

    for chunk in chunks:

        text = get_chunk_text(chunk)

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if len(sentence) < 20:
                continue

            sentence_words = set(
                re.findall(
                    r"\b[a-zA-Z0-9]+\b",
                    sentence.lower()
                )
            )

            overlap = len(
                question_words.intersection(sentence_words)
            )

            candidates.append(
                (overlap, sentence)
            )

    candidates.sort(
        key=lambda x: x[0],
        reverse=True
    )

    selected = []

    for score, sentence in candidates[:8]:

        if score > 0:
            selected.append(sentence)

    return selected


# ============================================================
# 12. SEARCH MEDICAL KNOWLEDGE BASE
# ============================================================

def retrieve_documents(question, top_k=5):

    if index.ntotal == 0:

        return []

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved_chunks = []

    for distance, idx in zip(
        distances[0],
        indices[0]
    ):

        if idx < 0:
            continue

        if idx >= len(all_chunks):
            continue

        chunk = all_chunks[idx]

        retrieved_chunks.append(
            {
                "chunk": chunk,
                "distance": float(distance)
            }
        )

    return retrieved_chunks


# ============================================================
# 13. GENERATE AI ANSWER
# ============================================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return (
            "I could not find this information "
            "in the provided medical documents."
        )

    # --------------------------------------------------------
    # Create focused context
    # --------------------------------------------------------

    chunks_only = [
        item["chunk"]
        for item in retrieved_chunks
    ]

    relevant_sentences = find_relevant_sentences(
        chunks_only,
        question
    )

    if relevant_sentences:

        focused_context = " ".join(
            relevant_sentences[:6]
        )

    else:

        focused_context = " ".join(
            get_chunk_text(chunk)
            for chunk in chunks_only
        )

    # Limit context size
    focused_context = focused_context[:3500]

    # --------------------------------------------------------
    # FLAN-T5 prompt
    # --------------------------------------------------------

    prompt = f"""
You are a medical information assistant.

Answer the question ONLY using the information in the context.

Do not use outside knowledge.
Do not invent information.
Give a short, direct answer.

Context:
{focused_context}

Question:
{question}

Answer:
"""

    try:

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        outputs = generation_model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=4,
            do_sample=False
        )

        answer = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        ).strip()

        # ----------------------------------------------------
        # Check generated answer
        # ----------------------------------------------------

        if not answer:

            answer = relevant_sentences[0] if relevant_sentences else ""

        # Sometimes FLAN-T5 produces poor generic answers.
        # Use the relevant document sentence instead.
        bad_answers = [
            "i don't know",
            "i do not know",
            "not mentioned",
            "cannot answer",
            "i cannot answer"
        ]

        if answer.lower() in bad_answers:

            if relevant_sentences:
                answer = relevant_sentences[0]

        return answer

    except Exception as error:

        print("Generation error:", error)

        if relevant_sentences:

            return relevant_sentences[0]

        return get_chunk_text(
            chunks_only[0]
        )[:500]


# ============================================================
# 14. HOME ROUTE
# ============================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify(
        {
            "status": "success",
            "message": "Medical RAG API is running."
        }
    )


# ============================================================
# 15. ASK QUESTION API
# ============================================================

@app.route("/ask", methods=["POST"])
def ask_question():

    try:

        data = request.get_json()

        if not data:

            return jsonify(
                {
                    "error": "No JSON data received."
                }
            ), 400

        question = data.get(
            "question",
            ""
        ).strip()

        if not question:

            return jsonify(
                {
                    "error": "Please enter a medical question."
                }
            ), 400

        print("\n" + "=" * 60)
        print("QUESTION:")
        print(question)
        print("=" * 60)

        # ----------------------------------------------------
        # RETRIEVE
        # ----------------------------------------------------

        print("Searching medical knowledge base...")

        retrieved = retrieve_documents(
            question,
            top_k=5
        )

        print(
            "Retrieved chunks:",
            len(retrieved)
        )

        # ----------------------------------------------------
        # ANSWER
        # ----------------------------------------------------

        print("Generating answer...")

        answer = generate_answer(
            question,
            retrieved
        )

        # ----------------------------------------------------
        # SOURCES
        # ----------------------------------------------------

        sources = []

        for item in retrieved:

            chunk = item["chunk"]

            source_name = get_chunk_source(
                chunk
            )

            text = get_chunk_text(
                chunk
            )

            sources.append(
                {
                    "source": source_name,
                    "text": text[:1000]
                }
            )

        print("ANSWER:")
        print(answer)

        return jsonify(
            {
                "question": question,
                "answer": answer,
                "sources": sources
            }
        )

    except Exception as error:

        print(
            "ERROR in /ask:",
            str(error)
        )

        return jsonify(
            {
                "error": str(error)
            }
        ), 500


# ============================================================
# 16. UPLOAD MEDICAL DOCUMENTS
# ============================================================

@app.route("/upload", methods=["POST"])
def upload_documents():

    global all_chunks
    global index

    try:

        if "documents" not in request.files:

            # Also support a single "file" field
            if "file" in request.files:
                uploaded_files = request.files.getlist("file")
            else:
                return jsonify(
                    {
                        "error":
                        "No documents were uploaded."
                    }
                ), 400

        else:

            uploaded_files = request.files.getlist(
                "documents"
            )

        if not uploaded_files:

            return jsonify(
                {
                    "error":
                    "Please select at least one PDF."
                }
            ), 400

        total_new_chunks = 0
        uploaded_names = []

        # ----------------------------------------------------
        # PROCESS EACH PDF
        # ----------------------------------------------------

        for uploaded_file in uploaded_files:

            if not uploaded_file:

                continue

            filename = uploaded_file.filename

            if not filename:

                continue

            if not filename.lower().endswith(".pdf"):

                continue

            # Remove unsafe characters
            safe_filename = re.sub(
                r"[^a-zA-Z0-9._-]",
                "_",
                filename
            )

            pdf_path = os.path.join(
                DOCUMENTS_FOLDER,
                safe_filename
            )

            uploaded_file.save(
                pdf_path
            )

            print(
                "\nProcessing:",
                safe_filename
            )

            # ------------------------------------------------
            # EXTRACT TEXT
            # ------------------------------------------------

            text = extract_pdf_text(
                pdf_path
            )

            if not text:

                print(
                    "No text found:",
                    safe_filename
                )

                continue

            # ------------------------------------------------
            # CREATE CHUNKS
            # ------------------------------------------------

            new_text_chunks = create_chunks(
                text,
                chunk_size=700,
                overlap=100
            )

            # ------------------------------------------------
            # ADD SOURCE INFORMATION
            # ------------------------------------------------

            new_chunks = []

            for chunk_text in new_text_chunks:

                new_chunks.append(
                    {
                        "text": chunk_text,
                        "source": safe_filename
                    }
                )

            if not new_chunks:

                continue

            # ------------------------------------------------
            # CREATE EMBEDDINGS
            # ------------------------------------------------

            texts = [
                item["text"]
                for item in new_chunks
            ]

            embeddings = embedding_model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            embeddings = np.asarray(
                embeddings,
                dtype="float32"
            )

            # ------------------------------------------------
            # ADD TO FAISS
            # ------------------------------------------------

            if index.ntotal == 0:

                dimension = embeddings.shape[1]

                index = faiss.IndexFlatL2(
                    dimension
                )

            index.add(
                embeddings
            )

            # ------------------------------------------------
            # ADD TO CHUNKS DATABASE
            # ------------------------------------------------

            all_chunks.extend(
                new_chunks
            )

            total_new_chunks += len(
                new_chunks
            )

            uploaded_names.append(
                safe_filename
            )

            print(
                "Added chunks:",
                len(new_chunks)
            )

        # ----------------------------------------------------
        # SAVE UPDATED DATABASE
        # ----------------------------------------------------

        save_database()

        return jsonify(
            {
                "success": True,
                "message":
                    "Medical documents uploaded and indexed successfully.",
                "files": uploaded_names,
                "new_chunks":
                    total_new_chunks,
                "total_chunks":
                    len(all_chunks),
                "total_vectors":
                    index.ntotal
            }
        )

    except Exception as error:

        print(
            "UPLOAD ERROR:",
            str(error)
        )

        return jsonify(
            {
                "success": False,
                "error": str(error)
            }
        ), 500


# ============================================================
# 17. DATABASE INFORMATION
# ============================================================

@app.route("/status", methods=["GET"])
def status():

    return jsonify(
        {
            "status": "running",
            "chunks": len(all_chunks),
            "vectors": index.ntotal,
            "documents_folder":
                DOCUMENTS_FOLDER
        }
    )


# ============================================================
# 18. RUN FLASK SERVER
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("MEDICAL RAG WEB SERVER")
    print("=" * 60)

    print(
        "\nOpen the website at:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print("\nServer starting...\n")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )