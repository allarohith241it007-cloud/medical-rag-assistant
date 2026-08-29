import pickle
import faiss
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================================================
# 1. LOAD CHUNKS
# ============================================================

with open("chunks.pkl", "rb") as f:
    all_chunks = pickle.load(f)

print("Chunks loaded successfully!")
print("Number of chunks:", len(all_chunks))


# ============================================================
# 2. LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")


# ============================================================
# 3. LOAD FAISS INDEX
# ============================================================

index = faiss.read_index("medical.index")

print("FAISS index loaded successfully!")


# ============================================================
# 4. LOAD FLAN-T5 AI MODEL
# ============================================================

model_name = "google/flan-t5-base"

print("Loading AI model...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

generator_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print("AI model loaded successfully!")


# ============================================================
# 5. START MEDICAL RAG SYSTEM
# ============================================================

print("\n========================================")
print("        MEDICAL RAG SYSTEM")
print("========================================")

print("Type 'exit' to stop.")


while True:

    # --------------------------------------------------------
    # 6. GET USER QUESTION
    # --------------------------------------------------------

    query = input("\nEnter your medical question: ")

    if query.lower() == "exit":
        print("\nExiting Medical RAG System...")
        break


    # --------------------------------------------------------
    # 7. CONVERT QUESTION INTO EMBEDDING
    # --------------------------------------------------------

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )


    # --------------------------------------------------------
    # 8. SEARCH FAISS
    # --------------------------------------------------------

    distances, indices = index.search(
        query_embedding,
        3
    )


    # --------------------------------------------------------
    # 9. GET RETRIEVED CHUNKS
    # --------------------------------------------------------

    retrieved_chunks = []

    for idx in indices[0]:

        if idx >= 0 and idx < len(all_chunks):

            retrieved_chunks.append(all_chunks[idx])


    # --------------------------------------------------------
    # 10. COMBINE RETRIEVED CHUNKS
    # --------------------------------------------------------

    context = "\n\n".join(retrieved_chunks)


    # --------------------------------------------------------
    # 11. DISPLAY RETRIEVED INFORMATION
    # --------------------------------------------------------

    print("\n========================================")
    print("       RETRIEVED CONTEXT")
    print("========================================")

    print(context)

    print("\n========================================")


    # --------------------------------------------------------
    # 12. CREATE RAG PROMPT
    # --------------------------------------------------------

    prompt = f"""
You are a medical information assistant.

Answer the user's question using ONLY the information
provided in the medical context.

Do not use information that is not present in the context.

If the answer is not available in the context, say:

"I could not find this information in the provided medical documents."

Medical Context:
{context}

User Question:
{query}

Answer:
"""


    # --------------------------------------------------------
    # 13. TOKENIZE PROMPT
    # --------------------------------------------------------

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )


    # --------------------------------------------------------
    # 14. GENERATE ANSWER
    # --------------------------------------------------------

    with torch.no_grad():

        output = generator_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )


    # --------------------------------------------------------
    # 15. CONVERT OUTPUT TO TEXT
    # --------------------------------------------------------

    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )


    # --------------------------------------------------------
    # 16. DISPLAY ANSWER
    # --------------------------------------------------------

    print("\n========================================")
    print("               ANSWER")
    print("========================================")

    print(answer)

    print("\n========================================")