import pickle
from sentence_transformers import SentenceTransformer
import faiss

# Load chunks
with open("chunks.pkl", "rb") as f:
    all_chunks = pickle.load(f)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = model.encode(all_chunks)

# Get embedding dimension
dimension = embeddings.shape[1]

# Create FAISS index
index = faiss.IndexFlatL2(dimension)

# Add embeddings to index
index.add(embeddings)

# Save FAISS index
faiss.write_index(index, "medical.index")

print("Embeddings created successfully!")
print("FAISS index saved as medical.index")
print("Number of chunks:", len(all_chunks))