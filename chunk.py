import os
import pickle
from langchain_text_splitters import RecursiveCharacterTextSplitter

TEXT_FOLDER = "text_data"
CHUNK_FOLDER = "chunks"

# Create chunks folder
os.makedirs(CHUNK_FOLDER, exist_ok=True)

# Create text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Store all chunks
all_chunks = []

# Process every text file
for filename in os.listdir(TEXT_FOLDER):

    if filename.lower().endswith(".txt"):

        text_path = os.path.join(TEXT_FOLDER, filename)

        # Read text file
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Split text into chunks
        chunks = splitter.split_text(text)

        # Add chunks to the main list
        all_chunks.extend(chunks)

        # Save individual chunks into chunks folder
        chunk_filename = os.path.splitext(filename)[0] + "_chunks.txt"
        chunk_path = os.path.join(CHUNK_FOLDER, chunk_filename)

        with open(chunk_path, "w", encoding="utf-8") as f:

            for i, chunk in enumerate(chunks):
                f.write(f"\n--- CHUNK {i + 1} ---\n")
                f.write(chunk)
                f.write("\n")

        print(f"{filename} -> {len(chunks)} chunks")


# Save all chunks as chunks.pkl
with open("chunks.pkl", "wb") as f:
    pickle.dump(all_chunks, f)

print("\nAll text files chunked successfully!")
print("chunks.pkl created successfully!")
print("Total chunks:", len(all_chunks))