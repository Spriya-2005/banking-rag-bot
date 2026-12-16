from langchain_chroma import Chroma

db = Chroma(persist_directory="chroma_db")
data = db.get(include=["documents", "metadatas"])

for text, meta in zip(data["documents"], data["metadatas"]):
    if "99" in text and "processing" in text.lower():
        print(f"\n--- Page {meta['page']} ---")
        print(text)