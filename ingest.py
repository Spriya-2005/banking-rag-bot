import re, time, shutil
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()
DB_DIR = "chroma_db"

def clean(text):
    text = re.sub(r"\.{4,}\s*\d*", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()

# ---------- Day 2: LOAD + CLEAN + CHUNK ----------
docs = []
for pdf in Path("data").glob("*.pdf"):
    pages = PyPDFLoader(str(pdf)).load()
    for p in pages:
        p.page_content = clean(p.page_content)
        p.metadata = {"source": pdf.name, "page": p.metadata["page"] + 1}
    docs.extend(p for p in pages if len(p.page_content) > 50)

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(docs)

# Remove duplicate chunks (same text repeated)
seen, unique = set(), []
for c in chunks:
    if c.page_content not in seen:
        seen.add(c.page_content)
        unique.append(c)
print(f"Removed {len(chunks) - len(unique)} duplicate chunks")
chunks = unique

print(f"Chunks to embed: {len(chunks)}")
# ---------- Day 3: EMBED + STORE (resumable) ----------
DAILY_CAP = 900      # stay under the ~1,000/day free limit
BATCH = 50

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

# Give every chunk a fixed ID, so we can tell which ones are already stored
for idx, c in enumerate(chunks):
    c.id = f"{c.metadata['source']}-p{c.metadata['page']}-{idx}"

done_ids = set(db.get(include=[])["ids"])
todo = [c for c in chunks if c.id not in done_ids]

# Remove stale chunks that are no longer in our PDFs
current_ids = {c.id for c in chunks}
stale = [i for i in done_ids if i not in current_ids]
if stale:
    db.delete(ids=stale)
    done_ids -= set(stale)
    print(f"Deleted {len(stale)} stale chunks")

print(f"Already stored: {len(done_ids)} | Remaining: {len(todo)}")
if not todo:
    print("All chunks are embedded. Day 3 complete!")
    raise SystemExit

today = todo[:DAILY_CAP]
for i in range(0, len(today), BATCH):
    batch = today[i:i + BATCH]
    try:
        db.add_documents(batch, ids=[c.id for c in batch])
    except Exception as e:
        print(f"\nStopped: {str(e)[:150]}")
        print("Limit probably reached. Progress is saved. Run again tomorrow.")
        break
    print(f"Stored {len(done_ids) + i + len(batch)}/{len(chunks)}")
    if i + BATCH < len(today):
        time.sleep(60)

print(f"\nTotal in DB now: {db._collection.count()}/{len(chunks)}")
if db._collection.count() < len(chunks):
    print("Not finished. Run `python ingest.py` again tomorrow to continue.")