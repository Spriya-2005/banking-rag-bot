import re
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

for pdf in Path("data").glob("*.pdf"):
    pages = PyPDFLoader(str(pdf)).load()
    sizes = [len(p.page_content) for p in pages]
    print(f"\n{pdf.name}: {len(pages)} pages, total {sum(sizes):,} chars")
    print("Biggest pages (chars):", sorted(sizes, reverse=True)[:5])
    big = max(pages, key=lambda p: len(p.page_content))
    print("Sample from biggest page:\n", repr(big.page_content[:400]))