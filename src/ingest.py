import fitz
import re
from tqdm import tqdm

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def sentence_split(text):
    return re.split(r'(?<=[.!?]) +', text)

def chunk_text(text, page_number):
    sentences = sentence_split(text)
    chunks = []
    current_chunk = ""
    current_len = 0

    for sentence in sentences:
        if current_len + len(sentence) <= CHUNK_SIZE:
            current_chunk += " " + sentence
            current_len += len(sentence)
        else:
            chunks.append({
                "text": current_chunk.strip(),
                "page": page_number
            })
            current_chunk = sentence
            current_len = len(sentence)

    if current_chunk:
        chunks.append({
            "text": current_chunk.strip(),
            "page": page_number
        })

    return chunks

def ingest_pdf(path):
    doc = fitz.open(path)
    all_chunks = []

    for page_num in tqdm(range(len(doc))):
        page = doc.load_page(page_num)
        text = clean_text(page.get_text())
        chunks = chunk_text(text, page_num + 1)
        all_chunks.extend(chunks)

    return all_chunks

if __name__ == "__main__":
    chunks = ingest_pdf("data/swiggy_annual_report.pdf")

    print(f"Total chunks created: {len(chunks)}")