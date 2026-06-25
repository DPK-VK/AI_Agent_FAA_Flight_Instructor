import os
import time
from pypdf import PdfReader
import chromadb
from google import genai
from dotenv import load_dotenv

load_dotenv()

def chunk_text(text, chunk_size_chars=2000, overlap_chars=400):
    """
    Splits text into chunks by character boundaries without cutting words mid-sentence.
    Guarantees progress to prevent infinite loops and out-of-memory crashes.
    """
    chunks = []
    if not text:
        return chunks
        
    start = 0
    while start < len(text):
        # If remaining text fits in one chunk, wrap it up
        if start + chunk_size_chars >= len(text):
            chunks.append(text[start:])
            break
            
        end = start + chunk_size_chars
        idx = text.rfind(' ', start, end)
        
        # FIX: Only split at a space if it moves us past the overlap zone.
        # This completely prevents infinite loops and "Killed: 9" errors.
        if idx != -1 and idx > (start + overlap_chars):
            end = idx
            
        chunks.append(text[start:end])
        start = end - overlap_chars
        
    return chunks

def main():
    print("🎬 Starting PDF Ingestion workflow...")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(script_dir, "pilot_handbook.pdf")
    chroma_db_dir = os.path.join(script_dir, "chroma_db")
    
    if not os.path.exists(pdf_path):
        print(f"❌ Error: Please place 'pilot_handbook.pdf' in this folder: {script_dir}")
        return

    # 1. Parse specific pages (Pages 16 to 511)
    reader = PdfReader(pdf_path)
    full_text_list = []
    start_page = 16
    end_page = 511
    
    print(f"📖 Extracting text from pages {start_page} to {end_page}...")
    for page_num in range(start_page - 1, min(end_page, len(reader.pages))):
        text = reader.pages[page_num].extract_text()
        if text:
            full_text_list.append(text)
            
    combined_text = "\n".join(full_text_list)
    print("⚙️ Text extraction complete.")

    # 2. Chunking text
    chunks = chunk_text(combined_text)
    print(f"✂️ Created {len(chunks)} contextual text chunks.")

    # 3. Initialize Local Vector Database BEFORE processing (Enables Checkpointing)
    chroma_client = chromadb.PersistentClient(path=chroma_db_dir)
    
    try:
        chroma_client.delete_collection(name="faa_handbook")
        print("🧹 Cleared existing 'faa_handbook' collection for a clean ingestion run.")
    except Exception:
        pass 
        
    collection = chroma_client.get_or_create_collection(name="faa_handbook")

    # 4. Generate Embeddings and Save Batch-by-Batch
    client = genai.Client()
    batch_size = 10  
    total_batches = -(-len(chunks) // batch_size)
    
    print("🧬 Computing text embeddings and saving incrementally via Gemini API...")
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        batch_ids = [f"chunk_{idx}" for idx in range(i, min(i + batch_size, len(chunks)))]
        batch_metadata = [{"chunk_number": idx} for idx in range(i, min(i + batch_size, len(chunks)))]
        
        retries = 0
        max_retries = 5
        success = False
        
        while not success and retries < max_retries:
            try:
                response = client.models.embed_content(
                    model='gemini-embedding-2',
                    contents=batch
                )
                
                batch_embeddings = [emb.values for emb in response.embeddings]
                
                # Commit this specific batch to disk immediately
                collection.add(
                    documents=batch,
                    embeddings=batch_embeddings,
                    ids=batch_ids,
                    metadatas=batch_metadata
                )
                
                success = True
                print(f"✅ Successfully processed and saved batch {i//batch_size + 1} / {total_batches}")
                
                # Rate limit safety buffer for free-tier accounts
                time.sleep(5.5) 
                
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    retries += 1
                    wait_time = retries * 30 
                    print(f"⚠️ Free tier window full on batch {i//batch_size + 1}. Pausing for {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"❌ Unexpected Structural Error encountered: {e}")
                    raise e
                    
        if not success:
            print(f"\n🛑 Stopped: Failed to complete batch {i//batch_size + 1} after {max_retries} retries.")
            print("💡 Good news: Every batch before this is safely committed to your chroma_db folder!")
            return

    print("\n🎉 Mission Accomplished! Successfully built full Vector DB and committed to disk.")

if __name__ == "__main__":
    main()