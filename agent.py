import os
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

class FAAGeminiAgent:
    def __init__(self):
        self.client = genai.Client()
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_collection(name="faa_handbook")
        
    def _get_query_vector(self, query: str):
        response = self.client.models.embed_content(
            model='gemini-embedding-2',
            contents=query
        )
        return response.embeddings[0].values

    def retrieve_relevant_chunks(self, query: str, max_results: int = 5):
        query_vector = self._get_query_vector(query)
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=max_results
        )
        return results

    def run_agent(self, query: str):
        # 1. Semantic Vector Query Matching
        search_results = self.retrieve_relevant_chunks(query, max_results=5)
        documents = search_results['documents'][0]
        metadatas = search_results['metadatas'][0]
        
        # Format the retrieved pieces as reference text block
        context_str = ""
        for idx, doc in enumerate(documents):
            context_str += f"--- Source Chunk {idx+1} (ID: {search_results['ids'][0][idx]}) ---\n{doc}\n\n"
            
        # 2. Setup System Prompt Instructions from AIP Agent Studio video
        system_instruction = (
            "You are a friendly and knowledgeable flight instructor. "
            "Answer the user's question in simple but helpful terms using only the provided context. "
            "Always include explicit inline bracket citations pointing to the source chunk index "
            "whenever quoting data rules (e.g., [Source Chunk 1])."
        )
        
        prompt = f"Context Material:\n{context_str}\n\nUser Question: {query}"
        
        # 3. Text Synthesis Inference Generation
        response = self.client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3
            )
        )
        
        return response.text, list(zip(documents, metadatas))