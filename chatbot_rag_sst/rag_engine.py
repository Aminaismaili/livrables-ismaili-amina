# ============================================================
# Moteur RAG pour Chatbot SST 
# ============================================================

import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from documents import documents

# ============================================================
# Configuration Ollama
# ============================================================

OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral:latest"

print("Configuration : Utilisation d'Ollama avec Mistral")

# ============================================================
# 1. Chargement du modele d'embeddings
# ============================================================

print("Chargement du modele d'embeddings...")
embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print("Modele d'embeddings charge avec succes")

# ============================================================
# 2. Encodage des documents
# ============================================================

print("Encodage des documents de la base SST...")
doc_embeddings = embedder.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)
print(f"Documents encodes : {doc_embeddings.shape}")

# ============================================================
# 3. Fonction de recherche semantique
# ============================================================

def search(query, top_k=3):
    """
    Retourne les top_k documents les plus proches de la requete.
    """
    query_emb = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    similarities = np.dot(doc_embeddings, query_emb)
    best_idx = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in best_idx:
        results.append({
            "document_index": idx,
            "score": float(similarities[idx]),
            "content": documents[idx].strip()
        })
    return results

# ============================================================
# 4. Construction du prompt RAG
# ============================================================

def build_rag_prompt(question, retrieved_passages):
    """
    Construit un prompt texte pour le modele generatif.
    """
    context = ""
    for i, passage in enumerate(retrieved_passages):
        context += f"[Document {i+1}] {passage['content']}\n\n"
    
    prompt = f"""Tu es un assistant expert en Sante et Securite au Travail.
Reponds a la question en te basant uniquement sur les documents fournis.
Si l'information n'est pas presente dans les documents, dis que tu ne sais pas.

Documents :
{context}

Question : {question}

Reponds de maniere claire et precise en francais."""
    
    return prompt

# ============================================================
# 5. Fonction de generation avec Ollama
# ============================================================

def generate_with_ollama(prompt, max_tokens=300):
    """
    Genere une reponse avec Ollama.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": max_tokens
        }
    }
    
    try:
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=180)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "")
    except Exception as e:
        return f"Erreur lors de la generation : {str(e)}"

# ============================================================
# 6. Fonction RAG complete
# ============================================================

def rag_answer(question, top_k=3, max_tokens=300):
    """
    Pipeline RAG complet : Retrieval + Generation
    """
    retrieved = search(question, top_k=top_k)
    prompt = build_rag_prompt(question, retrieved)
    answer = generate_with_ollama(prompt, max_tokens)
    return retrieved, answer

# ============================================================
# 7. Classe Chatbot avec historique
# ============================================================

class ChatbotRAG:
    def __init__(self, top_k=3, max_tokens=300):
        self.history = []
        self.top_k = top_k
        self.max_tokens = max_tokens
    
    def ask(self, question):
        retrieved, answer = rag_answer(question, self.top_k, self.max_tokens)
        self.history.append((question, answer))
        return retrieved, answer
    
    def reset_history(self):
        self.history = []

print("Moteur RAG pret avec Ollama")