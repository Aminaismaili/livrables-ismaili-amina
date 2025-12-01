from rag_engine import rag_answer

# Test simple
question = "C'est quoi la methode SOBANE ?"
print(f"Question : {question}\n")

print("Recherche dans la base documentaire...")
print("Generation de la reponse avec Ollama...\n")

retrieved, answer = rag_answer(question, top_k=2)

print("="*70)
print("REPONSE :")
print("="*70)
print(answer)

print("\n" + "="*70)
print("DOCUMENTS UTILISES :")
print("="*70)
for i, doc in enumerate(retrieved, 1):
    print(f"\n[Document {i}] - Score de similarite : {doc['score']:.3f}")
    print(doc['content'][:200] + "...")