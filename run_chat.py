import ollama
import math
from google import genai
import json
import sys

# -----------------------------
# Configuration API Google
# -----------------------------
# Remplace par ta clé API réelle
API_KEY = "AIzaSyDsGTNURLdiyG15RrnDgkFQxq5M7OVYkZc"
client = genai.Client(api_key=API_KEY)

# ----------------------------
# Chargement de la FAQ
# -----------------------------
def load_faq(path="./faq.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    faq_chunks = []
    for item in data["faq"]:
        chunk = f"Q: {item['question']}\nA: {item['answer']}"
        faq_chunks.append(chunk)

    return faq_chunks

# -----------------------------
# Embedding via Ollama (Local)
# -----------------------------
def embed_text(text, model="nomic-embed-text:latest"):
    response = ollama.embeddings(
        model=model,
        prompt=text
    )
    return response["embedding"]

# -----------------------------
# Similarité cosinus
# -----------------------------
def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0: return 0
    return dot / (norm1 * norm2)

# -----------------------------
# Recherche des passages pertinents
# -----------------------------
def retrieve_context(question, faq_chunks, top_k=2, min_score=0.60):
    if not faq_chunks: return None
    
    question_embedding = embed_text(question)
    scored_chunks = []
    
    for chunk in faq_chunks:
        if not chunk.strip(): continue
        chunk_embedding = embed_text(chunk)
        score = cosine_similarity(question_embedding, chunk_embedding)
        scored_chunks.append((score, chunk))

    scored_chunks.sort(reverse=True, key=lambda x: x[0])

    if not scored_chunks or scored_chunks[0][0] < min_score:
        return None

    return "\n".join(chunk for score, chunk in scored_chunks[:top_k])

# -----------------------------
# Génération de réponse sans API externe (Fallback)
# -----------------------------
def generate_simple_response(context, question):
    """Génère une réponse simple basée sur le contexte sans appel API"""
    lines = context.strip().split('\n')
    for line in lines:
        if line.startswith('A:'):
            return line.replace('A:', '').strip()
    return context

# -----------------------------
# Appel du modèle Gemma via API (RAG)
# -----------------------------
def ask_ai_rag(question):
    try:
        faq_chunks = load_faq()
        context = retrieve_context(question, faq_chunks)

        if context is None:
            return "Désolé, je ne peux répondre qu'aux questions présentes dans la FAQ."

        # Essayer d'abord avec Ollama local (plus rapide et fiable)
        try:
            import ollama as ollama_chat
            prompt = f"""Tu es un assistant IA STRICT.
Tu dois répondre UNIQUEMENT avec les informations du contexte fourni.
Si l'information n'est pas dans le contexte, dis : "Je ne sais pas."

Contexte :
{context}

Question :
{question}

Réponds de manière concise et utile."""
            
            response = ollama_chat.chat(
                model="gemma:2b",  # Utiliser un modèle plus petit et plus rapide
                messages=[{"role": "user", "content": prompt}]
            )
            return response['message']['content']
        except Exception as e:
            print(f"Erreur Ollama: {e}", file=sys.stderr)
            
            # Fallback: utiliser Google GenAI si Ollama échoue
            try:
                prompt = f"""Tu es un assistant IA STRICT.
Tu dois répondre UNIQUEMENT avec les informations du contexte fourni.
Si l'information n'est pas dans le contexte, dis : "Je ne sais pas."

Contexte :
{context}

Question :
{question}
"""
                response = client.models.generate_content(
                    model="gemma-3-4b-it",  # Utiliser un modèle disponible
                    contents=prompt
                )
                return response.text
            except Exception as e2:
                print(f"Erreur Google API: {e2}", file=sys.stderr)
                # Fallback final: retourner directement la réponse du contexte
                return generate_simple_response(context, question)
    except Exception :
        print(f"Erreur générale: ", file=sys.stderr)
        return "Je rencontre actuellement une difficulté à répondre. Vous pouvez réessayer dans un instant ou poser votre question différemment."

# -----------------------------
# Programme principal
# -----------------------------
if __name__ == "__main__":
    # Si un argument est passé, l'utiliser comme question
    if len(sys.argv) > 1:
        user_question = sys.argv[1]
    else:
        user_question = input("Votre question : ")
    
    answer = ask_ai_rag(user_question)
    print("\nRéponse :")
    print(answer)
