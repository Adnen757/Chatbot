from google import genai
import sys

# Configuration API Google
API_KEY = "AIzaSyDsGTNURLdiyG15RrnDgkFQxq5M7OVYkZc"
client = genai.Client(api_key=API_KEY)

def list_models():
    try:
        for model in client.models.list():
            print(f"Model: {model.name}")
    except Exception as e:
        print(f"Erreur listing models: {e}", file=sys.stderr)

def ask_ai_professeur(question):
    try:
        text = f"""
         definir
          + {question}
        """
        
        response = client.models.generate_content(
            model="gemma-4-31b-it",
            contents=text
        )
        return response.text
    except Exception as e:
        print(f"Erreur: {e}", file=sys.stderr)
        return "Désolé, je n'ai pas pu traiter votre question. Veuillez réessayer."

# Programme principal
if __name__ == "__main__":
    if len(sys.argv) > 1:
        user_question = sys.argv[1]
    else:
        user_question = input("Votre question : ")
    
    answer = ask_ai_professeur(user_question)
    print(answer)
