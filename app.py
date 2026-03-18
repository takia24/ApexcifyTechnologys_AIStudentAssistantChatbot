from flask import Flask, render_template, request, jsonify
import json
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests

app = Flask(__name__)

# ================= FAQ PART =================

with open("data.json") as f:
    data = json.load(f)

questions = [item["question"] for item in data]
answers = [item["answer"] for item in data]

def preprocess(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    return text

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)

def faq_response(user_input):
    user_input = preprocess(user_input)
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()

    # strict match
    if similarity[0][index] < 0.7:
        return None

    return answers[index]

# ================= AI PART (OpenRouter) =================

API_KEY = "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"

def ai_response(user_input):
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "openai/gpt-3.5-turbo",
                "messages": [
                    {"role": "user", "content": user_input}
                ]
            }
        )

        data = response.json()

        return data["choices"][0]["message"]["content"]

    except Exception as e:
        print("ERROR:", e)
        return "AI not working."

# ================= ROUTES =================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def get_bot_response():
    user_input = request.json["message"]

    # FAQ first
    faq = faq_response(user_input)

    if faq:
        reply = faq
    else:
        reply = ai_response(user_input)

    return jsonify({"reply": reply})

# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=True)