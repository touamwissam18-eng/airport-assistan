from flask import Flask, request, jsonify, render_template
import config
from retrieval import answer

app = Flask(__name__)

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat():
    data = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "query vide"}), 400

    response = answer(query, k=config.TOP_K)
    return jsonify({"query": query, "response": response})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)