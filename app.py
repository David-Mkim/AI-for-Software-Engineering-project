from flask import Flask, request, render_template
from transformers import pipeline

app = Flask(__name__)
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    if request.method == "POST":
        context = request.form["context"]
        question = request.form["question"]
        result = qa_pipeline(question=question, context=context)
        answer = result['answer']
    return render_template("index.html", answer=answer)

if __name__ == "__main__":
    app.run(debug=True)
