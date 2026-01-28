from flask import Flask, render_template, request
from answer_checker import evaluate_answer

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        model_answer = request.form["model_answer"]
        student_answer = request.form["student_answer"]
        result = evaluate_answer(model_answer, student_answer)
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
