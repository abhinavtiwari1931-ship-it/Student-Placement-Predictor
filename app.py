from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model/placement_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    aptitude = data["aptitude"]
    technical = data["technical"]
    communication = data["communication"]
    projects = data["projects"]

    prediction = model.predict([
        [aptitude, technical, communication, projects]
    ])

    if prediction[0] == 1:
        result = "Placed"
    else:
        result = "Not Placed"

    return jsonify({
        "prediction": result
    })


if __name__ == "__main__":
    app.run(debug=True)
    