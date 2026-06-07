from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    login_time = int(request.form["login_time"])
    geo = int(request.form["geo"])
    device = int(request.form["device"])
    typing = int(request.form["typing"])

    prediction = model.predict(
        [[login_time, geo, device, typing]]
    )[0]

    if prediction == 1:
        result = "⚠ Fake Login Detected"
    else:
        result = "✅ Genuine Login"

    return render_template(
        "index.html",
        prediction_text=result
    )

if __name__ == "__main__":
    app.run(debug=True)
