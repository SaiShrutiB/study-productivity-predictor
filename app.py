from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("productivity_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    occupation = float(request.form["occupation"])
    studyplace = float(request.form["studyplace"])
    noiselevel = float(request.form["noiselevel"])
    lighting = float(request.form["lighting"])
    studyhours = float(request.form["studyhours"])
    sleephours = float(request.form["sleephours"])
    phonehours = float(request.form["phonehours"])
    distraction = float(request.form["distraction"])

    features = [[
    age,
    occupation,
    studyplace,
    noiselevel,
    lighting,
    studyhours,
    sleephours,
    phonehours,
    distraction
    ]]

    prediction = model.predict(features)

    return render_template(
    "index.html",
    prediction_text=f"Predicted Productivity Score: {prediction[0]:.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)
