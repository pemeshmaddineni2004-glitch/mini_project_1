from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
with open("mlr_p1.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/")
def default_site():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def prediction():

    if request.method == "POST":

        # Get 13 inputs
        value = [
            float(request.form["input1"]),
            float(request.form["input2"]),
            float(request.form["input3"]),
            float(request.form["input4"]),
            float(request.form["input5"]),
            float(request.form["input6"]),
            float(request.form["input7"]),
            float(request.form["input8"]),
            float(request.form["input9"]),
            float(request.form["input10"]),
            float(request.form["input11"]),
            float(request.form["input12"]),
            float(request.form["input13"])
        ]

        # Convert into 2D array
        value = np.array([value])

        # Prediction
        result = model.predict(value)[0]

        # Send result to frontend
        return render_template(
            "index.html",
            prediction_text=result
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
