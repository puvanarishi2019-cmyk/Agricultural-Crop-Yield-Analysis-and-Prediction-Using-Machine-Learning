
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load saved model
saved = joblib.load("models/crop_yield_model.pkl")
preprocessor = saved["preprocessor"]
model = saved["model"]
# Load classification model
classification_saved = joblib.load("models/crop_yield_classifier.pkl")

classification_preprocessor = classification_saved["preprocessor"]
classification_model = classification_saved["model"]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    yield_category = None

    if request.method == "POST":
        input_data = pd.DataFrame([{
            "state": request.form["state"],
            "district": request.form["district"],
            "crop": request.form["crop"],
            "year": int(request.form["year"]),
            "season": request.form["season"],
            "area": float(request.form["area"])
        }])
        print("\nINPUT RECEIVED BY FLASK:\n", input_data)

        processed = preprocessor.transform(input_data)
        prediction = round(float(model.predict(processed)[0]), 3)
        # Predict yield category
        classification_processed = classification_preprocessor.transform(input_data)

        yield_category = classification_model.predict(classification_processed)[0]

    return render_template(
    "index.html",
    prediction=prediction,
    yield_category=yield_category if request.method == "POST" else None
)

if __name__ == "__main__":
    app.run(debug=True)
