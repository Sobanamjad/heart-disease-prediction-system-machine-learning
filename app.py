from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model/rf_classifier.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

# Prediction function
def predict_disease(model, scaler, male, age, currentSmoker, cigsPerDay, BPMeds, prevalentStroke, prevalentHyp, diabetes,
            totChol, sysBP, diaBP, BMI, heartRate, glucose):
    # Encode categorical variables (values are already 0/1 from form)
    male_encoded = int(male)
    currentSmoker_encoded = int(currentSmoker)
    BPMeds_encoded = int(BPMeds)
    prevalentStroke_encoded = int(prevalentStroke)
    prevalentHyp_encoded = int(prevalentHyp)
    diabetes_encoded = int(diabetes)

    # Prepare features array
    features = np.array([[male_encoded, age, currentSmoker_encoded, cigsPerDay, BPMeds_encoded, prevalentStroke_encoded,
                          prevalentHyp_encoded, diabetes_encoded, totChol, sysBP, diaBP, BMI, heartRate, glucose]])

    # Scale the features
    scaled_features = scaler.transform(features)

    # Predict using the model
    result = model.predict(scaled_features)

    return result[0]


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def pred():
    if request.method == "POST":
        male = request.form["male"]
        age = int(request.form["age"])
        currentSmoker = request.form["currentSmoker"]
        cigsPerDay = float(request.form["cigsPerDay"])
        BPMeds = request.form["BPMeds"]
        prevalentStroke = request.form["prevalentStroke"]
        prevalentHyp = request.form["prevalentHyp"]
        diabetes = request.form["diabetes"]
        totChol = float(request.form["totChol"])
        sysBP = float(request.form["sysBP"])
        diaBP = float(request.form["diaBP"])
        BMI = float(request.form["BMI"])
        heartRate = float(request.form["heartRate"])
        glucose = float(request.form["glucose"])

        prediction = predict_disease(model, scaler, male, age, currentSmoker, cigsPerDay, BPMeds, prevalentStroke, prevalentHyp, diabetes, totChol, sysBP, diaBP, BMI, heartRate, glucose)
        prediction_text = "The Patient has Heart Disease" if prediction == 1 else "The Patient has No Heart Disease"

        return render_template('index.html', prediction=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
