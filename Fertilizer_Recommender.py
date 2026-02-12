from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model and encoders
model = joblib.load("fertilizer_model.pkl")
le_soil = joblib.load("soil_encoder.pkl")
le_crop = joblib.load("crop_encoder.pkl")
le_fert = joblib.load("fertilizer_encoder.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        moisture = float(request.form["moisture"])
        soil = request.form["soil"]
        crop = request.form["crop"]
        nitrogen = float(request.form["nitrogen"])
        potassium = float(request.form["potassium"])
        phosphorous = float(request.form["phosphorous"])

        # Encode categorical values
        soil_encoded = le_soil.transform([soil])[0]
        crop_encoded = le_crop.transform([crop])[0]

        # Create input array
        input_data = np.array([[temperature, humidity, moisture,
                                soil_encoded, crop_encoded,
                                nitrogen, potassium, phosphorous]])

        # Make prediction
        prediction = model.predict(input_data)
        fertilizer = le_fert.inverse_transform(prediction)[0]

        return render_template("index.html", prediction=fertilizer)

    except Exception as e:
        return render_template("index.html", prediction="Error: " + str(e))


if __name__ == "__main__":
    app.run(debug=True)
