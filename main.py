from flask import Flask, request, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Paths to saved models, scaler, and encoder
BASE_PATH = r"C:\Users\admin\energy_app"
linear_path = os.path.join(BASE_PATH, "Linear_regression.pkl")
rf_path = os.path.join(BASE_PATH, "Random_forest.pkl")
gb_path = os.path.join(BASE_PATH, "Gradient_boost.pkl")
scaler_path = os.path.join(BASE_PATH, "linear_scaler.pkl")
encoder_path = os.path.join(BASE_PATH, "region_encoder.pkl")

# Load models, scaler, encoder
linear_model = joblib.load(linear_path)
rf_model = joblib.load(rf_path)
gb_model = joblib.load(gb_path)
linear_scaler = joblib.load(scaler_path)
region_encoder = joblib.load(encoder_path)

@app.route('/')
def home():
    return render_template('index.html', prediction_text='')  # No prediction initially

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect numeric features
        numeric_features = [
            float(request.form['household_size']),
            float(request.form['square_feet']),
            float(request.form['num_appliances']),
            float(request.form['avg_temperature'])
        ]

        # Scale numeric features
        numeric_scaled = linear_scaler.transform([numeric_features])  # shape (1,4)

        # Collect binary solar panel feature (0 or 1)
        solar_panel = np.array([[int(request.form['solar_panel'])]])  # shape (1,1)

        # One-hot encode region
        region_input = [[request.form['region']]]  # 2D array for encoder
        region_encoded = region_encoder.transform(region_input)  # shape (1,4)

        # Concatenate all features: scaled numeric + binary + one-hot
        features_array = np.hstack([numeric_scaled, solar_panel, region_encoded])  # shape (1,9)

        # Choose model
        model_choice = request.form['model_choice']
        if model_choice == 'linear':
            prediction = linear_model.predict(features_array)
        elif model_choice == 'rf':
            prediction = rf_model.predict(features_array)
        else:
            prediction = gb_model.predict(features_array)

        # Convert prediction to scalar for formatting
        pred_value = float(prediction[0])
        return render_template('index.html', prediction_text=f"Predicted Annual Consumption: {pred_value:.2f} kWh")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
