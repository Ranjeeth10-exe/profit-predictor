from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os

# ======================================================
# Flask App
# ======================================================

public_dir = os.path.join(
    os.path.dirname(__file__),
    '..',
    'public'
)

app = Flask(
    __name__,
    static_folder=public_dir,
    static_url_path=''
)

# ======================================================
# Load Model
# ======================================================

model_path = os.path.join(
    os.path.dirname(__file__),
    '..',
    'model',
    'finalized_model_Mul_linear.sav'
)

model = joblib.load(model_path)

# ======================================================
# Home Route
# ======================================================

@app.route('/')
def home():
    return app.send_static_file('index.html')

# ======================================================
# Prediction Route
# ======================================================

@app.route('/api/predict', methods=['POST'])
def predict():

    try:

        data = request.json

        # Inputs
        rd = float(data['rd_spend'])
        admin = float(data['administration'])
        marketing = float(data['marketing_spend'])

        # State Encoding
        state_california = 1 if data['state'] == 'California' else 0
        state_florida = 1 if data['state'] == 'Florida' else 0

        # Create DataFrame with exact training column names
        features = pd.DataFrame([{
            'R&D Spend': rd,
            'Administration': admin,
            'Marketing Spend': marketing,
            'State_California': state_california,
            'State_Florida': state_florida
        }])

        # Prediction
        prediction = model.predict(features)

        predicted_profit = float(np.ravel(prediction)[0])

        return jsonify({
            "predicted_profit": round(predicted_profit, 2)
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        })

# ======================================================
# Run App
# ======================================================

if __name__ == "__main__":
    app.run(debug=True)