from flask import Flask, request, jsonify
import numpy as np
import joblib
import os

app = Flask(__name__)

model_path = os.path.join(
    os.path.dirname(__file__),
    '..',
    'model',
    'finalized_model_Mul_linear.sav'
)

model = joblib.load(model_path)

@app.route('/api/predict', methods=['POST'])
def predict():

    data = request.json

    rd = float(data['rd_spend'])
    admin = float(data['administration'])
    marketing = float(data['marketing_spend'])

    state_california = 1 if data['state'] == 'California' else 0
    state_florida = 1 if data['state'] == 'Florida' else 0

    features = np.array([[
        rd,
        admin,
        marketing,
        state_california,
        state_florida
    ]])

    prediction = model.predict(features)

    return jsonify({
        "predicted_profit": round(prediction[0], 2)
    })

if __name__ == "__main__":
    app.run(debug=True)