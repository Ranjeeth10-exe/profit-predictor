from flask import Flask, request, jsonify
import numpy as np
import joblib
import os

public_dir = os.path.join(os.path.dirname(__file__), '..', 'public')
app = Flask(__name__, static_folder=public_dir, static_url_path='')

model_path = os.path.join(
    os.path.dirname(__file__),
    '..',
    'model',
    'finalized_model_Mul_linear.sav'
)

model = joblib.load(model_path)

@app.route('/')
def home():
    return app.send_static_file('index.html')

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
    predicted_profit = float(np.ravel(prediction)[0])

    return jsonify({
        "predicted_profit": round(predicted_profit, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)