from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model and transformer
with open("model.pkl", "rb") as f:
    model, ct = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        neighborhood = request.form['neighborhood']
        area = float(request.form['area'])
        bathrooms = int(request.form['bathrooms'])
        bedrooms = int(request.form['bedrooms'])

        # Convert input to DataFrame (IMPORTANT FIX)
        input_data = pd.DataFrame({
            'Neighborhood': [neighborhood],
            'GrLivArea': [area],
            'FullBath': [bathrooms],
            'BedroomAbvGr': [bedrooms]
        })

        # Transform input
        input_transformed = ct.transform(input_data)

        # Predict
        prediction = model.predict(input_transformed)[0]

        return render_template(
            'index.html',
            prediction_text=f"Predicted Price: ₹ {round(prediction, 2)}"
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)