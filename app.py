from flask import Flask, request, jsonify
from tensorflow import keras
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = "mnist_model.h5"

if os.path.exists(MODEL_PATH):
    model = keras.models.load_model(MODEL_PATH)
else:
    model = None

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not found"}), 500

    data = request.json
    if "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    try:
        image = np.array(data["image"]).reshape(1, 784)
        image = image.astype("float32") / 255.0

        prediction = model.predict(image)
        predicted_class = int(np.argmax(prediction, axis=1)[0])

        return jsonify({
            "prediction": predicted_class,
            "probabilities": prediction.tolist()[0]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
