from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load model
model = load_model("plant_model.h5")

# Load label
with open("labels.txt", "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]

UPLOAD_FOLDER = "uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


@app.route("/")
def home():
    return "Backend Deteksi Tanaman Herbal Berjalan"


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "File tidak ditemukan"})

    file = request.files["file"]

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(150, 150))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0

    prediction = model.predict(img)

    print("Prediction:", prediction)
    print("Confidence:", np.max(prediction))

    index = np.argmax(prediction)

    hasil = class_names[index]
    akurasi = float(prediction[0][index]) * 100

    if akurasi < 85:
        return jsonify({
            "nama": "Objek tidak dikenali",
            "akurasi": round(akurasi, 2)
        })

    return jsonify({
        "nama": hasil,
        "akurasi": round(akurasi, 2)
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)