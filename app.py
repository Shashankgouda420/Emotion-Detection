from flask import Flask, request, jsonify
import cv2
import numpy as np
import base64
import tensorflow as tf
from flask_cors import CORS

# Load model
model = tf.keras.models.load_model("facialemotionmodel.h5")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Labels
labels = {
    0: 'angry', 1: 'disgust', 2: 'fear',
    3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'
}

def extract_features(image):
    image = cv2.resize(image, (48, 48))
    image = image / 255.0
    image = np.reshape(image, (1, 48, 48, 1))
    return image

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return "Server is running"

@app.route('/predictemotion', methods=['POST'])
def predictemotion():
    data = request.get_json()

    if not data or 'image' not in data:
        return jsonify({"error": "Invalid request"}), 400

    try:
        # Decode base64 image
        image_data = data['image'].split(',')[-1]
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)

        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

        faces = face_cascade.detectMultiScale(img, 1.3, 5)

        for (x, y, w, h) in faces:
            face = img[y:y+h, x:x+w]

            features = extract_features(face)
            prediction = model.predict(features, verbose=0)

            label = labels[np.argmax(prediction)]

            return jsonify({
                "emotion": label,
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h)
            })

        return jsonify({"emotion": "no face detected"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)