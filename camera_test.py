import cv2
import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("facialemotionmodel.h5")

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

labels = ['angry','disgust','fear','happy','neutral','sad','surprise']

def extract_features(image):
    image = cv2.resize(image, (48, 48))
    image = image / 255.0
    image = np.reshape(image, (1, 48, 48, 1))
    return image

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            img = extract_features(face)
            pred = model.predict(img, verbose=0)
            label = labels[np.argmax(pred)]

            # Draw rectangle + label
            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        except:
            pass

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()