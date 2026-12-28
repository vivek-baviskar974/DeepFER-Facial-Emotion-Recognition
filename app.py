# live webcam demo that reads a face and shows the predicted emotion, press q to quit
# keep deepfer_model.keras and labels.json in the same folder as this file

import collections
import json
import time

import cv2
import numpy as np
import tensorflow as tf

# load the saved model and the label order used in training
model = tf.keras.models.load_model("deepfer_model.keras")
run_model = tf.function(lambda x: model(x, training=False))
meta = json.load(open("labels.json"))
labels = meta["labels"]
size = model.input_shape[1]

# face detector, webcam and a short memory of recent predictions
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recent = collections.deque(maxlen=5)
cap = cv2.VideoCapture(0)
times = []

while True:
    ok, frame = cap.read()
    if not ok:
        break

    start = time.time()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

    if len(faces) > 0:
        # use only the largest face in the frame
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        crop = frame[y:y + h, x:x + w]

        # match the training input: grayscale in three channels, same size
        if meta["gray"]:
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            crop = np.stack([g, g, g], axis=-1)
        else:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(crop, (size, size)).astype("float32")

        # average the last 5 predictions so the label does not flicker
        probs = run_model(crop[None]).numpy()[0]
        recent.append(probs)
        avg = np.mean(recent, axis=0)
        k = int(avg.argmax())

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{labels[k]} {avg[k]:.2f}", (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    times.append((time.time() - start) * 1000)
    cv2.imshow("DeepFER", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# close the camera and report the speed on this machine
cap.release()
cv2.destroyAllWindows()
if len(times) > 10:
    print("median ms per frame on this laptop:", round(float(np.median(times[10:])), 1))