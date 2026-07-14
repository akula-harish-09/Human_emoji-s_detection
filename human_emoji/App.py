from flask import Flask, render_template, Response, stream_with_context
from tensorflow.keras.preprocessing.image import img_to_array
import imutils
import cv2
from keras.models import load_model
import numpy as np
import time
import os
from threading import Thread

app = Flask(__name__)

# Paths to models
detection_model_path = 'haarcascade_files/haarcascade_frontalface_default.xml'
emotion_model_path = 'models/_mini_XCEPTION.102-0.66.hdf5'

# Load models
face_detection = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
emotion_classifier = load_model(emotion_model_path, compile=False)
EMOTIONS = ["stress", "disgust", "scared", "happy", "sad", "surprised", "neutral"]

# Load emoji images
emoji_dict = {
    "stress": cv2.imread(os.path.join('emojis', 'stress.jpeg'), -1),
    "disgust": cv2.imread(os.path.join('emojis', 'disgust.jpeg'), -1),
    "scared": cv2.imread(os.path.join('emojis', 'scared.jpeg'), -1),
    "happy": cv2.imread(os.path.join('emojis', 'happy.jpeg'), -1),
    "sad": cv2.imread(os.path.join('emojis', 'sad.jpeg'), -1),
    "surprised": cv2.imread(os.path.join('emojis', 'surprised.jpeg'), -1),
    "neutral": cv2.imread(os.path.join('emojis', 'neutral.jpeg'), -1)
}

def detect_emotion(frame):
    frame = imutils.resize(frame, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detection.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30), flags=cv2.CASCADE_SCALE_IMAGE)
    
    frameClone = frame.copy()
    label = "None"
    
    if len(faces) > 0:
        faces = sorted(faces, reverse=True, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]))[0]
        (fX, fY, fW, fH) = faces

        roi = gray[fY:fY + fH, fX:fX + fW]
        roi = cv2.resize(roi, (64, 64))
        roi = roi.astype("float") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        preds = emotion_classifier.predict(roi)[0]
        label = EMOTIONS[preds.argmax()]

        cv2.putText(frameClone, label, (fX, fY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

        emoji_image = emoji_dict[label]
        emoji_image = cv2.resize(emoji_image, (fW, fH))
        
        emoji_x = fX + fW + 10
        emoji_y = fY
        emoji_end_x = emoji_x + emoji_image.shape[1]
        emoji_end_y = emoji_y + emoji_image.shape[0]
        
        if emoji_end_x < frameClone.shape[1] and emoji_end_y < frameClone.shape[0]:
            frameClone[emoji_y:emoji_end_y, emoji_x:emoji_end_x] = emoji_image

    return frameClone

def video_stream():
    cap = cv2.VideoCapture(0)
    time.sleep(2.0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = detect_emotion(frame)
        ret, jpeg = cv2.imencode('.jpg', frame)
        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(stream_with_context(video_stream()), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
