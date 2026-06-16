import numpy as np
import joblib
from tensorflow.keras.models import load_model
from src.feature_extraction import extract_features
from config.config import EMOTIONS

def predict_emotion(file_path):
    # Load model and scaler
    model = load_model('models/best_model.h5')
    scaler = joblib.load('models/scaler.pkl')

    # Extract and scale features
    features = extract_features(file_path)
    N, T = 1, features.shape[1]
    features = features.reshape(1, -1)
    features = scaler.transform(features)
    features = features.reshape(1, 182, T)

    # Predict
    predictions = model.predict(features)
    emotion_index = np.argmax(predictions)
    emotion = list(EMOTIONS.values())[emotion_index]
    confidence = predictions[0][emotion_index] * 100

    # All scores
    scores = {list(EMOTIONS.values())[i]: float(predictions[0][i]) for i in range(len(EMOTIONS))}

    return emotion, confidence, scores