import os
import numpy as np
import librosa
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# --- Setări ---
MODEL_PATH = './models/best_model_gtzan_continuare.h5'
SEQUENCE_LENGTH = 10
TARGET_SIZE = (224, 224)
SR = 22050
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

def preprocess_audio(file_path):
    y, sr = librosa.load(file_path, sr=SR)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    db = librosa.power_to_db(mel, ref=np.max)

    step = db.shape[1] // SEQUENCE_LENGTH
    frames = []
    for i in range(SEQUENCE_LENGTH):
        frame = db[:, i*step:(i+1)*step]
        if frame.shape[1] < step:  # padding dacă ultimul frame e mai scurt
            pad_width = step - frame.shape[1]
            frame = np.pad(frame, ((0, 0), (0, pad_width)), mode='constant')
        frame = cv2.resize(frame, TARGET_SIZE)
        norm = (frame - frame.min()) / (frame.max() - frame.min() + 1e-6)
        rgb = np.stack([norm] * 3, axis=-1)
        frames.append(rgb)

    return np.expand_dims(np.array(frames), axis=0)  # (1, SEQ_LEN, 224, 224, 3)

def predict_genre(file_path):
    print("➡️ Încărcăm modelul salvat...")
    model = load_model(MODEL_PATH)

    print(f"🎧 Preprocesăm fișierul: {file_path}")
    x = preprocess_audio(file_path)

    print("🔍 Realizăm predicția...")
    pred = model.predict(x)
    predicted_index = np.argmax(pred)
    predicted_genre = GENRES[predicted_index]
    print(f"✅ Genul prezis: {predicted_genre} (Probabilitate: {pred[0][predicted_index]:.2f})")

    print("\n✅ Top 3 genuri prezise:")
    top_indices = np.argsort(pred[0])[::-1][:3]
    for i, idx in enumerate(top_indices):
        genre = GENRES[idx]
        prob = pred[0][idx]
        print(f"{i+1}. {genre} ({prob:.2f})")

# Exemplu de rulare
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True, help="Calea către fișierul audio WAV")
    args = parser.parse_args()

    predict_genre(args.file)