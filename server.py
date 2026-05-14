# importam flask si module necesare
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import librosa
import numpy as np
import cv2
import os

# initializam aplicatia flask
app = Flask(__name__)
# incarcam modelul antrenat
model = load_model("/Users/bogdansimina/Proiect_psv/final_model_continued.h5")
# lista genurilor muzicale
GENRES = ['Blues', 'Classical', 'Country', 'Disco', 'Electronic', 'Hip-Hop', 'Instrumental', 'Jazz', 'Pop', 'Rock']

# functie pentru predictia genului muzical
def predict_genre(file_path):
    # incarcam fisierul audio
    y, sr = librosa.load(file_path, sr=22050)
    # extragem spectrograma mel
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    db = librosa.power_to_db(mel, ref=np.max)

    # definim numarul de frame-uri
    T = 10
    if db.shape[1] < T:
        return "Too short"
    step = db.shape[1] // T
    frames = []
    for i in range(T):
        frame = db[:, i*step:(i+1)*step]
        if frame.shape[1] < step:
            pad_width = step - frame.shape[1]
            frame = np.pad(frame, ((0, 0), (0, pad_width)), mode='constant')
        # redimensionam frame-ul
        frame = cv2.resize(frame, (224, 224))
        # normalizam imaginea
        norm = (frame - frame.min()) / (frame.max() - frame.min() + 1e-6)
        # convertim la format rgb
        rgb = np.stack([norm]*3, axis=-1)
        frames.append(rgb)

    # pregatim datele pentru model
    X = np.expand_dims(np.array(frames), axis=0)
    if X.shape != (1, 10, 224, 224, 3):
        return "Invalid input shape"
    # afisam dimensiunile pentru debugging
    print("Pred shape:", X.shape)
    pred = model.predict(X)
    print("Shape pred:", pred.shape)
    print("Valori brute pred:", pred)
    # verificam daca numarul de clase se potriveste cu numarul de genuri
    num_classes = pred.shape[1]
    global GENRES
    if len(GENRES) != num_classes:
        print(f"WARNING: Number of GENRES ({len(GENRES)}) does not match model output classes ({num_classes}). Adjusting GENRES.")
        # exemplu de genuri pentru 8 clase; adaptati dupa nevoie
        if num_classes == 8:
            GENRES = ['Blues', 'Classical', 'Country', 'Electronic', 'Hip-Hop', 'Instrumental', 'Jazz', 'Rock']
        else:
            GENRES = [f'Genre_{i}' for i in range(num_classes)]
    # calculam scorurile pentru fiecare gen
    genre_scores = {GENRES[i]: float(pred[0][i]) for i in range(len(GENRES))}
    print("🎵 Scoruri pe genuri:", genre_scores)
    print("Prediction raw:", pred)
    # returnam genul cu cea mai mare probabilitate
    return GENRES[np.argmax(pred)]

# ruta flask pentru predictie
@app.route("/predict", methods=["POST"])
def handle_file():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400

    # salvam fisierul primit
    file = request.files["file"]
    path = os.path.join("uploads", file.filename)
    file.save(path)
    # prezicem genul muzical
    genre = predict_genre(path)
    # stergem fisierul dupa predictie
    os.remove(path)
    return jsonify({"genre": genre})

# rulam serverul flask
if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    app.run(host="0.0.0.0", port=5055)
