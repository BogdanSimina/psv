import os
import numpy as np
import librosa
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Input, TimeDistributed, LSTM, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# --- Setări generale ---
DATASET_DIR = "./dataset_wav"  # Directorul cu fișiere WAV organizate pe genuri
SR = 22050                     # Sampling rate
N_MELS = 128                   # Numărul de filtre pentru mel-spectrogramă
HOP_LENGTH = 512               # Hop length pentru spectrogramă
FRAME_DURATION = 1.0           # Durata (în secunde) pentru fiecare segment
TARGET_SIZE = (224, 224)       # Dimensiunea imaginilor de intrare (compatibilă cu VGG16)
T = 10                         # Numărul de segmente per secvență (pentru LSTM)

# --- Funcție: Conversia audio în secvență de imagini spectrogramice ---
def audio_to_sequence(audio_path, sr=SR, n_mels=N_MELS, hop_length=HOP_LENGTH,
                      frame_duration=FRAME_DURATION, target_size=TARGET_SIZE):
    """
    Încarcă fișierul audio, calculează mel-spectrograma și o segmentează în ferestre
    de durată frame_duration. Fiecare segment este redimensionat la target_size și
    convertit la 3 canale (pentru a fi compatibil cu modelele CNN pre-antrenate).
    """
    try:
        y, sr = librosa.load(audio_path, sr=sr)
    except Exception as e:
        print(f"Eroare la încărcarea fișierului {audio_path}: {e}")
        return None

    # Calculează mel-spectrograma și convertește la dB
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
    S_dB = librosa.power_to_db(S, ref=np.max)

    # Numărul de coloane pentru un segment de frame_duration secunde
    frames_per_segment = int(frame_duration * sr / hop_length)
    segments = []
    for i in range(0, S_dB.shape[1] - frames_per_segment + 1, frames_per_segment):
        segment = S_dB[:, i:i+frames_per_segment]
        # Redimensionează segmentul la target_size (ca imagine)
        seg_resized = cv2.resize(segment, target_size)
        # Normalizează la intervalul [0,1]
        seg_norm = (seg_resized - seg_resized.min()) / (seg_resized.max() - seg_resized.min() + 1e-6)
        # Convertim la 3 canale prin replicare
        seg_3ch = np.stack([seg_norm, seg_norm, seg_norm], axis=-1)
        segments.append(seg_3ch)
    if segments:
        return np.array(segments)  # Shape: (num_segments, target_size[0], target_size[1], 3)
    else:
        return None

print("Încărcare date...")
# Include doar directoarele (genurile), ignorând intrările care încep cu '.'
genres = sorted([d for d in os.listdir(DATASET_DIR)
                 if os.path.isdir(os.path.join(DATASET_DIR, d)) and not d.startswith('.')])
genre_to_idx = {genre: idx for idx, genre in enumerate(genres)}

# Vom colecta toate segmentele individual, apoi le vom grupa în secvențe
X_segments = []  # fiecare element va fi o imagine (segment spectrogramă)
y_segments = []  # eticheta asociată (vector one-hot ulterior)

for genre in genres:
    genre_dir = os.path.join(DATASET_DIR, genre)
    if not os.path.isdir(genre_dir):
        continue
    for file in os.listdir(genre_dir):
        if file.startswith('.'):
            continue
        file_path = os.path.join(genre_dir, file)
        if not os.path.isfile(file_path) or not file.endswith(".wav"):
            continue
        segs = audio_to_sequence(file_path)
        if segs is not None:
            for seg in segs:
                X_segments.append(seg)
                y_segments.append(genre_to_idx[genre])
                    
X_segments = np.array(X_segments)
y_segments = to_categorical(np.array(y_segments), num_classes=len(genres))
print(f"Segmentelor extrase: {X_segments.shape[0]}")

# --- Crearea secvențelor (pentru LSTM) ---
def create_sequences(X, y, T):
    """
    Grupează segmentele consecutive în secvențe de lungime T.
    Avertisment: Această funcție este foarte simplă și nu garantează
    că segmentele provenind din același fișier vor fi grupate împreună.
    Într-un sistem de producție, un generator care citește fișiile individual ar fi ideal.
    """
    num_sequences = len(X) // T
    X_seq = X[:num_sequences*T].reshape(num_sequences, T, TARGET_SIZE[0], TARGET_SIZE[1], 3)
    y_seq = y[:num_sequences*T].reshape(num_sequences, T, -1)
    # Pentru etichetă, alegem eticheta primului segment (sau se poate face o majoritate)
    y_seq = y_seq[:, 0, :]
    return X_seq, y_seq

X_seq, y_seq = create_sequences(X_segments, y_segments, T)
print(f"Secvențe: {X_seq.shape}")

# --- Împărțirea datelor în antrenare și validare ---
X_train, X_val, y_train, y_val = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

# --- Construirea modelului ---
# Modelul CNN (folosind VGG16) pentru extragerea de caracteristici din imagini
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3))
for layer in base_model.layers:
    layer.trainable = False  # îngheață straturile

# Extrăgător de caracteristici care va procesa fiecare imagine
x = base_model.output
x = Flatten()(x)
feature_extractor = Model(inputs=base_model.input, outputs=x)

# Construiește modelul hibrid
sequence_input = Input(shape=(T, TARGET_SIZE[0], TARGET_SIZE[1], 3))
# Aplică CNN pe fiecare segment din secvență
td_features = TimeDistributed(feature_extractor)(sequence_input)
# Procesează secvența de caracteristici cu un LSTM
lstm_out = LSTM(128, return_sequences=False)(td_features)
# Strat final de clasificare
output = Dense(len(genres), activation='softmax')(lstm_out)
model = Model(inputs=sequence_input, outputs=output)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

checkpoint = ModelCheckpoint("best_model.h5", monitor='val_accuracy', save_best_only=True, mode='max')
early_stop = EarlyStopping(monitor='val_loss', patience=3)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=8,
    callbacks=[checkpoint, early_stop]
)

import matplotlib.pyplot as plt

# --- Vizualizare ---
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Val Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Val Loss")
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_plot.png")
plt.show()

# --- Salvarea modelului (opțional) ---
model.save("hybrid_cnn_lstm_final.h5")