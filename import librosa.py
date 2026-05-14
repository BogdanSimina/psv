import os
import pandas as pd
import shutil
from pydub import AudioSegment
import librosa
import numpy as np
import glob

# Setări pentru directoare
DATASET_PATH = "./fma_small"
METADATA_PATH = "./fma_metadata/tracks.csv"
OUTPUT_PATH = "./dataset_wav"

# Citirea fișierului metadata
try:
    df = pd.read_csv(METADATA_PATH, index_col=0, header=[0, 1])
except FileNotFoundError:
    print(f"Eroare: Nu s-a găsit {METADATA_PATH}. Asigură-te că ai extras corect fma_metadata.zip.")
    exit()

# Alegem doar fișierele care au genuri definite
df_genre = df[('track', 'genre_top')].dropna()
GENRES = df_genre.unique()
print("Genuri găsite:", GENRES)

# Creăm directoarele pentru genuri
for genre in GENRES:
    genre_path = os.path.join(OUTPUT_PATH, genre)
    os.makedirs(genre_path, exist_ok=True)

# Conversia fișierelor MP3 în WAV
for track_id, genre in df_genre.items():
    subfolder = f"{track_id // 1000 * 1000:03d}"
    mp3_path = os.path.join(DATASET_PATH, subfolder, f"{track_id:06d}.mp3")
    wav_path = os.path.join(OUTPUT_PATH, genre, f"{track_id:06d}.wav")
    
    if not os.path.exists(mp3_path):
        print(f"Fișier lipsă: {mp3_path}")
        continue
    
    if os.path.exists(wav_path):
        print(f"Fișier deja convertit: {wav_path}")
        continue
    
    try:
        audio = AudioSegment.from_mp3(mp3_path)
        audio.export(wav_path, format="wav")
        print(f"Convertit: {wav_path}")
    except Exception as e:
        print(f"Eroare conversie {mp3_path}: {e}")