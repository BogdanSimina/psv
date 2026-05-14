#  Music Genre Classifier

Proiect de clasificare automată a genurilor muzicale folosind un model AI (CNN+LSTM) pentru analiza fișierelor audio `.wav`. Sistemul include un server Flask pentru inferență și o aplicație mobilă React Native pentru interacțiunea cu utilizatorul.

---

## Tehnologii utilizate
- **React Native + Expo** – aplicație mobilă
- **Flask** – server backend pentru inferență AI
- **TensorFlow / Keras** – model AI CNN+LSTM
- **Python** – prelucrare audio și inferență
- **Expo DocumentPicker** – selectare fișiere audio
- **Expo FileSystem** – încărcare fișiere audio

---

## Informații despre rulare

###  Pași pentru rulare locală:

####  Aplicația mobilă
1. Instalează Node.js și npm (dacă nu sunt deja instalate).
2. Instalează Expo CLI:
```bash
npm install -g expo-cli
```
3. Instalează dependențele proiectului:
```bash
npm install
npx expo install expo-document-picker expo-file-system expo-router
```
4. Rulează aplicația:
```bash
npx expo start --dev-client
```
5. Crează un development build:
```bash
npx expo run:ios
# sau
npx expo run:android
```

#### Server Flask
1. Instalează Python 3.8+.
2. Instalează pachetele necesare:
```bash
pip install flask tensorflow numpy librosa opencv-python
```
3. Rulează serverul:
```bash
python3 server.py
```
Serverul va porni pe:
```
http://localhost:5055/predict
```

---

##  Detalii despre modelul AI
- **Arhitectură:** CNN+LSTM
- **Preprocesare audio:** Spectrogramă Mel, MFCC
- **Parametrii principali:**
  - `n_fft = 2048`, `hop_length = 512`, `n_mels = 128`
  - 128 unități LSTM
  - Optimizator: Adam
  - Funcție pierdere: categorical_crossentropy
- **Performanță:** Acuratețe validare ~72.8%

---

## Bazele de date utilizate
- **FMA Small** (Free Music Archive) – [Link către dataset](https://github.com/mdeff/fma)
- **GTZAN Genre Collection** – [Link către dataset](http://marsyas.info/downloads/datasets.html)

---

## Conținutul arhivei
- `app/` – codul aplicației React Native.
- `server.py` – codul serverului Flask.
- `model/` – fișierul modelului antrenat (`.h5`).
- `README.md` – acest document.
