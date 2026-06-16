import numpy as np
import librosa
from tqdm import tqdm
from config.config import (SAMPLE_RATE, DURATION, N_MFCC, N_FFT, HOP_LENGTH, N_MELS)

def load_audio(file_path, sr=SAMPLE_RATE, duration=DURATION):
    audio, sr = librosa.load(file_path, sr=sr, duration=duration)
    target_length = sr * DURATION
    if len(audio) > target_length:
        audio = audio[:target_length]
    else:
        audio = np.pad(audio, (0, target_length-len(audio)))
    return audio, sr

def extract_mfcc(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return mfcc

def extract_mel_spectrogram(audio, sr):
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db

def extract_chroma(audio, sr):
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return chroma

def extract_zcr(audio):
    zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=HOP_LENGTH)
    return zcr

def extract_rms(audio):
    rms = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)
    return rms

def extract_features(file_path):
    audio, sr = load_audio(file_path)
    mfcc = extract_mfcc(audio, sr)
    mel_db = extract_mel_spectrogram(audio, sr)
    chroma = extract_chroma(audio, sr)
    zcr = extract_zcr(audio)
    rms = extract_rms(audio)

    feature_set = np.vstack([mfcc, mel_db, chroma, zcr, rms])
    return feature_set

def extract_all(file_paths):
    all_features = []
    for path in tqdm(file_paths, desc="Extracting features"):
        try:
            features = extract_features(path)
            all_features.append(features)
        except Exception as e:
            print(f"Skipping {path}: {e}")
    feature_set = np.array(all_features)
    return feature_set