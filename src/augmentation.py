import numpy as np
import librosa

def add_noise(audio):
    noise = np.random.randn(len(audio))
    noise *= 0.005
    audio += noise
    return audio

def time_stretch(audio):
    audio = librosa.effects.time_stretch(audio, np.random.uniform(0.8,1.2))
    return audio

def pitch_shift(audio, sr):
    audio = librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=np.random.randint(-3,3))
    return audio

def augmentation(audio, sr):
    return [add_noise(audio), time_stretch(audio), pitch_shift(audio, sr)]