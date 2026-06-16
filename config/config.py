import os
DATA_PATH = os.path.join("data","raw")
PROCESSED_PATH = os.path.join("data","processed")
MODEL_PATH = os.path.join("models")
RESULTS_PATH = os.path.join("results")

#Audio Settings
SAMPLE_RATE = 22050
DURATION = 3
EMOTIONS = {
    '01':'neutral',
    '02':'calm',
    '03':'happy',
    '04':'sad',
    '05':'angry',
    '06':'fearful',
    '07':'disgust',
    '08':'surprised'
}

#Model Parameters
BATCH_SIZE = 32
EPOCHS = 75
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TEST_SIZE = 0.2
RANDOM_SEED = 42