import os
import glob
from config.config import DATA_PATH, EMOTIONS

def load_data(data_path=DATA_PATH):
    file_paths=[]
    labels=[]

    files = glob.glob(os.path.join(data_path,"**","*.wav"), recursive=True)

    for file in files:
                      
        filename = os.path.basename(file)

        parts = filename.split('.')[0].split('-')

        emotion_code = parts[2]

        label = EMOTIONS.get(emotion_code, None)

        if label is None:
            continue

        file_paths.append(file)
        labels.append(label)

    return file_paths, labels