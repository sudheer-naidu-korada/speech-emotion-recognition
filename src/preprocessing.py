import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from config.config import TEST_SIZE, RANDOM_SEED

def scale_features(X):
    scaler = StandardScaler()
    N, features, T = X.shape
    X_reshaped = X.reshape(N,-1)
    X_scaled = scaler.fit_transform(X_reshaped)
    X_scaled = X_scaled.reshape(N,182,T)
    joblib.dump(scaler, "models/scaler.pkl")
    return X_scaled

def encode_labels(y):
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_onehot = to_categorical(y_encoded)
    return y_onehot, le

def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    return X_train, X_test, y_train, y_test

def preprocess(X, y):
    X_scaled = scale_features(X)
    y_labelled, le = encode_labels(y)
    return split_data(X_scaled, y_labelled)