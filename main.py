from src import load_data, preprocess, augmentation, build_model, train_model, evaluate, extract_all, extract_features
from src.feature_extraction import load_audio

file_paths, labels = load_data()
X = extract_all(file_paths)
X_train, X_test, y_train, y_test = preprocess(X, labels)

input_shape = (X_train.shape[1], X_train.shape[2])
num_classes = y_train.shape[1]

model = build_model(input_shape, num_classes)
history = train_model(model, X_train, X_test, y_train, y_test)
evaluate(model, X_test, y_test, history)