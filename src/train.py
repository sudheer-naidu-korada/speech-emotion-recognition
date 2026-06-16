from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from config.config import EPOCHS, BATCH_SIZE

def get_callbacks():
    checkpoint = ModelCheckpoint(filepath='models/best_model.h5', monitor='val_accuracy', save_best_only=True)
    early_stopping = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
    return [checkpoint, early_stopping, reduce_lr]

def train_model(model, X_train, X_test, y_train, y_test):
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=get_callbacks())
    model.save('models/final_model.h5')
    return history