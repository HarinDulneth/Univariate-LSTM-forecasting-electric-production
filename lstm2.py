import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import ModelCheckpoint # type: ignore
from tensorflow.keras.models import Sequential, Model # type: ignore
from tensorflow.keras.layers import Dense, LSTM, Input, Concatenate # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore

# Load and Preprocess the data
data1 = pd.read_csv("ISU Enrollment.csv")
data1["Date"] = pd.to_datetime(data1["Year"].astype(str) + "-" + data1["Semester"].map({
    "Spring": "01", "Summer": "07", "Fall": "10"
}), format="%Y-%m")
data1.set_index("Date", inplace=True)
data1.sort_index(inplace=True)
data1 = data1["Total"].dropna()

data2 = pd.read_csv("Electric_Production.csv", parse_dates=["DATE"], index_col="DATE")
data2 = data2["IPG2211A2N"].dropna()

# Normalize the data
scaler1 = MinMaxScaler(feature_range=(0, 1))
scaler2 = MinMaxScaler(feature_range=(0, 1))

data1_scaled = scaler1.fit_transform(data1.values.reshape(-1, 1))
data2_scaled = scaler2.fit_transform(data2.values.reshape(-1, 1))

# Create sequences for LSTM input
def create_sequences(data, time_steps):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:i+time_steps, :])
        y.append(data[i+time_steps, 0])
    return np.array(X), np.array(y)

time_steps1 = 3
X1, y1 = create_sequences(data1_scaled, time_steps1)
time_steps2 = 12
X2, y2 = create_sequences(data2_scaled, time_steps2)

# Reshape X for LSTM input (samples, time steps, features)
X1 = X1.reshape(X1.shape[0], X1.shape[1], 1)
X2 = X2.reshape(X2.shape[0], X2.shape[1], 1)

# Build LSTM Branch for Dataset 1
input1 = Input(shape=(time_steps1, 1))
x1 = LSTM(50, activation="relu", return_sequences=True)(input1)
x1 = LSTM(50, activation="relu")(x1)
output1 = Dense(25, activation="relu")(x1)

# Build LSTM Branch for Dataset 2
input2 = Input(shape=(time_steps2, 1))
x2 = LSTM(50, activation="relu", return_sequences=True)(input2)
x2 = LSTM(50, activation="relu")(x2)
output2 = Dense(25, activation="relu")(x2)

# Merge outputs
merged_features = Concatenate()([output1, output2])
output = Dense(32, activation='relu')(merged_features)
output = Dense(1)(output)

# Model configuration and compiling
model = Model(inputs=[input1, input2], outputs=output)
model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mse", "mae"])

# Train the model
history = model.fit([X1, X2], y2, validation_split=0.2, epochs=50, batch_size=32, verbose=2)

# Plot training and validation loss
plt.figure(figsize=(12, 6))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Predict on training and test sets
predicted_train = model.predict([X2, X2], verbose=2)

# reverse normalization
predicted_train = scaler2.inverse_transform(predicted_train)
y_train_actual = scaler2.inverse_transform(y2.reshape(-1, 1))

# Plot the predictions vs actual train values
plt.figure(figsize=(12, 6))
plt.plot(y_train_actual, label="Actual_train")
plt.plot(predicted_train, label="Predicted_train")
plt.title("LSTM Predictions vs Actual Values for Train data")
plt.legend()
plt.show()

# Forecast future values
n_forecast = 3
last_sequence1 = data1_scaled[-time_steps1:].reshape(1, time_steps1, 1)
last_sequence2 = data2_scaled[-time_steps2:].reshape(1, time_steps2, 1)
future_predictions = []

for _ in range(n_forecast):
    prediction = model.predict([last_sequence1, last_sequence2], verbose=2)
    future_predictions.append(prediction[0, 0])

    # Shift sequences by removing the oldest value and adding the new prediction
    last_sequence1 = np.roll(last_sequence1, -1, axis=1)
    last_sequence1[0, -1, 0] = prediction[0, 0]

    last_sequence2 = np.roll(last_sequence2, -1, axis=1)
    last_sequence2[0, -1, 0] = prediction[0, 0]

# Reverse scale the predictions
future_predictions = scaler2.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# Plot future predictions
forecast_index = pd.date_range(start=data1.index[-1], periods=n_forecast + 1, freq="MS")[1:]
plt.figure(figsize=(12, 6))
plt.plot(data1, label="Original Data")
plt.plot(forecast_index, future_predictions, label="Forecast")
plt.title("LSTM Model Forecast")
plt.legend()
plt.show()

# Print future predictions
forecast_data1 = pd.DataFrame(future_predictions, index=forecast_index, columns=["Forecast"])
print(forecast_data1)
