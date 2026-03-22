import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import os


def train_lstm_model_with_evaluation(
    csv_path, sector_code, save_model_path,
    input_length, epochs, batch_size, predict_days
):
    """
    Train or retrain an LSTM model using the provided CSV data and sector code, then evaluate it.
    Additionally, predicts the next `predict_days` days after the last date in the dataset.

    Args:
    - csv_path (str): Path to the CSV file containing historical data.
    - sector_code (str): Static sector code to be applied to all rows.
    - save_model_path (str): Path to save or load the trained model.
    - input_length (int): Length of input sequences for the LSTM.
    - epochs (int): Number of epochs to train the model.
    - batch_size (int): Batch size for training.
    - predict_days (int): Number of days to predict after the last date in the CSV.

    Returns:
    - model (tf.keras.Model): The trained or retrained LSTM model.
    """
    print("Starting LSTM model training and evaluation...")

    # Load the data
    data = pd.read_csv(csv_path)

    # Ensure the date column is in datetime format
    data['date'] = pd.to_datetime(data['Date'])  # Use 'Date' as per your CSV
    data.sort_values(by='date', inplace=True)

    # Fill missing dates (if any)
    all_dates = pd.date_range(start=data['date'].min(), end=data['date'].max())
    data = data.set_index('date').reindex(all_dates).reset_index()
    data.rename(columns={'index': 'date'}, inplace=True)

    # Interpolate missing data
    data.interpolate(method='linear', inplace=True)

    # Add the sector code as a feature
    data['sector_code'] = int(sector_code)
        
    # Normalize features using Z-score normalization
    feature_columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'sector_code']
    scaler = StandardScaler()
    data[feature_columns] = scaler.fit_transform(data[feature_columns])

    # Ensure the data is in float32 format (important for TensorFlow)
    data[feature_columns] = data[feature_columns].astype(np.float32)
    
    # Prepare input-output pairs for the LSTM
    def create_sequences(data, target_columns, input_length):
        X, y = [], []
        for i in range(len(data) - input_length - 1):
            X.append(data.iloc[i:i+input_length][feature_columns].values)
            y.append(data.iloc[i+input_length][target_columns].values)
        return np.array(X), np.array(y)

    target_columns = ['Open', 'Close']
    X, y = create_sequences(data, target_columns, input_length)
    
    # Ensure the X and y are in float32
    X = X.astype(np.float32)
    y = y.astype(np.float32)

    # Check if a preexisting model exists
    if os.path.exists(save_model_path):
        print(f"Model already exists at {save_model_path}. Loading and recompiling...")
        model = load_model(save_model_path)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
        print("Model loaded. Retraining with the new dataset...")
    else:
        print("No existing model found. Creating a new LSTM model...")
        # Build the LSTM model
        model = Sequential([
            Input(shape=(input_length, len(feature_columns))),
            LSTM(64, return_sequences=True),
            LSTM(32),
            Dense(len(target_columns))
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

    # Early stopping to prevent overfitting
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # Train the model
    print("Starting training...")
    model.fit(X, y, epochs=epochs, batch_size=batch_size, validation_split=0.2, callbacks=[early_stopping], verbose=1)

    # Save the trained model
    model.save(save_model_path)
    print(f"Model trained and saved to {save_model_path}")

    # Evaluate the model
    print("Evaluating the model on the last 10% of the data...")
    test_split_index = int(len(data) * 0.9)
    test_data = data.iloc[test_split_index - input_length:]
    test_X = []
    for i in range(input_length, len(test_data)):
        test_X.append(test_data.iloc[i - input_length:i][feature_columns].values)
    test_X = np.array(test_X)
    test_y_actual = test_data.iloc[input_length:][target_columns].values

    # Ensure test data is in float32
    test_X = test_X.astype(np.float32)
    test_y_actual = test_y_actual.astype(np.float32)

    # Make predictions
    predictions = model.predict(test_X)

    # Denormalize predictions and actual values
    predictions_denorm = scaler.inverse_transform(
        np.hstack([predictions, np.zeros((predictions.shape[0], len(feature_columns) - len(target_columns)))]))
    predictions_denorm = predictions_denorm[:, :len(target_columns)]

    actual_denorm = scaler.inverse_transform(
        np.hstack([test_y_actual, np.zeros((test_y_actual.shape[0], len(feature_columns) - len(target_columns)))]))
    actual_denorm = actual_denorm[:, :len(target_columns)]

    # Calculate MAE
    mae_open = mean_absolute_error(actual_denorm[:, 0], predictions_denorm[:, 0])
    mae_close = mean_absolute_error(actual_denorm[:, 1], predictions_denorm[:, 1])
    print(f"Mean Absolute Error (Open): {mae_open}")
    print(f"Mean Absolute Error (Close): {mae_close}")

    # Predict the next 7 days
    last_sequence = data.iloc[-input_length:][feature_columns].values.reshape((1, input_length, len(feature_columns)))
    next_predictions = []
    for _ in range(predict_days):
        pred = model.predict(last_sequence)[0]
        next_predictions.append(pred)
        last_sequence = np.roll(last_sequence, shift=-1, axis=1)
        last_sequence[0, -1, 0] = pred[0]  # Update Open prediction
        last_sequence[0, -1, 1] = pred[1]  # Update Close prediction
        last_sequence[0, -1, 2:] = last_sequence[0, -1, 2:]  # Keep other features the same

    next_predictions = np.array(next_predictions)

    # Denormalize predicted values
    next_predictions_denorm = scaler.inverse_transform(
        np.hstack([next_predictions, np.zeros((next_predictions.shape[0], len(feature_columns) - len(target_columns)))]))
    next_predictions_denorm = next_predictions_denorm[:, :len(target_columns)]

    # Get the last date from the CSV
    last_date = data['date'].iloc[-1]

    # Create the dates for the predicted days
    predicted_dates = pd.date_range(start=last_date, periods=predict_days + 1, freq='D')[1:]

    # Plot actual vs predicted
    plt.figure(figsize=(14, 7))
    plt.plot(test_data.iloc[input_length:]['date'], actual_denorm[:, 0], label="Actual Open", color='blue')
    plt.plot(test_data.iloc[input_length:]['date'], actual_denorm[:, 1], label="Actual Close", color='green')
    plt.plot(test_data.iloc[input_length:]['date'], predictions_denorm[:, 0], label="Predicted Open", color='red', linestyle='--')
    plt.plot(test_data.iloc[input_length:]['date'], predictions_denorm[:, 1], label="Predicted Close", color='orange', linestyle='--')

    # Plot the predicted next 7 days
    plt.plot(predicted_dates, next_predictions_denorm[:, 0], label="Predicted Open (Next 7 Days)", color='purple', linestyle='-.')
    plt.plot(predicted_dates, next_predictions_denorm[:, 1], label="Predicted Close (Next 7 Days)", color='brown', linestyle='-.')

    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title("Actual vs Predicted Open and Close Prices")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
    
    # Return the figure
    return plt.gcf()


#Example usage
csv_path = r'C:\Coding\Python\StockPrediction\csv_database\TSLA_2020-03-04_to_2025-03-03.csv'
sector_code = '0003'
input_length = 30
epochs = 1000
batch_size = 16
predict_days = 365

#Train and evaluate
model = train_lstm_model_with_evaluation(
    csv_path, sector_code,
    save_model_path=r"C:\Coding\Python\Ann-StockPrediction\models\lstm_model.h5",
    input_length=input_length,
    epochs=epochs,
    batch_size=batch_size,
    predict_days=predict_days
)
