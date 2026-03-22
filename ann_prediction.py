import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import os

def train_ann_model_with_evaluation(
    csv_path, sector_code, save_model_path,
    input_length, epochs, batch_size, predict_days
):
    """
    Train or retrain an ANN model using the provided CSV data and sector code, then evaluate it and predict the next 7 days.

    Args:
    - csv_path (str): Path to the CSV file containing historical data.
    - sector_code (str): Static sector code to be applied to all rows.
    - save_model_path (str): Path to save or load the trained model.
    - input_length (int): Length of input sequences for the ANN.
    - epochs (int): Number of epochs to train the model.
    - batch_size (int): Batch size for training.
    - predict_days (int): Number of days to predict after training the model.

    Returns:
    - model (tf.keras.Model): The trained or retrained ANN model.
    """
    print("Starting ANN model training and evaluation...")

    # Load and preprocess data
    data = pd.read_csv(csv_path)
    data['date'] = pd.to_datetime(data['Date'])
    data.sort_values(by='date', inplace=True)
    all_dates = pd.date_range(start=data['date'].min(), end=data['date'].max())
    data = data.set_index('date').reindex(all_dates).reset_index()
    data.rename(columns={'index': 'date'}, inplace=True)
    data.interpolate(method='linear', inplace=True)
    data['sector_code'] = int(sector_code)
    feature_columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'sector_code']
    scaler = StandardScaler()
    data[feature_columns] = scaler.fit_transform(data[feature_columns])
    data[feature_columns] = data[feature_columns].astype(np.float32)

    # Prepare input-output pairs
    def create_sequences(data, target_columns, input_length):
        X, y = [], []
        for i in range(len(data) - input_length - 1):
            X.append(data.iloc[i:i + input_length][feature_columns].values)
            y.append(data.iloc[i + input_length][target_columns].values)
        return np.array(X), np.array(y)

    target_columns = ['Open', 'Close']
    X, y = create_sequences(data, target_columns, input_length)
    X = X.astype(np.float32)
    y = y.astype(np.float32)

    # Flatten input for ANN
    X = X.reshape(X.shape[0], -1)

    # Load or create ANN model
    if os.path.exists(save_model_path):
        print(f"Model already exists at {save_model_path}. Loading and recompiling...")
        model = load_model(save_model_path)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
        print("Model loaded. Retraining with the new dataset...")
    else:
        print("No existing model found. Creating a new ANN model...")
        # Build the ANN model
        model = Sequential([
            Input(shape=(X.shape[1],)),
            Dense(128, activation='relu'),
            Dense(64, activation='relu'),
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

    # Evaluate the model (same as before, with flattening for ANN)
    print("Evaluating the model on the last 10% of the data...")
    test_split_index = int(len(data) * 0.9)
    test_data = data.iloc[test_split_index - input_length:]
    test_X = []
    for i in range(input_length, len(test_data)):
        test_X.append(test_data.iloc[i - input_length:i][feature_columns].values)
    test_X = np.array(test_X)
    test_X = test_X.reshape(test_X.shape[0], -1)  # Flatten for ANN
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
    last_sequence = data.iloc[-input_length:][feature_columns].values.reshape((1, input_length * len(feature_columns)))  # Flatten the sequence
    next_predictions = []
    for _ in range(predict_days):
        pred = model.predict(last_sequence)[0]
        next_predictions.append(pred)

        # Update the sequence with the predicted values (only the Open and Close columns)
        last_sequence = np.roll(last_sequence, shift=-len(feature_columns), axis=1)
        last_sequence[0, -len(target_columns):] = pred  # Only update Open and Close predictions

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
    
    # Return the figure
    return plt.gcf()


# Example usage
#csv_path = r'C:\\Coding\\Python\\Ann-StockPrediction\\csv_database\\AAPL_2019-11-15_to_2024-11-25.csv'
#sector_code = '0003'
#input_length = 30
#epochs = 1000
#batch_size = 16

# Train and evaluate
#model = train_ann_model_with_evaluation(
    csv_path, sector_code,
    save_model_path=r"C:\\Coding\\Python\\Ann-StockPrediction\\models\\ann_model.h5",
    input_length=input_length,
    epochs=epochs,
    batch_size=batch_size,
    predict_days=7
#)
