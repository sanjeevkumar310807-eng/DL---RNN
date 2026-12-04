# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset
The problem is to develop a Recurrent Neural Network (RNN) model that can predict future stock prices using historical closing price data. The model should be trained on normalized data from the given datasets and accurately forecast stock trends.
<img width="1067" height="342" alt="image" src="https://github.com/user-attachments/assets/b18c9947-810f-423e-aadd-d7b0449dadc6" />

## Theory
Predict future stock prices using an RNN model based on historical closing prices from trainset.csv and testset.csv, with data normalized using MinMaxScaler.


## DESIGN STEPS
### STEP 1: 

Load and normalize data, create sequences.

### STEP 2: 

Convert data to tensors and set up DataLoader.


### STEP 3: 

Define the RNN model architecture.


### STEP 4: 

Summarize, compile with loss and optimizer.


### STEP 5: 

Train the model with loss tracking.


### STEP 6: 


Predict on test data, plot actual vs. predicted prices.



## PROGRAM

### Name: V. Sanjeev kumar

### Register Number: 212225220090

```python
import numpy as np
def train_model(model, train_loader, criterion, optimizer, epochs=20):
    train_losses = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch =x_batch.to(device),y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss / len(train_loader))
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss / len(train_loader):.4f}")
# Plot training loss
    print('Name: Ragul K R')
    print('Register Number: 212224240123')
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training Loss Over Epochs')
    plt.legend()
    plt.show()
train_model(model,train_loader,criterion,optimizer)

## Step 4: Make Predictions on Test Set
model.eval()
with torch.no_grad():
    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()

# Inverse transform the predictions and actual values
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(actual)

# Plot the predictions vs actual prices
print('Name: Ragul K R')
print('Register Number: 212224240123')
plt.figure(figsize=(10, 6))
plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Stock Price Prediction using RNN')
plt.legend()
plt.show()
print(f'Predicted Price: {predicted_prices[-1]}')
print(f'Actual Price: {actual_prices[-1]}')

```

### OUTPUT

## Training Loss Over Epochs Plot

<img width="675" height="483" alt="Screenshot 2026-09-11 194607" src="https://github.com/user-attachments/assets/3618a1fa-f2b7-4835-a765-919c7bcbecb6" />

## True Stock Price, Predicted Stock Price vs time

<img width="789" height="529" alt="Screenshot 2026-09-11 194623" src="https://github.com/user-attachments/assets/6d32c34e-5cc7-4843-9e75-80b6628af8f7" />

### Predictions
<img width="222" height="50" alt="Screenshot 2026-09-11 194716" src="https://github.com/user-attachments/assets/79112b07-21f4-4898-9a1b-b200ca8d2ee8" />

## RESULT
Thus, a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data has been developed successfully.
