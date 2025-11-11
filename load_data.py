import json
import numpy as np
import matplotlib.pyplot as plt

# Load the trained model data
with open("trained_model.json", "r") as file:
    model_data = json.load(file)

# Print the keys to understand the structure
print("Keys in the model data:", model_data.keys())

# Optionally, inspect specific parts of the data
for key, value in model_data.items():
    print(f"\nKey: {key}")
    print(f"Value: {value}")

# Visualize weights_input_hidden
weights_input_hidden = np.array(model_data["weights_input_hidden"])
plt.figure(figsize=(10, 6))
plt.imshow(weights_input_hidden, cmap="viridis", aspect="auto")
plt.colorbar()
plt.title("Weights: Input to Hidden Layer")
plt.xlabel("Hidden Neurons")
plt.ylabel("Input Features")
plt.show()

# Visualize weights_hidden_output
weights_hidden_output = np.array(model_data["weights_hidden_output"])
plt.figure(figsize=(10, 6))
plt.imshow(weights_hidden_output, cmap="viridis", aspect="auto")
plt.colorbar()
plt.title("Weights: Hidden to Output Layer")
plt.xlabel("Output Neurons")
plt.ylabel("Hidden Neurons")
plt.show()

# Print biases
print("Biases for Hidden Layer:", model_data["bias_hidden"])
print("Biases for Output Layer:", model_data["bias_output"])