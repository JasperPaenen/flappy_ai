import pygame
import sys
import random
import numpy as np
import json

# Initialize Pygame
pygame.init()

# Screen dimensions
SCREEN_WIDTH = 600
SCREEN_HEIGHT = 800

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# Game settings
FPS = 60
GRAVITY = 0.5
FLAP_STRENGTH = -8
PIPE_SPEED = 2
PIPE_GAP = 200

# Initialize screen
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Flappy Bird")

# Load assets
bird_image = pygame.Surface((30, 30))
bird_image.fill((255, 255, 0))

pipe_image = pygame.Surface((50, SCREEN_HEIGHT))
pipe_image.fill((0, 255, 0))

# Clock
clock = pygame.time.Clock()

class Bird:
    def __init__(self):
        self.x = 100
        self.y = SCREEN_HEIGHT // 2
        self.velocity = 0
        self.width = 30
        self.height = 30

    def flap(self):
        self.velocity = FLAP_STRENGTH

    def move(self):
        self.velocity += GRAVITY
        self.y += self.velocity

    def draw(self):
        screen.blit(bird_image, (self.x, self.y))

    def get_rect(self):
        return pygame.Rect(self.x, self.y, self.width, self.height)

class Pipe:
    def __init__(self, x):
        self.x = x
        self.top_height = random.randint(50, SCREEN_HEIGHT - PIPE_GAP - 50)
        self.bottom_height = SCREEN_HEIGHT - self.top_height - PIPE_GAP
        self.width = 50

    def move(self):
        self.x -= PIPE_SPEED

    def draw(self):
        # Draw top pipe
        screen.blit(pipe_image, (self.x, 0), (0, 0, self.width, self.top_height))
        # Draw bottom pipe
        screen.blit(pipe_image, (self.x, SCREEN_HEIGHT - self.bottom_height), (0, 0, self.width, self.bottom_height))

    def get_rects(self):
        top_rect = pygame.Rect(self.x, 0, self.width, self.top_height)
        bottom_rect = pygame.Rect(self.x, SCREEN_HEIGHT - self.bottom_height, self.width, self.bottom_height)
        return top_rect, bottom_rect

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.01
        self.bias_hidden = np.zeros((1, hidden_size))
        self.weights_hidden_output = np.random.randn(hidden_size, output_size) * 0.01
        self.bias_output = np.zeros((1, output_size))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, x):
        # Forward
        self.input = x
        self.hidden = self.relu(np.dot(x, self.weights_input_hidden) + self.bias_hidden)
        self.output = self.softmax(np.dot(self.hidden, self.weights_hidden_output) + self.bias_output)
        return self.output

    def backward(self, y_true, learning_rate):
        # Backward
        output_error = self.output - y_true
        hidden_error = np.dot(output_error, self.weights_hidden_output.T) * self.relu_derivative(self.hidden)

        # Update weights and biases
        self.weights_hidden_output -= learning_rate * np.dot(self.hidden.T, output_error)
        self.bias_output -= learning_rate * np.sum(output_error, axis=0, keepdims=True)
        self.weights_input_hidden -= learning_rate * np.dot(self.input.T, hidden_error)
        self.bias_hidden -= learning_rate * np.sum(hidden_error, axis=0, keepdims=True)

# Initialize data storage
training_data = []

# Modify the main game loop to collect data
def main():
    while True:  # Restart the game loop after death
        bird = Bird()
        pipes = [Pipe(SCREEN_WIDTH + i * 200) for i in range(3)]
        score = 0
        running = True
        game_started = False

        # Define the neural network
        input_size = 4  # Example: bird position, velocity, distance to pipe, pipe gap
        hidden_size = 8
        output_size = 2  # Flap or not
        nn = NeuralNetwork(input_size, hidden_size, output_size)

        while running:
            screen.fill(WHITE)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    # Save training data before quitting
                    with open("training_data.json", "w") as f:
                        json.dump(training_data, f)
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    if not game_started:
                        game_started = True
                    else:
                        bird.flap()

            if game_started:
                # Move and draw bird
                bird.move()
                bird.draw()

                # Move and draw pipes
                for pipe in pipes:
                    pipe.move()
                    pipe.draw()

                    # Check for collision
                    collision = bird.get_rect().colliderect(pipe.get_rects()[0]) or bird.get_rect().colliderect(pipe.get_rects()[1])
                    if collision:
                        running = False

                    # Check if pipe is off screen
                    if pipe.x + pipe.width < 0:
                        pipes.remove(pipe)
                        pipes.append(Pipe(SCREEN_WIDTH))
                        score += 1

                # Check if bird hits the ground or flies off screen
                if bird.y > SCREEN_HEIGHT or bird.y < 0:
                    running = False

                # Collect the current state
                if pipes:
                    next_pipe = pipes[0]
                    state = [
                        bird.y / SCREEN_HEIGHT,  # Normalize bird's vertical position
                        bird.velocity / 10,     # Normalize velocity
                        (next_pipe.x - bird.x) / SCREEN_WIDTH,  # Normalize horizontal distance to pipe
                        (next_pipe.top_height - bird.y) / SCREEN_HEIGHT  # Normalize vertical distance to gap
                    ]

                    # Record the action (1 for flap, 0 for no flap)
                    action = 1 if bird.velocity < 0 else 0

                    # Assign a reward
                    reward = 1 if not collision else -1

                    # Save the data
                    training_data.append({"state": state, "action": action, "reward": reward})

                # Display score
                font = pygame.font.Font(None, 36)
                score_text = font.render(f"Score: {score}", True, BLACK)
                screen.blit(score_text, (10, 10))

                # Example state and training loop for the neural network
                state = np.array([[bird.y / SCREEN_HEIGHT, bird.velocity / 10, (pipes[0].x - bird.x) / SCREEN_WIDTH, pipes[0].top_height / SCREEN_HEIGHT]])
                true_action = np.array([[1, 0]])  # Example one-hot encoded action (flap)

                # Forward pass
                predicted_action = nn.forward(state)

                # Backward pass (training)
                nn.backward(true_action, learning_rate=0.01)
            else:
                # Display start message
                font = pygame.font.Font(None, 48)
                start_text = font.render("Press SPACE to Start", True, BLACK)
                text_rect = start_text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2))
                screen.blit(start_text, text_rect)

            pygame.display.flip()
            clock.tick(FPS)

# Function to save the trained model
def save_model(nn, file_path):
    model_data = {
        "weights_input_hidden": nn.weights_input_hidden.tolist(),
        "bias_hidden": nn.bias_hidden.tolist(),
        "weights_hidden_output": nn.weights_hidden_output.tolist(),
        "bias_output": nn.bias_output.tolist(),
    }
    with open(file_path, "w") as f:
        json.dump(model_data, f)

# Function to load the trained model
def load_model(nn, file_path):
    with open(file_path, "r") as f:
        model_data = json.load(f)
    nn.weights_input_hidden = np.array(model_data["weights_input_hidden"])
    nn.bias_hidden = np.array(model_data["bias_hidden"])
    nn.weights_hidden_output = np.array(model_data["weights_hidden_output"])
    nn.bias_output = np.array(model_data["bias_output"])

# Load training data
def load_training_data(file_path):
    with open(file_path, "r") as f:
        training_data = json.load(f)
    
    # Prepare data
    states = np.array([data["state"] for data in training_data])
    actions = np.array([data["action"] for data in training_data])

    # Convert actions to one-hot encoding
    actions_one_hot = np.zeros((actions.size, 2))
    actions_one_hot[np.arange(actions.size), actions] = 1

    return states, actions_one_hot

# Train the neural network
def train_neural_network(nn, states, actions_one_hot, learning_rate=0.01, epochs=100000):
    for epoch in range(epochs):
        for state, true_action in zip(states, actions_one_hot):
            state = state.reshape(1, -1)  # Reshape for single input
            nn.forward(state)  # Forward pass
            nn.backward(true_action.reshape(1, -1), learning_rate)  # Backward pass

        if epoch % 100 == 0:
            print(f"Epoch {epoch} completed")

    print("Training complete!")

def main_training():
    # Define the neural network
    input_size = 4  # State features
    hidden_size = 8
    output_size = 2  # Flap or not
    nn = NeuralNetwork(input_size, hidden_size, output_size)

    # Load training data
    states, actions_one_hot = load_training_data("training_data.json")

    # Train the network
    train_neural_network(nn, states, actions_one_hot, learning_rate=0.01, epochs=100000)

    # Save the trained model
    save_model(nn, "trained_model.json")

# Fix the AI game loop to start automatically
def main_ai():
    # Define the neural network
    input_size = 4  # State features
    hidden_size = 8
    output_size = 2  # Flap or not
    nn = NeuralNetwork(input_size, hidden_size, output_size)

    # Load the trained model
    load_model(nn, "trained_model.json")

    while True:  # Restart the game loop after death
        bird = Bird()
        pipes = [Pipe(SCREEN_WIDTH + i * 200) for i in range(3)]
        score = 0
        running = True
        game_started = True  # Automatically start the game for AI

        while running:
            screen.fill(WHITE)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            if game_started:
                # Move and draw bird
                bird.move()
                bird.draw()

                # Move and draw pipes
                for pipe in pipes:
                    pipe.move()
                    pipe.draw()

                    # Check for collision
                    collision = bird.get_rect().colliderect(pipe.get_rects()[0]) or bird.get_rect().colliderect(pipe.get_rects()[1])
                    if collision:
                        running = False

                    # Check if pipe is off screen
                    if pipe.x + pipe.width < 0:
                        pipes.remove(pipe)
                        pipes.append(Pipe(SCREEN_WIDTH))
                        score += 1

                # Check if bird hits the ground or flies off screen
                if bird.y > SCREEN_HEIGHT or bird.y < 0:
                    running = False

                # Collect the current state
                if pipes:
                    next_pipe = pipes[0]
                    state = np.array([[
                        bird.y / SCREEN_HEIGHT,  # Normalize bird's vertical position
                        bird.velocity / 10,     # Normalize velocity
                        (next_pipe.x - bird.x) / SCREEN_WIDTH,  # Normalize horizontal distance to pipe
                        (next_pipe.top_height - bird.y) / SCREEN_HEIGHT  # Normalize vertical distance to gap
                    ]])

                    # Predict the action
                    predicted_action = nn.forward(state)
                    action = np.argmax(predicted_action)  # 0 for no flap, 1 for flap

                    # Perform the action
                    if action == 1:  # Ensure the bird flaps when the AI decides to flap
                        bird.flap()

                # Display score
                font = pygame.font.Font(None, 36)
                score_text = font.render(f"Score: {score}", True, BLACK)
                screen.blit(score_text, (10, 10))

            pygame.display.flip()
            clock.tick(FPS)

if __name__ == "__main__":
    # Uncomment the line below to train the neural network
    main_training()
    
    # Uncomment the line below to play the game with AI
    # main_ai()

    # Comment out the line below to disable manual play
    #main()
