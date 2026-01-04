import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ==========================
# PARAMETERS
# ==========================
N = 25                 # total neurons (must be a perfect square)
beta = 2.5             # inverse temperature (higher = more deterministic)
steps_per_frame = 5    # updates per animation frame
frames = 150           # animation length

L = int(np.sqrt(N))    # for visualization

# ==========================
# TARGET PATTERN (MEMORY)
# ==========================
# Example:  1 -1  1 -1  1
target_pattern = np.array([
     1, -1,  1, -1,  1,
    -1,  1, -1,  1, -1,
     1, -1,  1, -1,  1,
    -1,  1, -1,  1, -1,
     1, -1,  1, -1,  1
])

# ==========================
# HEBBIAN WEIGHTS (ISING COUPLINGS)
# ==========================
W = np.outer(target_pattern, target_pattern) / N
np.fill_diagonal(W, 0)

# ==========================
# INITIAL RANDOM STATE
# ==========================
state = np.random.choice([-1, 1], size=N)

initial_state = state.copy()

# ==========================
# ENERGY FUNCTION
# ==========================
def energy(state):
    return -0.5 * np.dot(state, np.dot(W, state))

# ==========================
# OVERLAP (PATTERN RECOGNITION MEASURE)
# ==========================
def overlap(state, pattern):
    return np.dot(state, pattern) / N

# ==========================
# UPDATE RULE (ISING / GLAUBER DYNAMICS)
# ==========================
def update_state():
    global state
    for _ in range(steps_per_frame):
        i = np.random.randint(N)
        h = np.dot(W[i], state)
        p = 1.0 / (1.0 + np.exp(-2 * beta * h))
        state[i] = 1 if np.random.rand() < p else -1

# ==========================
# VISUALIZATION SETUP
# ==========================
fig, axes = plt.subplots(1, 3, figsize=(10, 4))

titles = ["Initial (Random)", "Current State", "Target Pattern"]
images = []

for ax, title in zip(axes, titles):
    ax.set_title(title)
    ax.axis("off")

images.append(axes[0].imshow(initial_state.reshape(L, L),
                             cmap="gray", vmin=-1, vmax=1))

images.append(axes[1].imshow(state.reshape(L, L),
                             cmap="gray", vmin=-1, vmax=1))

images.append(axes[2].imshow(target_pattern.reshape(L, L),
                             cmap="gray", vmin=-1, vmax=1))

# ==========================
# ANIMATION FUNCTION
# ==========================
def animate(frame):
    update_state()
    images[1].set_data(state.reshape(L, L))

    ov = overlap(state, target_pattern)
    axes[1].set_title(f"Current State\nOverlap = {ov:.2f}")

    return images

# ==========================
# RUN ANIMATION
# ==========================
ani = FuncAnimation(fig, animate, frames=frames, interval=100)
plt.tight_layout()
ani.save("neural_state_2.gif",writer="pillow",fps=20)
plt.show()