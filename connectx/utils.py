import numpy as np
from copy import copy, deepcopy
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import random
random.seed(1234)
tf.random.set_seed(1234)
class config():
    def __init__(self, rows=6,columns=7,inarow=4):
        self.rows = rows
        self.columns=columns
        self.inarow = inarow
CONFIG = config()

def make_submission(submission_path, weights_path, model_architecture): # note - architecture is fixed in the string for making the submission
    architecture = deepcopy(model_architecture)
    architecture.load_weights(weights_path)
    weights_serialized = [w.tolist() for w in architecture.get_weights()]
    with open(submission_path, mode="w") as file:
        file.write(
            f"""
def agent(obs,config):
    import tensorflow as tf
    import numpy as np
    from numpy import array
    from numpy import float32

    def vectorized(board, mark):
        vector = []
        for player in board:
          cell = [0,0,0]
          cell[player] = 1
          if mark == 2:
             cell[1], cell[2] = cell[2], cell[1]
          vector.extend(cell)
        return vector
    def get_action(q_values, board):
        legal = np.array([(True if board[c] == 0 else False) for c in range(config.columns)])
        return np.argmax(np.where(legal,q_values.numpy()[0],-np.inf))

    
    model = tf.keras.models.Sequential(
    [
        tf.keras.layers.Input(shape=(config.columns*config.rows*3,)),
        tf.keras.layers.Dense(units=128,activation="relu"),
        tf.keras.layers.Dense(units=128,activation="relu"),
        tf.keras.layers.Dense(units=128,activation="relu"),
        tf.keras.layers.Dense(units=64,activation="relu"),
        tf.keras.layers.Dense(units=32,activation="relu"),
        tf.keras.layers.Dense(units=16,activation="relu"),
        tf.keras.layers.Dense(units=config.columns)
    ]
    )
    weights = {weights_serialized}
    model.set_weights([array(w, dtype=float32) for w in weights])
    state_qn = np.expand_dims(np.array(vectorized(obs["board"],obs["mark"])), axis=0)
    q_values = model(state_qn)
    action = get_action(q_values,obs["board"])
    action = int(action)
    return action
"""
        )


def get_action(q_values, epsilon, board):


    if random.random() > epsilon:
        legal = np.array([(True if board[c] == 0 else False) for c in range(7)])

        return np.argmax(np.where(legal,q_values.numpy()[0],-np.inf))
    else:
        arr = [c for c in range(7) if board[c] == 0]
        if not arr:
            arr = [0,1,2,3,4,5,6]
        return random.choice(arr)

def get_experiences(memory_buffer, k):


    experiences = random.sample(memory_buffer, k=k)
    states = tf.convert_to_tensor(
        np.array([vectorized(e.state["board"]) for e in experiences if e is not None]), dtype=tf.float32
    )
    actions = tf.convert_to_tensor(
        np.array([e.action for e in experiences if e is not None]), dtype=tf.float32
    )
    rewards = tf.convert_to_tensor(
        np.array([e.reward for e in experiences if e is not None]), dtype=tf.float32
    )
    next_states = tf.convert_to_tensor(
        np.array([vectorized(e.next_state["board"]) for e in experiences if e is not None]), dtype=tf.float32
    )
    done_vals = tf.convert_to_tensor(
        np.array([e.done for e in experiences if e is not None]).astype(np.uint8),
        dtype=tf.float32,
    )
    return (states, actions, rewards, next_states, done_vals)

def vectorized(board, mark=1):
    vector = [7*[None] for _ in range(6)]
    for i, player in enumerate(board):
      cell = [0,0]
      if player != 0:
        cell[player-1] = 1
      if mark == 2:
        cell[0], cell[1] = cell[1], cell[0]
      vector[i//7][i%7] = cell
    return vector

def plot_history(point_history, **kwargs):

    lower_limit = 0
    upper_limit = len(point_history)

    window_size = (upper_limit * 10) // 100

    plot_rolling_mean_only = False
    plot_data_only = False

    if kwargs:
        if "window_size" in kwargs:
            window_size = kwargs["window_size"]

        if "lower_limit" in kwargs:
            lower_limit = kwargs["lower_limit"]

        if "upper_limit" in kwargs:
            upper_limit = kwargs["upper_limit"]

        if "plot_rolling_mean_only" in kwargs:
            plot_rolling_mean_only = kwargs["plot_rolling_mean_only"]

        if "plot_data_only" in kwargs:
            plot_data_only = kwargs["plot_data_only"]

    points = point_history[lower_limit:upper_limit]

    # Generate x-axis for plotting.
    episode_num = [x for x in range(lower_limit, upper_limit)]

    # Use Pandas to calculate the rolling mean (moving average).
    rolling_mean = pd.DataFrame(points).rolling(window_size).mean()

    plt.figure(figsize=(10, 7), facecolor="white")

    if plot_data_only:
        plt.plot(episode_num, points, linewidth=1, color="cyan")
    elif plot_rolling_mean_only:
        plt.plot(episode_num, rolling_mean, linewidth=2, color="magenta")
    else:
        plt.plot(episode_num, points, linewidth=1, color="cyan")
        plt.plot(episode_num, rolling_mean, linewidth=2, color="magenta")

    text_color = "black"

    ax = plt.gca()
    ax.set_facecolor("black")
    plt.grid()
    plt.xlabel("Episode", color=text_color, fontsize=30)
    plt.ylabel("Episode result", color=text_color, fontsize=30)
    yNumFmt = mticker.StrMethodFormatter("{x:,}")
    ax.yaxis.set_major_formatter(yNumFmt)
    ax.tick_params(axis="x", colors=text_color)
    ax.tick_params(axis="y", colors=text_color)
    plt.show()

def check_window(window, num_discs, piece, config=CONFIG):
    return (window.count(piece) == num_discs and window.count(0) == config.inarow-num_discs)

def count_windows(grid, num_discs, piece, config=CONFIG):
  num_windows = 0
  # horizontal
  for row in range(config.rows):
      for col in range(config.columns-(config.inarow-1)):
          window = list(grid[row, col:col+config.inarow])
          if check_window(window, num_discs, piece, config):
              num_windows += 1
  # vertical
  for row in range(config.rows-(config.inarow-1)):
      for col in range(config.columns):
          window = list(grid[row:row+config.inarow, col])
          if check_window(window, num_discs, piece, config):
              num_windows += 1
  # positive diagonal
  for row in range(config.rows-(config.inarow-1)):
      for col in range(config.columns-(config.inarow-1)):
          window = list(grid[range(row, row+config.inarow), range(col, col+config.inarow)])
          if check_window(window, num_discs, piece, config):
              num_windows += 1
  # negative diagonal
  for row in range(config.inarow-1, config.rows):
      for col in range(config.columns-(config.inarow-1)):
          window = list(grid[range(row, row-config.inarow, -1), range(col, col+config.inarow)])
          if check_window(window, num_discs, piece, config):
              num_windows += 1
  return num_windows

def get_heuristic(grid, mark, config=CONFIG):
  A, B, C, D, E, F = 1000, 100, 10, -10, -100, -1000

  grid = np.array(grid).reshape(config.rows, config.columns)


  num_twos = count_windows(grid, 2, mark, config)
  num_threes = count_windows(grid, 3, mark, config)
  num_fours = count_windows(grid, 4, mark, config)
  num_twos_opp = count_windows(grid, 2, (mark+1)%2, config)
  num_threes_opp = count_windows(grid, 3, (mark+1)%2, config)
  num_fours_opp = count_windows(grid, 4, (mark+1)%2, config)
  score =  (num_fours > 0)*A + B*num_threes + C*num_twos + D*num_twos_opp + E*num_threes_opp + (num_fours_opp > 0)*F
  return score, (num_fours > 0 or num_fours_opp > 0)

class Board:
    def __init__(self):
        self.state = [0]*42

    def step(self,action):
        reward, done = get_heuristic(self.state)
        is_filled = True
        for cell in self.state[0:7]:
            if cell == 0:
                is_filled = False
                break
        if done or is_filled:
            return [0]*42, reward, True, None
        
        next_state = [2 if x == 1 else 1 if x == 2 else 0 for x in self.state]
        place= 35 + action
        while(place>=0 and next_state[place] != 0):
            place -= 7
        next_state[place] = 1
        return next_state, reward, False, None
    def reset(self):
        return [0]*42