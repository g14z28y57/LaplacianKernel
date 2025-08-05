import pickle
import numpy as np

num_states = pow(3, 9)
conditions = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6]
]


def normalize_state(state):
    result = np.zeros_like(state)
    result[state == 1] = 1
    result[state == 2] = -1
    return result


def denormalize_state(state):
    result = np.zeros_like(state)
    result[state == 1] = 1
    result[state == -1] = 2
    return result


def visualize_player(p):
    if p == 1:
        return "X"
    assert p == 2
    return "O"


def get_legal_actions(state):
    return np.argwhere(state == 0).reshape(-1).tolist()


def get_winner(state):
    for condition in conditions:
        if all(state[condition] == 1):
            return 1
        if all(state[condition] == 2):
            return 2
    return 0


def save_pickle(data, path):
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
