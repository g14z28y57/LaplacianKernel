import numpy as np
from util import save_pickle, num_states, conditions, normalize_state, get_winner, get_legal_actions


def index_to_state(index):
    assert index < num_states
    state = [0] * 9
    chess = 0
    while index > 0:
        index, player = divmod(index, 3)
        state[chess] = player
        chess += 1
    return np.array(state, dtype=int)


def is_legal_state(state):
    p1 = np.where(state == 1)[0]
    p2 = np.where(state == 2)[0]

    if len(p2) != len(p1) + 1 and len(p2) != len(p1):
        return False

    # len(p2) == len(p1) -- p2 play first
    # len(p2) == len(p1) + 1 -- p1 play first
    p1_win_count = 0
    p2_win_count = 0
    for condition in conditions:
        if all(state[condition] == 1):
            p1_win_count += 1
        if all(state[condition] == 2):
            p2_win_count += 1
    return p1_win_count == 0 and p2_win_count <= 0


def main(data_path):
    result = []
    legal_states = []
    for state_idx in range(num_states):
        state = index_to_state(state_idx)
        if is_legal_state(state):
            legal_states.append(state)

    for state in legal_states:
        legal_actions = get_legal_actions(state)
        normalized_state = normalize_state(state).tolist()
        winner = get_winner(state)
        assert winner != 1

        if len(legal_actions) == 0:
            # 棋盘下满了
            next_state = state.copy()
            action = 0
            done = 1
            normalized_next_state = normalize_state(next_state).tolist()
            result.append([normalized_state, action, normalized_next_state, winner, done])

        for action in legal_actions:
            # 棋盘没下满
            next_state = state.copy()
            next_state[action] = 1
            done = int(winner == 2)
            normalized_next_state = normalize_state(next_state).tolist()
            result.append([normalized_state, action, normalized_next_state, winner, done])
            # if done == 1:
            #     print("="*20)
            #     print(state.reshape(3, 3), winner)

    print(len(result))
    save_pickle(result, data_path)


if __name__ == "__main__":
    main(data_path="data.pkl")
