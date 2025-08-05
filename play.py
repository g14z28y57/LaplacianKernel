import numpy as np
from util import get_winner
from util import visualize_player as vp
from util import get_legal_actions
import torch
from model import DQN
import os


class Game:
    def __init__(self):
        self.state = np.zeros(9, dtype=np.int32)
        self.player = 1
        self.winner = 0
        self.over = False

    def reset(self):
        self.state = np.zeros(9, dtype=np.int32)
        self.player = 1
        self.winner = 0
        self.over = False

    def step(self, action):
        self.state[action] = self.player
        self.winner = get_winner(self.state)
        if self.winner == 0:
            self.player = 3 - self.player
        legal_actions = get_legal_actions(self.state)
        self.over = (self.winner == 1) or (self.winner == -1) or (len(legal_actions) == 0)
        return self.over

    def visualize(self):
        board = self.state.reshape(3, 3)
        print("="*20)
        for i in range(3):
            print(f"{vp(board[i][0])} {vp(board[i][1])} {vp(board[i][2])}")
        print("=" * 20)


@torch.inference_mode()
def main():
    game = Game()
    checkpoint_path = "checkpoint.pth"
    device = torch.device("cuda")

    model = DQN(state_dim=9, action_dim=9, num_layer=3, hidden_dim=64).to(device)
    model.train()
    assert os.path.exists(checkpoint_path)
    model_state = torch.load(checkpoint_path, weights_only=True)
    model.load_state_dict(model_state)
    model.eval()
    while not game.over:
        game.state = np.array([-1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=int)
        state = torch.tensor(game.state, dtype=torch.float).to(device)
        next_q_all_actions = model(state)
        next_q_all_actions[game.state != 0] = 0
        print(next_q_all_actions)
        from IPython import embed
        embed()


if __name__ == "__main__":
    main()
