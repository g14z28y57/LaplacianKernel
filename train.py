from torch.utils.data import Dataset, DataLoader
from util import load_pickle, conditions
import torch
from model import DQN
import os
import torch.nn as nn
import torch.optim as optim


def compute_reward(winner):
    reward = torch.zeros_like(winner, dtype=torch.float)
    reward[winner == 1] = 1.0
    reward[winner == 2] = -1.0
    return reward.reshape(-1, 1)


class GameDataset(Dataset):
    def __init__(self, data_path):
        super().__init__()
        self.data = load_pickle(data_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        state, action, next_state, winner, done = self.data[index]
        state = torch.tensor(state, dtype=torch.long)
        action = torch.tensor(action, dtype=torch.long)
        next_state = torch.tensor(next_state, dtype=torch.long)
        winner = torch.tensor(winner, dtype=torch.long)
        done = torch.tensor(done, dtype=torch.long)
        return state, action, next_state, winner, done


def get_win_batch(state):
    win_batch = torch.zeros(state.shape[0]).bool().to(state.device)
    for condition in conditions:
        win_batch |= (state[:, condition] == 1).all(dim=1)
    return win_batch


def get_loss_batch(state):
    loss_batch = torch.zeros(state.shape[0]).bool().to(state.device)
    for condition in conditions:
        loss_batch |= (state[:, condition] == -1).all(dim=1)
    return loss_batch


def train():
    data_path = "data.pkl"
    batch_size = 128
    gamma = 0.95
    checkpoint_path = "checkpoint.pth"
    device = torch.device("cuda")
    learning_rate = 1e-3
    num_epochs = 1000
    print_every = 1000
    target_update_every = 50
    save_every = 100

    main_model = DQN(state_dim=9, action_dim=9, num_layer=3, hidden_dim=64).to(device)
    main_model.train()
    if os.path.exists(checkpoint_path):
        model_state = torch.load(checkpoint_path, weights_only=True)
        main_model.load_state_dict(model_state)
    target_model = DQN(state_dim=9, action_dim=9, num_layer=3, hidden_dim=64).to(device)
    target_model.load_state_dict(main_model.state_dict())
    target_model.eval()

    dataset = GameDataset(data_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(main_model.parameters(), lr=learning_rate)

    count = 0
    losses = []
    for epoch in range(num_epochs):
        for state, action, next_state, winner, done in dataloader:
            state = state.to(device)

            # if state.all():
            #     from IPython import embed
            #     embed()
            next_state = -next_state.to(device)
            winner = winner.to(device)
            done = done.reshape(-1, 1).to(device)
            action = action.reshape(-1, 1).to(device)

            q_value_all_actions = main_model(state)
            q_value = q_value_all_actions.gather(1, action)

            with torch.no_grad():
                # TODO - check game that winners
                next_q_all_actions = target_model(next_state)

                is_done_batch = (next_state != 0).all(dim=1)
                illegal_mask = (next_state != 0)
                next_q_all_actions[illegal_mask] = -torch.inf
                next_q_value = torch.zeros_like(next_q_all_actions.max(1)[0])  # 假设都是平局或者没下完
                next_q_value[~is_done_batch] = next_q_all_actions[~is_done_batch].max(1)[0]  # 如果没下完
                is_win_batch = get_win_batch(next_state)
                next_q_value[is_win_batch] = 1  # 如果 action 执行后赢了
                is_loss_batch = get_loss_batch(next_state)
                next_q_value[is_loss_batch] = -1  # 如果 action 执行后输了，那么 action 执行前就输了，此时应该有 assert
                next_q_value = next_q_value.reshape(-1, 1)

            # try:
            #     assert done == 1 or next_q_value > -torch.inf
            # except:
            #     from IPython import embed
            #     embed()

            reward = compute_reward(winner)

            # TODO - this is not correct
            target_value = reward + gamma * next_q_value * (1 - done)

            # from IPython import embed
            # embed()

            loss = loss_fn(q_value, target_value)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

            count += 1
            if count % print_every == 0:
                avg_loss = sum(losses) / len(losses)
                print(f"epoch: {epoch}, iteration: {count}, loss: {avg_loss:.6f}")
                losses = []

        if (epoch + 1) % target_update_every == 0:
            print("update target model weights")
            target_model.load_state_dict(main_model.state_dict())

        if (epoch + 1) % save_every == 0:
            print("save model weights")
            torch.save(main_model.state_dict(), checkpoint_path)


if __name__ == "__main__":
    train()
