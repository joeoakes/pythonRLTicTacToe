import random
import numpy as np


class TicTacToe:
    def __init__(self):
        self.board = [' '] * 9
        self.done = False

    def available_moves(self):
        return [i for i, cell in enumerate(self.board) if cell == ' ']

    def make_move(self, position, player):
        self.board[position] = player

    def check_winner(self):
        wins = [
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (0, 3, 6),
            (1, 4, 7),
            (2, 5, 8),
            (0, 4, 8),
            (2, 4, 6)
        ]
        for a, b, c in wins:
            if self.board[a] == self.board[b] == self.board[c] != ' ':
                return self.board[a]
        return None

    def display(self):
        print("\nBoard:")
        for i in range(0, 9, 3):
            print(f" {self.board[i]} | {self.board[i+1]} | {self.board[i+2]}")
            if i < 6:
                print("---|---|---")
        print()

# Alpha (α) — Learning Rate
# Default: alpha = 0.5 → balances past and present experience.
# Lower values (e.g., 0.1) → slow learning; agent remembers past strongly (stable but slower).
# Higher values (e.g., 0.9) → fast learning; reacts heavily to recent results (unstable but faster).
#
# Gamma (γ) — Discount Factor Controls how much the agent cares about future rewards.
# Default: gamma = 0.9
# Low values (0.1–0.5) → agent prefers immediate reward (short-sighted).
# High values (0.9–0.99) → agent plans for the long game (looks ahead to win conditions).
#
# Epsilon (ε) — Exploration Rate Controls how often the agent explores random moves.
# Default: epsilon = 0.1 (10% random moves)
# Higher ε (0.3–0.5) → more exploration early; slower to exploit.
# Lower ε (0.01) → more deterministic play; risks getting stuck in suboptimal patterns.
class QLearningAgent:
    def __init__(self, alpha=0.5, gamma=0.9, epsilon=0.1):
        self.Q = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_Q(self, state, action):
        return self.Q.get((state, action), 0.0)

    def choose_action(self, state, actions):
        # ε-greedy selection
        if random.random() < self.epsilon:
            return random.choice(actions)
        q_values = [self.get_Q(state, a) for a in actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(actions, q_values) if q == max_q]
        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, next_actions):
        max_next_q = max([self.get_Q(next_state, a) for a in next_actions]) if next_actions else 0
        current_q = self.get_Q(state, action)
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.Q[(state, action)] = new_q


def train(agent, episodes=15000):
    for episode in range(episodes):
        env = TicTacToe()
        state = tuple(env.board)

        while not env.done:
            actions = env.available_moves()
            action = agent.choose_action(state, actions)
            env.make_move(action, 'O')

            winner = env.check_winner()
            if winner == 'O':
                reward = 1
                env.done = True
            elif not env.available_moves():
                reward = 0
                env.done = True
            else:
                reward = 0

            next_state = tuple(env.board)
            next_actions = env.available_moves()
            agent.learn(state, action, reward, next_state, next_actions)
            state = next_state

    print("✅ Training complete.")
    print(f"Learned {len(agent.Q)} Q-values.\n")


def show_sample_Q(agent, num=10):
    print("🎯 Sample learned Q-values:")
    for i, ((state, action), q_value) in enumerate(list(agent.Q.items())[:num]):
        board_str = ''.join(state)
        print(f"{i+1:2d}. Action: {action}, Q: {q_value:.3f}, State: {board_str}")
    print()


def play_game(agent):
    print("Let's play Tic-Tac-Toe!")
    env = TicTacToe()

    while not env.done:
        env.display()
        # Human (X)
        try:
            move = int(input("Choose your move (0-8): "))
        except ValueError:
            continue
        if move not in env.available_moves():
            print("Invalid move, try again.")
            continue
        env.make_move(move, 'X')

        winner = env.check_winner()
        if winner or not env.available_moves():
            break

        # Agent (O)
        state = tuple(env.board)
        action = agent.choose_action(state, env.available_moves())
        env.make_move(action, 'O')

        winner = env.check_winner()
        if winner or not env.available_moves():
            break

    env.display()
    if winner == 'X':
        print("🎉 You win!")
    elif winner == 'O':
        print("🤖 Agent wins!")
    else:
        print("It's a draw!")


# === MAIN ===
if __name__ == "__main__":
    agent = QLearningAgent(alpha=0.5, gamma=0.9, epsilon=0.1)
    train(agent, episodes=10000)
    show_sample_Q(agent)
    play_game(agent)
