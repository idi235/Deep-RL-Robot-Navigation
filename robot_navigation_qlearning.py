import numpy as np
import matplotlib.pyplot as plt
import random
import time
import os

os.makedirs("results_ql", exist_ok=True)

class Environnement:
    def __init__(self):
        self.but = [9.0, 9.0]
        self.obstacles = [[3,3,0.5], [5,6,0.6], [7,4,0.5], [2,2,0.5], [8,5,0.8], [4.5,7.5,0.6], [6.5,2.5,0.4]]
        self.zone_depart_x = [0, 3]
        self.zone_depart_y = [0, 3]
        self.succes = 0

    def reset(self):
        self.robot_x = np.random.uniform(self.zone_depart_x[0], self.zone_depart_x[1])
        self.robot_y = np.random.uniform(self.zone_depart_y[0], self.zone_depart_y[1])
        self.pas = 0
        return self._get_etat()

    def _get_etat(self):
        dx = self.but[0] - self.robot_x
        dy = self.but[1] - self.robot_y
        dist = np.sqrt(dx*dx + dy*dy)
        idx_dx = int(np.clip((dx + 5) / 1.0, 0, 9))
        idx_dy = int(np.clip((dy + 5) / 1.0, 0, 9))
        idx_dist = int(np.clip(dist / 1.0, 0, 9))
        return (idx_dx, idx_dy, idx_dist)

    def step(self, action):
        self.pas += 1
        ancienne_dist = np.sqrt((self.but[0]-self.robot_x)**2 + (self.but[1]-self.robot_y)**2)
        vitesse = 0.3
        if action == 0:   self.robot_y += vitesse
        elif action == 1: self.robot_x -= vitesse
        elif action == 2: self.robot_x += vitesse
        elif action == 3: self.robot_y -= vitesse

        self.robot_x = np.clip(self.robot_x, 0, 10)
        self.robot_y = np.clip(self.robot_y, 0, 10)
        nouvelle_dist = np.sqrt((self.but[0]-self.robot_x)**2 + (self.but[1]-self.robot_y)**2)

        recompense = (ancienne_dist - nouvelle_dist) * 10.0
        but_atteint = nouvelle_dist < 0.8
        if but_atteint:
            recompense += 100.0
            self.succes += 1

        collision = False
        for obs in self.obstacles:
            d = np.sqrt((obs[0]-self.robot_x)**2 + (obs[1]-self.robot_y)**2)
            if d < obs[2] + 0.4:
                collision = True
                recompense -= 30.0

        recompense += 0.5
        termine = but_atteint or collision or self.pas >= 300
        return self._get_etat(), recompense, termine

class QLearningAgent:
    def __init__(self, actions=4, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.998):
        self.q_table = {}
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choisir_action(self, state, entrainement=True):
        if entrainement and random.random() < self.epsilon:
            return random.randint(0, self.actions-1)
        q_vals = [self.get_q(state, a) for a in range(self.actions)]
        return np.argmax(q_vals)

    def apprendre(self, state, action, reward, next_state, done):
        old_q = self.get_q(state, action)
        max_next_q = max([self.get_q(next_state, a) for a in range(self.actions)]) if not done else 0
        new_q = old_q + self.alpha * (reward + self.gamma * max_next_q - old_q)
        self.q_table[(state, action)] = new_q
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# Entraînement
EPISODES = 2000
env = Environnement()
agent = QLearningAgent()
recompenses = []

print("Начало обучения Q-learning...")
start = time.time()

for ep in range(EPISODES):
    state = env.reset()
    total_reward = 0
    done = False
    while not done:
        action = agent.choisir_action(state)
        next_state, reward, done = env.step(action)
        agent.apprendre(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
    recompenses.append(total_reward)
    if (ep+1) % 100 == 0:
        avg = np.mean(recompenses[-100:])
        print(f"Эпизод {ep+1:4d}/{EPISODES} | Средняя награда: {avg:7.2f} | epsilon: {agent.epsilon:.3f} | Успехов: {env.succes}")

print(f"\nВремя: {(time.time()-start)/60:.1f} мин")
print(f"Итоговые успехи: {env.succes}/{EPISODES} = {env.succes/EPISODES*100:.1f}%")

# Graphique
plt.figure(figsize=(10,5))
plt.plot(recompenses, alpha=0.6, label='Награда за эпизод')
moyenne = np.convolve(recompenses, np.ones(100)/100, mode='valid')
plt.plot(range(99, EPISODES), moyenne, 'r-', linewidth=2, label='Скользящее среднее (100)')
plt.xlabel("Эпизод")
plt.ylabel("Награда")
plt.title("Обучение Q-learning для навигации робота (2D)")
plt.legend()
plt.grid(True)
plt.savefig("results_ql/график_обучения.png", dpi=200)
plt.show()