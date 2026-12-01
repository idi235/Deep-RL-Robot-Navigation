# Deep Reinforcement Learning for Robot Navigation

Implementation of Tabular Q-Learning and Deep Q-Network (DQN) for mobile robot navigation in a simulated 2D environment.

## 🎯 Project Overview
The goal is to train a mobile robot to reach a target while avoiding obstacles. The environment is a continuous 2D space with 7 circular obstacles.

## 📂 Repository Structure
- `robot_navigation_qlearning.py`: Tabular Q-Learning implementation
- `robot_navigation_v2.py`: Deep Q-Network (DQN) implementation
- `generer_trajectoire_ru.py`: Trajectory generation and visualization
- `test_drl.py`: Unit tests for the agents
- `resultats_apprentissage.png`: Learning curve
- `trajectoire_reussie.png`: Successful navigation path

## 🛠 Technologies
- Python 3
- NumPy, Matplotlib
- PyTorch (for DQN)

## 🚀 How to Run
```bash
pip install -r requirements.txt
python robot_navigation_qlearning.py
