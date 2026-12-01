# test_drl.py - Premier test Deep RL
import torch
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("🔬 TEST ENVIRONNEMENT DRL")
print("="*50)

# 1. Test PyTorch
print(f"\n✅ PyTorch version: {torch.__version__}")
print(f"✅ CUDA disponible: {torch.cuda.is_available()}")

# 2. Création d'un petit réseau de neurones
class PetitReseau(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.couche1 = torch.nn.Linear(10, 64)
        self.couche2 = torch.nn.Linear(64, 32)
        self.couche3 = torch.nn.Linear(32, 3)
    
    def forward(self, x):
        x = torch.relu(self.couche1(x))
        x = torch.relu(self.couche2(x))
        return self.couche3(x)

reseau = PetitReseau()
print(f"\n✅ Réseau créé: {reseau}")

# 3. Test avec des données aléatoires
observation = torch.randn(1, 10)  # Simule 10 capteurs
action_scores = reseau(observation)
print(f"\n✅ Observation → Scores d'actions: {action_scores.detach().numpy()}")

# 4. Simulation simple d'un agent qui apprend
print("\n📈 Simulation d'apprentissage...")
recompenses = []
for episode in range(100):
    # Simulation d'un agent qui s'améliore
    recompense = -10 + episode * 0.5 + np.random.randn() * 5
    recompenses.append(max(0, recompense))

# 5. Graphique
plt.figure(figsize=(10, 5))
plt.plot(recompenses, label='Récompense par épisode', alpha=0.7)
plt.xlabel('Épisode')
plt.ylabel('Récompense')
plt.title('Simulation d\'apprentissage DRL')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('test_resultat.png')
plt.show()

print("\n✅ Graphique généré: test_resultat.png")
print("="*50)
print("🎉 FÉLICITATIONS! Tout fonctionne!")
print("="*50)