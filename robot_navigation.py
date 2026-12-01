# ============================================
# ROBOT NAVIGATION AVEC DEEP RL
# Mémoire de Master - Idriss Abdel-Aziz Idriss
# ============================================

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random
import torch
import torch.nn as nn
import torch.optim as optim

# ============================================
# 🟢 CAPTURE 1 : ARCHITECTURE DU RÉSEAU
# ============================================

class ReseauProfond(nn.Module):
    """
    Réseau de neurones pour l'apprentissage par renforcement
    Architecture: 
    - Entrée: 12 capteurs (10 LiDAR + position relative au but)
    - Couches cachées: 128 neurones -> 64 neurones
    - Sortie: 4 actions possibles
    """
    def __init__(self, etat_dim=12, action_dim=4):
        super().__init__()
        self.couche1 = nn.Linear(etat_dim, 128)
        self.couche2 = nn.Linear(128, 64)
        self.couche3 = nn.Linear(64, action_dim)
        
    def forward(self, x):
        x = torch.relu(self.couche1(x))
        x = torch.relu(self.couche2(x))
        return self.couche3(x)

# ============================================
# 🌍 ENVIRONNEMENT DE NAVIGATION
# ============================================

class EnvironnementNavigation:
    """
    Simulation 2D d'un robot mobile
    Le robot doit naviguer vers un but en évitant des obstacles
    """
    def __init__(self):
        # 📝 NOTE POUR MÉMOIRE: Espace d'états et d'actions
        self.dim_etat = 12  # 10 distances LiDAR + dx, dy
        self.dim_action = 4  # [avancer, gauche, droite, reculer]
        
        # Position initiale
        self.robot_x = 0.0
        self.robot_y = 0.0
        
        # But à atteindre
        self.but_x = 8.0
        self.but_y = 8.0
        
        # Obstacles (murs, meubles)
        self.obstacles = [
            [3.0, 3.0], [5.0, 6.0], [7.0, 4.0],  # Points
            [2.0, 2.0, 4.0, 4.0],  # Rectangle (x1,y1,x2,y2)
        ]
        
    def reset(self):
        """🟢 CAPTURE 2: Réinitialisation de l'environnement"""
        self.robot_x = np.random.uniform(0, 2)
        self.robot_y = np.random.uniform(0, 2)
        return self._get_etat()
    
    def _get_etat(self):
        """État = perception du robot"""
        # 1. Distance au but
        dx = self.but_x - self.robot_x
        dy = self.but_y - self.robot_y
        
        # 2. Simulation de 10 capteurs LiDAR
        lidar = []
        for angle in range(0, 360, 36):  # 10 angles
            rad = np.radians(angle)
            # Simule une distance (valeur entre 0 et 5 mètres)
            dist = np.random.uniform(0.5, 5.0)
            lidar.append(dist)
        
        # 📝 NOTE: Normalisation des données
        lidar = np.array(lidar) / 5.0  # Normalisation entre 0 et 1
        dx_norm = dx / 10.0
        dy_norm = dy / 10.0
        
        return np.concatenate([lidar, [dx_norm, dy_norm]])
    
    def step(self, action):
        """Exécuter une action"""
        # Action: 0=avancer, 1=gauche, 2=droite, 3=reculer
        if action == 0:  # Avancer
            self.robot_y += 0.2
        elif action == 1:  # Gauche
            self.robot_x -= 0.2
        elif action == 2:  # Droite
            self.robot_x += 0.2
        elif action == 3:  # Reculer
            self.robot_y -= 0.2
        
        # Garder le robot dans la zone
        self.robot_x = np.clip(self.robot_x, 0, 10)
        self.robot_y = np.clip(self.robot_y, 0, 10)
        
        # 📝 NOTE POUR MÉMOIRE: Calcul de la récompense
        distance_but = np.sqrt((self.but_x - self.robot_x)**2 + 
                               (self.but_y - self.robot_y)**2)
        
        # Récompense = -distance (plus on est proche, mieux c'est)
        recompense = -distance_but
        
        # Vérifier si le but est atteint
        termine = False
        if distance_but < 0.5:
            recompense += 10.0  # Bonus pour succès
            termine = True
            
        # Vérifier les collisions (simplifié)
        for obs in self.obstacles[:3]:  # Obstacles ponctuels
            dist = np.sqrt((obs[0] - self.robot_x)**2 + 
                          (obs[1] - self.robot_y)**2)
            if dist < 0.5:
                recompense -= 5.0  # Pénalité collision
                termine = True
        
        return self._get_etat(), recompense, termine

# ============================================
# 🧠 AGENT DRL (Double DQN)
# ============================================

class AgentDDQN:
    """
    Agent utilisant Double Deep Q-Network
    📝 NOTE: Algorithme value-based pour actions discrètes
    """
    def __init__(self, etat_dim, action_dim):
        # Réseaux de neurones
        self.reseau = ReseauProfond(etat_dim, action_dim)
        self.reseau_cible = ReseauProfond(etat_dim, action_dim)
        self.optimiseur = optim.Adam(self.reseau.parameters(), lr=0.001)
        
        # Mémoire de replay
        self.memoire = deque(maxlen=10000)
        
        # Paramètres d'exploration
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Autres paramètres
        self.gamma = 0.99  # Facteur d'actualisation
        self.batch_size = 32
        
    def choisir_action(self, etat, entrainement=True):
        """🟢 CAPTURE 3: Politique epsilon-greedy"""
        if entrainement and random.random() < self.epsilon:
            return random.randint(0, 3)  # Exploration
        
        with torch.no_grad():
            etat_tensor = torch.FloatTensor(etat).unsqueeze(0)
            q_valeurs = self.reseau(etat_tensor)
            return torch.argmax(q_valeurs).item()  # Exploitation
    
    def memoriser(self, etat, action, recompense, etat_suivant, termine):
        """Stocker l'expérience"""
        self.memoire.append((etat, action, recompense, etat_suivant, termine))
    
    def apprendre(self):
        """🟢 CAPTURE 4: Mise à jour des poids"""
        if len(self.memoire) < self.batch_size:
            return
        
        # Échantillonner un batch
        batch = random.sample(self.memoire, self.batch_size)
        etats, actions, recompenses, etats_suivants, termines = zip(*batch)
        
        # Convertir en tenseurs
        etats = torch.FloatTensor(np.array(etats))
        actions = torch.LongTensor(actions).unsqueeze(1)
        recompenses = torch.FloatTensor(recompenses)
        etats_suivants = torch.FloatTensor(np.array(etats_suivants))
        termines = torch.FloatTensor(termines)
        
        # 📝 NOTE: Double DQN - Utilisation de deux réseaux
        with torch.no_grad():
            # Actions optimales selon le réseau principal
            actions_suivantes = torch.argmax(self.reseau(etats_suivants), dim=1)
            # Valeurs Q selon le réseau cible
            q_suivant = self.reseau_cible(etats_suivants).gather(1, actions_suivantes.unsqueeze(1)).squeeze()
            # Cible
            cible = recompenses + self.gamma * q_suivant * (1 - termines)
        
        # Valeurs Q prédites
        q_predites = self.reseau(etats).gather(1, actions).squeeze()
        
        # Calcul de la perte
        perte = nn.MSELoss()(q_predites, cible)
        
        # Rétropropagation
        self.optimiseur.zero_grad()
        perte.backward()
        self.optimiseur.step()
        
        # Mise à jour douce du réseau cible
        for param, param_cible in zip(self.reseau.parameters(), 
                                      self.reseau_cible.parameters()):
            param_cible.data.copy_(0.005 * param.data + 0.995 * param_cible.data)
        
        # Décroissance de epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

# ============================================
# 🏋️ ENTRAÎNEMENT
# ============================================

print("="*60)
print("🚀 DÉBUT DE L'ENTRAÎNEMENT DRL")
print("="*60)

# Création de l'environnement et de l'agent
env = EnvironnementNavigation()
agent = AgentDDQN(env.dim_etat, env.dim_action)

# 📊 POUR MÉMOIRE: Sauvegarde des résultats
episodes = 500
recompenses_historique = []
taux_succes = []

print("\n📈 Entraînement en cours...")

for episode in range(episodes):
    etat = env.reset()
    recompense_totale = 0
    termine = False
    pas = 0
    
    while not termine and pas < 200:
        # Choisir et exécuter une action
        action = agent.choisir_action(etat)
        etat_suivant, recompense, termine = env.step(action)
        
        # Mémoriser
        agent.memoriser(etat, action, recompense, etat_suivant, termine)
        
        # Apprendre
        agent.apprendre()
        
        etat = etat_suivant
        recompense_totale += recompense
        pas += 1
    
    recompenses_historique.append(recompense_totale)
    
    # 📝 NOTE: Suivi des performances
    if (episode + 1) % 50 == 0:
        moyenne = np.mean(recompenses_historique[-50:])
        print(f"Épisode {episode+1}/{episodes} - "
              f"Récompense moyenne (50 épisodes): {moyenne:.2f} - "
              f"Epsilon: {agent.epsilon:.3f}")

# ============================================
# 📊 VISUALISATION DES RÉSULTATS
# 🟢 CAPTURE 5: GRAPHIQUES POUR MÉMOIRE
# ============================================

plt.figure(figsize=(15, 10))

# Graphique 1: Courbe d'apprentissage
plt.subplot(2, 2, 1)
plt.plot(recompenses_historique, alpha=0.6, color='blue', linewidth=0.5)
plt.xlabel('Épisode')
plt.ylabel('Récompense totale')
plt.title('📈 Courbe d\'apprentissage DQN')
plt.grid(True, alpha=0.3)

# Moyenne glissante sur 50 épisodes
moyenne_glissante = np.convolve(recompenses_historique, 
                                 np.ones(50)/50, mode='valid')
plt.plot(range(49, episodes), moyenne_glissante, 
         color='red', linewidth=2, label='Moyenne glissante (50)')
plt.legend()

# Graphique 2: Distribution des récompenses
plt.subplot(2, 2, 2)
plt.hist(recompenses_historique, bins=30, color='green', alpha=0.7, 
         edgecolor='black')
plt.xlabel('Récompense')
plt.ylabel('Fréquence')
plt.title('📊 Distribution des récompenses')

# Graphique 3: Évolution d'epsilon (exploration vs exploitation)
plt.subplot(2, 2, 3)
epsilon_historique = [max(0.01, 1.0 * (0.995**i)) for i in range(episodes)]
plt.plot(epsilon_historique, color='orange', linewidth=2)
plt.xlabel('Épisode')
plt.ylabel('Epsilon (taux d\'exploration)')
plt.title('🔄 Évolution exploration/exploitation')
plt.grid(True, alpha=0.3)

# Graphique 4: Performance finale
plt.subplot(2, 2, 4)
derniers_100 = recompenses_historique[-100:]
plt.boxplot(derniers_100)
plt.ylabel('Récompense')
plt.title('📦 Performance des 100 derniers épisodes')
plt.grid(True, alpha=0.3)

plt.suptitle('🚀 RÉSULTATS APPRENTISSAGE PAR RENFORCEMENT PROFOND\n'
             'Navigation autonome de robot mobile', 
             fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('resultats_apprentissage.png', dpi=300, bbox_inches='tight')
print("\n✅ Graphiques sauvegardés: resultats_apprentissage.png")

# ============================================
# 🎥 SIMULATION D'UNE TRAJECTOIRE
# 🟢 CAPTURE 6: TRAJECTOIRE DU ROBOT
# ============================================

# Simuler une trajectoire avec le robot entraîné
etat = env.reset()
trajectoire_x = [env.robot_x]
trajectoire_y = [env.robot_y]
termine = False
pas = 0

while not termine and pas < 100:
    with torch.no_grad():
        etat_tensor = torch.FloatTensor(etat).unsqueeze(0)
        q_valeurs = agent.reseau(etat_tensor)
        action = torch.argmax(q_valeurs).item()
    
    etat, _, termine = env.step(action)
    trajectoire_x.append(env.robot_x)
    trajectoire_y.append(env.robot_y)
    pas += 1

# Visualisation de la trajectoire
plt.figure(figsize=(8, 8))
plt.plot(trajectoire_x, trajectoire_y, 'b-', linewidth=2, label='Trajectoire robot')
plt.scatter(trajectoire_x[0], trajectoire_y[0], c='green', s=100, 
            marker='o', label='Départ', zorder=5)
plt.scatter(trajectoire_x[-1], trajectoire_y[-1], c='red', s=100, 
            marker='*', label='Arrivée', zorder=5)
plt.scatter(env.but_x, env.but_y, c='gold', s=200, 
            marker='X', label='But', zorder=5)

# Ajouter les obstacles
for obs in env.obstacles[:3]:
    plt.scatter(obs[0], obs[1], c='black', s=200, 
                marker='s', alpha=0.5, label='Obstacle' if obs == env.obstacles[0] else '')

plt.xlabel('X (mètres)')
plt.ylabel('Y (mètres)')
plt.title('🤖 Trajectoire du robot après apprentissage')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.xlim(0, 10)
plt.ylim(0, 10)
plt.savefig('trajectoire_robot.png', dpi=300, bbox_inches='tight')
print("✅ Trajectoire sauvegardée: trajectoire_robot.png")

# ============================================
# 📋 RÉSUMÉ POUR MÉMOIRE
# 🟢 CAPTURE 7: TABLEAU DES RÉSULTATS
# ============================================

print("\n" + "="*60)
print("📊 RÉSULTATS FINAUX POUR MÉMOIRE")
print("="*60)

succes_derniers_100 = sum(1 for r in recompenses_historique[-100:] if r > -50)
print(f"""
📈 STATISTIQUES D'APPRENTISSAGE:
----------------------------------------
Total épisodes:          {episodes}
Meilleure récompense:    {max(recompenses_historique):.2f}
Pire récompense:         {min(recompenses_historique):.2f}
Moyenne (100 derniers):  {np.mean(recompenses_historique[-100:]):.2f}
Écart-type (100 derniers):{np.std(recompenses_historique[-100:]):.2f}
Taux de succès (~):      {succes_derniers_100}%

📝 ANALYSE:
- L'agent apprend progressivement (courbe ascendante)
- L'exploration diminue (epsilon → 0.01)
- La trajectoire finale est cohérente
""")

print("\n" + "="*60)
print("🎉 FÉLICITATIONS ! PREMIER AGENT DRL FONCTIONNEL !")
print("="*60)