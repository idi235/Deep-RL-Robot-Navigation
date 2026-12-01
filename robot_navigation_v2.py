# ============================================
# robot_navigation_v2.py - VERSION CORRIGÉE
# Deep RL pour navigation robotique
# Mémoire de Master - Idriss Abdel-Aziz Idriss
# ============================================

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os

# ============================================
# CRÉER DOSSIER POUR RÉSULTATS
# ============================================
os.makedirs("results_v2", exist_ok=True)

# ============================================
# RÉSEAU DE NEURONES CORRIGÉ (SANS BatchNorm)
# ============================================
class ReseauProfond(nn.Module):
    """
    Architecture plus profonde pour meilleure capacité d'apprentissage
    SANS BatchNorm pour éviter les erreurs avec batch size=1
    """
    def __init__(self, etat_dim=13, action_dim=4):  # CORRIGÉ: 13 au lieu de 12
        super().__init__()
        self.couche1 = nn.Linear(etat_dim, 256)
        self.couche2 = nn.Linear(256, 256)
        self.couche3 = nn.Linear(256, 128)
        self.couche4 = nn.Linear(128, action_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = torch.relu(self.couche1(x))
        x = self.dropout(x)
        x = torch.relu(self.couche2(x))
        x = self.dropout(x)
        x = torch.relu(self.couche3(x))
        return self.couche4(x)

# ============================================
# ENVIRONNEMENT AMÉLIORÉ
# ============================================
class EnvironnementNavigation:
    """
    Simulation 2D avec obstacles et récompenses optimisées
    """
    def __init__(self):
        self.dim_etat = 13  # 10 lidar + dx + dy + distance = 13
        self.dim_action = 4
        
        # Obstacles (x, y, rayon)
        self.obstacles = [
            [3.0, 3.0, 0.5], [5.0, 6.0, 0.6], [7.0, 4.0, 0.5],
            [2.0, 2.0, 0.5], [8.0, 5.0, 0.8],
            [4.5, 7.5, 0.6], [6.5, 2.5, 0.4]
        ]
        
        # But à atteindre
        self.but = [9.0, 9.0]
        
        # Zone de départ
        self.zone_depart_x = [0, 3]
        self.zone_depart_y = [0, 3]
        
        # Statistiques
        self.pas_total = 0
        self.succès = 0
        
    def reset(self):
        """Position de départ aléatoire"""
        self.robot_x = np.random.uniform(self.zone_depart_x[0], self.zone_depart_x[1])
        self.robot_y = np.random.uniform(self.zone_depart_y[0], self.zone_depart_y[1])
        self.pas_episode = 0
        return self._get_etat()
    
    def _get_etat(self):
        """État avec lidar + position relative + distance"""
        # Distance au but
        dx = (self.but[0] - self.robot_x) / 10.0  # Normalisation
        dy = (self.but[1] - self.robot_y) / 10.0
        distance = np.sqrt(dx**2 + dy**2)
        
        # Simulation de 10 capteurs LiDAR
        lidar = []
        for angle in range(0, 360, 36):  # 10 angles
            rad = np.radians(angle)
            dist_min = 5.0  # Distance max
            
            # Vérifier les obstacles
            for obs in self.obstacles:
                dx_obs = obs[0] - self.robot_x
                dy_obs = obs[1] - self.robot_y
                dist_centre = np.sqrt(dx_obs**2 + dy_obs**2)
                angle_obs = np.arctan2(dy_obs, dx_obs)
                diff_angle = abs((angle_obs - rad + np.pi) % (2*np.pi) - np.pi)
                
                if diff_angle < 0.3:  # Dans le champ de vision
                    dist = max(0, dist_centre - obs[2])
                    if dist < dist_min:
                        dist_min = dist
            
            lidar.append(min(5.0, dist_min) / 5.0)  # Normalisation
        
        # État complet
        return np.concatenate([lidar, [dx, dy, distance]])
    
    def step(self, action):
        """Exécuter une action"""
        self.pas_episode += 1
        self.pas_total += 1
        
        # Sauvegarder ancienne distance
        ancienne_distance = np.sqrt((self.but[0]-self.robot_x)**2 + 
                                   (self.but[1]-self.robot_y)**2)
        
        # Action: 0=avancer, 1=gauche, 2=droite, 3=reculer
        vitesse = 0.25
        if action == 0:  # Avancer
            self.robot_y += vitesse
        elif action == 1:  # Gauche
            self.robot_x -= vitesse
        elif action == 2:  # Droite
            self.robot_x += vitesse
        elif action == 3:  # Reculer
            self.robot_y -= vitesse
        
        # Garder le robot dans la zone
        self.robot_x = np.clip(self.robot_x, 0, 10)
        self.robot_y = np.clip(self.robot_y, 0, 10)
        
        # Nouvelle distance
        nouvelle_distance = np.sqrt((self.but[0]-self.robot_x)**2 + 
                                   (self.but[1]-self.robot_y)**2)
        
        # RÉCOMPENSE
        recompense = 0.0
        
        # 1. Récompense pour se rapprocher du but
        delta_distance = ancienne_distance - nouvelle_distance
        recompense += delta_distance * 5.0
        
        # 2. Vérifier si le but est atteint
        but_atteint = nouvelle_distance < 0.8
        if but_atteint:
            recompense += 50.0
            self.succès += 1
            print(f"SUCCES ! (Total: {self.succès})")
        
        # 3. Vérifier les collisions
        collision = False
        for obs in self.obstacles:
            dist = np.sqrt((obs[0]-self.robot_x)**2 + (obs[1]-self.robot_y)**2)
            if dist < obs[2] + 0.5:  # Rayon + marge
                collision = True
                recompense -= 20.0
        
        # Condition de fin
        termine = but_atteint or collision or self.pas_episode >= 300
        
        return self._get_etat(), recompense, termine, {"succes": but_atteint, "collision": collision}

# ============================================
# AGENT DDQN AMÉLIORÉ
# ============================================
class AgentDDQN:
    """
    Agent avec meilleurs hyperparamètres
    """
    def __init__(self, etat_dim, action_dim):
        self.action_dim = action_dim
        
        # Réseaux
        self.reseau = ReseauProfond(etat_dim, action_dim)
        self.reseau_cible = ReseauProfond(etat_dim, action_dim)
        self._maj_reseau_cible(tau=1.0)  # Copie initiale
        
        # Optimiseur
        self.optimiseur = optim.Adam(self.reseau.parameters(), lr=0.0005)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimiseur, step_size=500, gamma=0.9)
        
        # Mémoire de replay
        self.memoire = deque(maxlen=50000)
        
        # Paramètres d'exploration
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.997
        
        # Paramètres d'apprentissage
        self.gamma = 0.995
        self.batch_size = 128
        self.tau = 0.005
        
        # Compteurs
        self.pas = 0
        
    def _maj_reseau_cible(self, tau=None):
        """Mise à jour du réseau cible"""
        if tau is None:
            tau = self.tau
            
        for param_cible, param in zip(self.reseau_cible.parameters(), 
                                      self.reseau.parameters()):
            param_cible.data.copy_(tau * param.data + (1 - tau) * param_cible.data)
    
    def choisir_action(self, etat, entrainement=True):
        """Politique epsilon-greedy"""
        if entrainement and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            etat_tensor = torch.FloatTensor(etat).unsqueeze(0)
            q_valeurs = self.reseau(etat_tensor)
            return torch.argmax(q_valeurs).item()
    
    def memoriser(self, etat, action, recompense, etat_suivant, termine):
        """Stocker l'expérience"""
        self.memoire.append((etat, action, recompense, etat_suivant, termine))
        self.pas += 1
    
    def apprendre(self):
        """Mise à jour avec Double DQN"""
        if len(self.memoire) < self.batch_size:
            return 0
        
        # Échantillonner un batch
        batch = random.sample(self.memoire, self.batch_size)
        etats, actions, recompenses, etats_suivants, termines = zip(*batch)
        
        # Convertir en tenseurs
        etats = torch.FloatTensor(np.array(etats))
        actions = torch.LongTensor(actions).unsqueeze(1)
        recompenses = torch.FloatTensor(recompenses).unsqueeze(1)
        etats_suivants = torch.FloatTensor(np.array(etats_suivants))
        termines = torch.FloatTensor(termines).unsqueeze(1)
        
        # Double DQN
        with torch.no_grad():
            actions_suivantes = torch.argmax(self.reseau(etats_suivants), dim=1, keepdim=True)
            q_suivant = self.reseau_cible(etats_suivants).gather(1, actions_suivantes)
            cible = recompenses + (1 - termines) * self.gamma * q_suivant
        
        # Q-values prédites
        q_predites = self.reseau(etats).gather(1, actions)
        
        # Calcul de la perte
        perte = nn.MSELoss()(q_predites, cible)
        
        # Rétropropagation
        self.optimiseur.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(self.reseau.parameters(), 1.0)
        self.optimiseur.step()
        self.scheduler.step()
        
        # Mise à jour douce du réseau cible
        self._maj_reseau_cible()
        
        # Décroissance de epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return perte.item()

# ============================================
# ENTRAÎNEMENT PRINCIPAL
# ============================================
print("="*70)
print("ENTRAINEMENT DRL AMELIORE - VERSION 2.0")
print("="*70)

# Paramètres
EPISODES = 2000
AFFICHAGE_INTERVAL = 50

# Initialisation
env = EnvironnementNavigation()
agent = AgentDDQN(env.dim_etat, env.dim_action)

# Historiques
recompenses_historique = []
epsilons_historique = []
succès_historique = []

print(f"\nConfiguration:")
print(f"   - Episodes: {EPISODES}")
print(f"   - Batch size: {agent.batch_size}")
print(f"   - Gamma: {agent.gamma}")
print(f"   - Epsilon initial: {agent.epsilon}")
print(f"   - Epsilon final: {agent.epsilon_min}")
print(f"   - Memoire: {len(agent.memoire)}/{agent.memoire.maxlen}")
print(f"\nDebut de l'entrainement...\n")

temps_debut = time.time()

for episode in range(EPISODES):
    etat = env.reset()
    recompense_totale = 0
    termine = False
    
    while not termine:
        # Choisir action
        action = agent.choisir_action(etat)
        
        # Exécuter
        etat_suivant, recompense, termine, info = env.step(action)
        
        # Mémoriser
        agent.memoriser(etat, action, recompense, etat_suivant, termine)
        
        # Apprendre
        agent.apprendre()
        
        etat = etat_suivant
        recompense_totale += recompense
    
    # Enregistrer
    recompenses_historique.append(recompense_totale)
    epsilons_historique.append(agent.epsilon)
    
    # Afficher progression
    if (episode + 1) % AFFICHAGE_INTERVAL == 0:
        moyenne_recente = np.mean(recompenses_historique[-AFFICHAGE_INTERVAL:])
        max_recent = np.max(recompenses_historique[-AFFICHAGE_INTERVAL:])
        temps_ecoule = time.time() - temps_debut
        
        print(f"Episode {episode+1:4d}/{EPISODES} | "
              f"Recompense: {moyenne_recente:7.2f} | "
              f"Max: {max_recent:7.2f} | "
              f"Epsilon: {agent.epsilon:.3f} | "
              f"Temps: {temps_ecoule/60:.1f}min")

# ============================================
# VISUALISATION DES RÉSULTATS
# ============================================
print("\n" + "="*70)
print("GENERATION DES GRAPHIQUES")
print("="*70)

plt.figure(figsize=(15, 10))

# Graphique 1: Courbe d'apprentissage
plt.subplot(2, 2, 1)
plt.plot(recompenses_historique, alpha=0.5, color='blue', linewidth=0.8, label='Recompenses')
moyenne_glissante = np.convolve(recompenses_historique, 
                                 np.ones(100)/100, mode='valid')
plt.plot(range(99, EPISODES), moyenne_glissante, 'r-', linewidth=2, label='Moyenne 100 ep.')
plt.axhline(y=0, color='green', linestyle='--', alpha=0.5, label='Seuil 0')
plt.xlabel('Episode')
plt.ylabel('Recompense totale')
plt.title('Courbe d\'apprentissage (version amelioree)')
plt.grid(True, alpha=0.3)
plt.legend()

# Graphique 2: Distribution des récompenses finales
plt.subplot(2, 2, 2)
plt.hist(recompenses_historique[-500:], bins=30, color='green', alpha=0.7, edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
plt.xlabel('Recompense')
plt.ylabel('Frequence')
plt.title('Distribution des recompenses (500 derniers episodes)')
plt.grid(True, alpha=0.3)

# Graphique 3: Évolution epsilon
plt.subplot(2, 2, 3)
plt.plot(epsilons_historique, color='orange', linewidth=2)
plt.xlabel('Episode')
plt.ylabel('Epsilon (exploration)')
plt.title('Evolution du taux d\'exploration')
plt.grid(True, alpha=0.3)

# Graphique 4: Boxplot comparaison début/fin
plt.subplot(2, 2, 4)
debut = recompenses_historique[:500]
fin = recompenses_historique[-500:]
plt.boxplot([debut, fin], labels=['Debut (1-500)', 'Fin (1500-2000)'])
plt.ylabel('Recompense')
plt.title('Comparaison debut vs fin')
plt.grid(True, alpha=0.3, axis='y')

plt.suptitle('Resultats ameliores - Deep RL pour Navigation Robotique', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('results_v2/courbes_apprentissage_v2.png', dpi=300)
plt.show()

# ============================================
# STATISTIQUES FINALES
# ============================================
print("\n" + "="*70)
print("STATISTIQUES FINALES")
print("="*70)

debut_moy = np.mean(recompenses_historique[:500]) if len(recompenses_historique) >= 500 else np.mean(recompenses_historique)
fin_moy = np.mean(recompenses_historique[-500:]) if len(recompenses_historique) >= 500 else np.mean(recompenses_historique)
amelioration = ((fin_moy - debut_moy) / abs(debut_moy)) * 100 if debut_moy != 0 else 0

print(f"""
RESULTATS DE L'ENTRAINEMENT AMELIORE:
----------------------------------------
Total episodes:          {EPISODES}
Temps d'entrainement:    {(time.time()-temps_debut)/60:.1f} minutes

Moyenne debut (1-500):   {debut_moy:.2f}
Moyenne fin (1500-2000): {fin_moy:.2f}
Amelioration:            {amelioration:.1f}%

Meilleure recompense:    {max(recompenses_historique):.2f}
Pire recompense:         {min(recompenses_historique):.2f}
Epsilon final:           {agent.epsilon:.3f}

Succes total:            {env.succès} episodes
Taux de succes final:    {(env.succès/EPISODES)*100:.1f}%
""")

# Sauvegarder les données
np.save('results_v2/recompenses.npy', recompenses_historique)
np.save('results_v2/epsilons.npy', epsilons_historique)

print("Donnees sauvegardees dans 'results_v2/'")
print("="*70)