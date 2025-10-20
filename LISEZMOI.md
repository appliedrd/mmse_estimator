# Simulateur d'Estimateur de Canal MMSE

Ce projet implémente une simulation complète d'**estimation de canal par Erreur Quadratique Moyenne Minimale (MMSE)** pour les systèmes de communication sans fil OFDM.

## Aperçu

La simulation compare deux techniques d'estimation de canal :
- **LS (Moindres Carrés)** : Estimation simple mais sous-optimale
- **MMSE (Erreur Quadratique Moyenne Minimale)** : Estimation optimale utilisant les connaissances statistiques

## Fonctionnalités

✅ **Simulation de Système OFDM** avec paramètres configurables  
✅ **Canal à Évanouissement de Rayleigh** avec profil de puissance à retard exponentiel  
✅ **Estimation de Canal MMSE** utilisant la matrice d'autocorrélation  
✅ **Estimation de Canal LS** avec interpolation linéaire  
✅ **Simulation Monte Carlo** pour évaluation de performance  
✅ **Visualisation Complète** des résultats  

## Paramètres du Système

- **Sous-porteuses** : 64
- **Sous-porteuses Pilotes** : 16
- **Longueur du Canal** : 6 coefficients
- **Modulation** : BPSK pour les pilotes
- **Modèle de Canal** : Évanouissement de Rayleigh sélectif en fréquence
- **Plage RSB** : -5 dB à 25 dB

## Installation

1. Installer les dépendances :
```bash
pip install -r requirements.txt
```

Ou si vous utilisez l'environnement virtuel :
```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

Exécuter la simulation :
```bash
python estimateur_canal_mmse.py
```

Le script va :
1. Exécuter des simulations Monte Carlo pour différentes valeurs de RSB
2. Comparer les estimateurs LS et MMSE
3. Générer des graphiques complets montrant :
   - Performance EQM vs RSB
   - Exemple d'estimation de canal
   - Estimation de phase
   - Pourcentage d'amélioration de performance
4. Enregistrer les résultats sous `resultats_estimation_canal_mmse.png`

## Fonctionnement du MMSE

L'estimateur MMSE utilise l'approche du filtre de Wiener :

**H_MMSE = R_hh_tous_pilotes × (R_hh_pilotes + σ²I)^(-1) × H_LS_pilotes**

Où :
- `R_hh` : Matrice d'autocorrélation du canal
- `σ²` : Variance du bruit (1/RSB)
- `H_LS_pilotes` : Estimations LS aux positions pilotes

Avantages principaux :
- Exploite la structure de corrélation du canal
- Optimal au sens de l'erreur quadratique moyenne
- Meilleure performance surtout à faible RSB

## Résultats

La simulation démontre que :
- MMSE surpasse constamment l'estimation LS
- L'amélioration est plus significative à RSB faible à modéré
- MMSE fournit des estimations de canal plus lisses et précises
- Amélioration EQM typique : 30-70% selon le RSB

## Personnalisation

Vous pouvez modifier les paramètres dans la fonction `executer_simulation()` :
- `N` : Nombre de sous-porteuses
- `n_pilotes` : Nombre de symboles pilotes
- `L` : Longueur de la réponse impulsionnelle du canal
- `n_iterations` : Itérations Monte Carlo (plus élevé = plus précis)
- `plage_rsb_db` : Valeurs de RSB à tester

## Théorie

L'estimation de canal MMSE est largement utilisée dans :
- Systèmes 4G LTE
- Systèmes 5G NR
- WiFi (802.11a/g/n/ac/ax)
- WiMAX

Elle fournit le meilleur estimateur linéaire non biaisé lorsque les statistiques du canal sont connues.

## Fichiers

- `estimateur_canal_mmse.py` - Version française du simulateur
- `mmse_channel_estimator.py` - Version anglaise du simulateur
- `requirements.txt` - Dépendances Python
- `README.md` - Documentation en anglais
- `LISEZMOI.md` - Documentation en français (ce fichier)

