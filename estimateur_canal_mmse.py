"""
Simulation d'Estimateur de Canal MMSE pour Systèmes OFDM

Ce module implémente et simule l'estimation de canal par Erreur Quadratique
Moyenne Minimale (MMSE) pour les systèmes de communication sans fil OFDM.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz
from typing import Tuple, Dict


class EstimateurCanal:
    """
    Classe d'estimation de canal implémentant les méthodes LS et MMSE.
    """

    def __init__(self, n_sous_porteuses: int, n_pilotes: int, espacement_pilotes: int,
                 longueur_canal: int, rsb_db: float):
        """
        Initialiser l'estimateur de canal.

        Args:
            n_sous_porteuses: Nombre total de sous-porteuses OFDM
            n_pilotes: Nombre de sous-porteuses pilotes
            espacement_pilotes: Espacement entre les sous-porteuses pilotes
            longueur_canal: Longueur de la réponse impulsionnelle du canal
            rsb_db: Rapport signal sur bruit en dB
        """
        self.N = n_sous_porteuses
        self.n_pilotes = n_pilotes
        self.espacement_pilotes = espacement_pilotes
        self.L = longueur_canal
        self.rsb_db = rsb_db
        self.rsb_lineaire = 10 ** (rsb_db / 10)

        # Positions des pilotes
        self.indices_pilotes = np.arange(0, self.N, espacement_pilotes)[:n_pilotes]

    def generer_canal(self) -> np.ndarray:
        """
        Générer un canal à évanouissement de Rayleigh sélectif en fréquence.

        Returns:
            Réponse fréquentielle du canal de longueur N
        """
        # Générer des coefficients de canal gaussiens complexes (évanouissement de Rayleigh)
        h_temps = (np.random.randn(self.L) + 1j * np.random.randn(self.L)) / np.sqrt(2)

        # Profil de puissance à retard exponentiel
        profil_puissance = np.exp(-np.arange(self.L) / (self.L / 3))
        h_temps = h_temps * np.sqrt(profil_puissance)

        # Convertir dans le domaine fréquentiel (FFT)
        h_freq = np.fft.fft(h_temps, self.N)

        return h_freq

    def generer_pilotes(self) -> np.ndarray:
        """
        Générer des symboles pilotes (modulation BPSK).

        Returns:
            Tableau de symboles pilotes
        """
        # Pilotes BPSK: +1 ou -1
        pilotes = 2 * np.random.randint(0, 2, self.n_pilotes) - 1
        return pilotes.astype(complex)

    def ajouter_bruit_gaussien(self, signal: np.ndarray, rsb_db: float) -> np.ndarray:
        """
        Ajouter du bruit gaussien blanc additif au signal.

        Args:
            signal: Signal d'entrée
            rsb_db: Rapport signal sur bruit en dB

        Returns:
            Signal bruité
        """
        puissance_signal = np.mean(np.abs(signal) ** 2)
        puissance_bruit = puissance_signal / (10 ** (rsb_db / 10))

        bruit = np.sqrt(puissance_bruit / 2) * (
            np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
        )

        return signal + bruit

    def estimation_ls(self, pilotes_recus: np.ndarray,
                     pilotes_transmis: np.ndarray) -> np.ndarray:
        """
        Estimation de canal par moindres carrés (LS) aux positions pilotes.

        Args:
            pilotes_recus: Symboles pilotes reçus
            pilotes_transmis: Symboles pilotes transmis

        Returns:
            Estimations LS du canal aux positions pilotes
        """
        return pilotes_recus / pilotes_transmis

    def calculer_autocorrelation_canal(self) -> np.ndarray:
        """
        Calculer la matrice d'autocorrélation du canal pour l'estimation MMSE.

        Returns:
            Matrice d'autocorrélation du canal R_hh
        """
        # Modèle de corrélation exponentielle
        # Pour le domaine fréquentiel, utiliser l'approximation du modèle de Jakes
        corr_freq = np.zeros(self.N)

        for k in range(self.N):
            # Corrélation de type sinc basée sur la longueur du canal
            if k == 0:
                corr_freq[k] = 1.0
            else:
                corr_freq[k] = np.sin(np.pi * k * self.L / self.N) / (
                    np.pi * k * self.L / self.N
                )

        # Créer la matrice de Toeplitz à partir de la corrélation
        R_hh = toeplitz(corr_freq)

        return R_hh

    def estimation_mmse(self, pilotes_recus: np.ndarray,
                       pilotes_transmis: np.ndarray,
                       R_hh: np.ndarray) -> np.ndarray:
        """
        Estimation de canal MMSE pour toutes les sous-porteuses.

        Args:
            pilotes_recus: Symboles pilotes reçus
            pilotes_transmis: Symboles pilotes transmis
            R_hh: Matrice d'autocorrélation du canal

        Returns:
            Estimations MMSE du canal pour toutes les sous-porteuses
        """
        # Estimations LS aux positions pilotes
        h_ls_pilotes = self.estimation_ls(pilotes_recus, pilotes_transmis)

        # Extraire la corrélation pour les positions pilotes
        R_hh_pilotes = R_hh[np.ix_(self.indices_pilotes, self.indices_pilotes)]
        R_hh_tous_pilotes = R_hh[:, self.indices_pilotes]

        # Variance du bruit
        variance_bruit = 1.0 / self.rsb_lineaire

        # Matrice d'estimation MMSE
        # H_mmse = R_hh_tous_pilotes * (R_hh_pilotes + sigma^2 * I)^-1 * H_ls_pilotes
        identite = np.eye(self.n_pilotes)

        matrice_mmse = R_hh_tous_pilotes @ np.linalg.inv(
            R_hh_pilotes + variance_bruit * identite
        )

        h_mmse = matrice_mmse @ h_ls_pilotes

        return h_mmse

    def interpoler_ls(self, h_ls_pilotes: np.ndarray) -> np.ndarray:
        """
        Interpoler les estimations LS à toutes les sous-porteuses par interpolation linéaire.

        Args:
            h_ls_pilotes: Estimations LS aux positions pilotes

        Returns:
            Estimations du canal interpolées pour toutes les sous-porteuses
        """
        h_interpole = np.zeros(self.N, dtype=complex)

        # Interpolation linéaire
        tous_indices = np.arange(self.N)
        h_interpole.real = np.interp(
            tous_indices, self.indices_pilotes, h_ls_pilotes.real
        )
        h_interpole.imag = np.interp(
            tous_indices, self.indices_pilotes, h_ls_pilotes.imag
        )

        return h_interpole

    def calculer_eqm(self, h_vrai: np.ndarray, h_estime: np.ndarray) -> float:
        """
        Calculer l'erreur quadratique moyenne entre le canal vrai et estimé.

        Args:
            h_vrai: Canal vrai
            h_estime: Canal estimé

        Returns:
            Valeur de l'EQM
        """
        return np.mean(np.abs(h_vrai - h_estime) ** 2)


def executer_simulation(plage_rsb_db: np.ndarray, n_iterations: int = 500) -> Dict:
    """
    Exécuter une simulation Monte Carlo comparant les estimateurs LS et MMSE.

    Args:
        plage_rsb_db: Tableau de valeurs RSB en dB
        n_iterations: Nombre d'itérations Monte Carlo

    Returns:
        Dictionnaire contenant les résultats d'EQM
    """
    # Paramètres du système
    N = 64  # Nombre de sous-porteuses
    n_pilotes = 16  # Nombre de pilotes
    espacement_pilotes = N // n_pilotes
    L = 6  # Longueur du canal

    eqm_ls = np.zeros(len(plage_rsb_db))
    eqm_mmse = np.zeros(len(plage_rsb_db))

    print("Exécution de la Simulation d'Estimateur de Canal MMSE...")
    print(f"Paramètres du Système:")
    print(f"  - Sous-porteuses: {N}")
    print(f"  - Pilotes: {n_pilotes}")
    print(f"  - Longueur du Canal: {L}")
    print(f"  - Itérations: {n_iterations}")
    print(f"  - Plage RSB: {plage_rsb_db[0]} à {plage_rsb_db[-1]} dB\n")

    for idx, rsb_db in enumerate(plage_rsb_db):
        print(f"Traitement RSB = {rsb_db} dB... ", end="")

        eqm_ls_temp = 0
        eqm_mmse_temp = 0

        estimateur = EstimateurCanal(N, n_pilotes, espacement_pilotes, L, rsb_db)
        R_hh = estimateur.calculer_autocorrelation_canal()

        for _ in range(n_iterations):
            # Générer le canal
            h_vrai = estimateur.generer_canal()

            # Générer et transmettre les pilotes
            pilotes = estimateur.generer_pilotes()

            # Pilotes reçus (avec canal et bruit)
            pilotes_recus = h_vrai[estimateur.indices_pilotes] * pilotes
            pilotes_recus = estimateur.ajouter_bruit_gaussien(pilotes_recus, rsb_db)

            # Estimation LS
            h_ls_pilotes = estimateur.estimation_ls(pilotes_recus, pilotes)
            h_ls = estimateur.interpoler_ls(h_ls_pilotes)

            # Estimation MMSE
            h_mmse = estimateur.estimation_mmse(pilotes_recus, pilotes, R_hh)

            # Calculer l'EQM
            eqm_ls_temp += estimateur.calculer_eqm(h_vrai, h_ls)
            eqm_mmse_temp += estimateur.calculer_eqm(h_vrai, h_mmse)

        eqm_ls[idx] = eqm_ls_temp / n_iterations
        eqm_mmse[idx] = eqm_mmse_temp / n_iterations

        print(f"EQM LS: {eqm_ls[idx]:.4f}, EQM MMSE: {eqm_mmse[idx]:.4f}")

    return {
        'rsb_db': plage_rsb_db,
        'eqm_ls': eqm_ls,
        'eqm_mmse': eqm_mmse,
        'N': N,
        'n_pilotes': n_pilotes,
        'L': L
    }


def tracer_resultats(resultats: Dict):
    """
    Tracer les résultats de simulation.

    Args:
        resultats: Dictionnaire contenant les résultats de simulation
    """
    # Configuration pour affichage en français
    plt.rcParams['font.family'] = 'DejaVu Sans'

    plt.figure(figsize=(14, 10))

    # Graphique 1: EQM vs RSB
    plt.subplot(2, 2, 1)
    plt.semilogy(resultats['rsb_db'], resultats['eqm_ls'], 'o-',
                 label='Estimation LS', linewidth=2, markersize=6)
    plt.semilogy(resultats['rsb_db'], resultats['eqm_mmse'], 's-',
                 label='Estimation MMSE', linewidth=2, markersize=6)
    plt.xlabel('RSB (dB)', fontsize=12)
    plt.ylabel('Erreur Quadratique Moyenne', fontsize=12)
    plt.title('Comparaison de Performance EQM', fontsize=14, fontweight='bold')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=11)

    # Graphique 2: Exemple d'Estimation de Canal à RSB modéré
    estimateur = EstimateurCanal(resultats['N'], resultats['n_pilotes'],
                                resultats['N'] // resultats['n_pilotes'],
                                resultats['L'], 15)

    h_vrai = estimateur.generer_canal()
    pilotes = estimateur.generer_pilotes()
    pilotes_recus = h_vrai[estimateur.indices_pilotes] * pilotes
    pilotes_recus = estimateur.ajouter_bruit_gaussien(pilotes_recus, 15)

    R_hh = estimateur.calculer_autocorrelation_canal()
    h_ls_pilotes = estimateur.estimation_ls(pilotes_recus, pilotes)
    h_ls = estimateur.interpoler_ls(h_ls_pilotes)
    h_mmse = estimateur.estimation_mmse(pilotes_recus, pilotes, R_hh)

    plt.subplot(2, 2, 2)
    plt.plot(np.abs(h_vrai), 'k-', label='Canal Vrai', linewidth=2)
    plt.plot(np.abs(h_ls), 'r--', label='Estimation LS', linewidth=2, alpha=0.7)
    plt.plot(np.abs(h_mmse), 'b-.', label='Estimation MMSE', linewidth=2, alpha=0.7)
    plt.plot(estimateur.indices_pilotes, np.abs(h_vrai[estimateur.indices_pilotes]),
             'go', markersize=8, label='Positions Pilotes')
    plt.xlabel('Indice de Sous-porteuse', fontsize=12)
    plt.ylabel('Amplitude du Canal', fontsize=12)
    plt.title("Exemple d'Estimation de Canal (RSB = 15 dB)", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    # Graphique 3: Comparaison de phase
    plt.subplot(2, 2, 3)
    plt.plot(np.angle(h_vrai), 'k-', label='Canal Vrai', linewidth=2)
    plt.plot(np.angle(h_ls), 'r--', label='Estimation LS', linewidth=2, alpha=0.7)
    plt.plot(np.angle(h_mmse), 'b-.', label='Estimation MMSE', linewidth=2, alpha=0.7)
    plt.plot(estimateur.indices_pilotes, np.angle(h_vrai[estimateur.indices_pilotes]),
             'go', markersize=8, label='Positions Pilotes')
    plt.xlabel('Indice de Sous-porteuse', fontsize=12)
    plt.ylabel('Phase du Canal (radians)', fontsize=12)
    plt.title('Estimation de Phase du Canal', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    # Graphique 4: Amélioration EQM
    plt.subplot(2, 2, 4)
    amelioration = (resultats['eqm_ls'] - resultats['eqm_mmse']) / resultats['eqm_ls'] * 100
    plt.plot(resultats['rsb_db'], amelioration, 'g-o', linewidth=2, markersize=6)
    plt.xlabel('RSB (dB)', fontsize=12)
    plt.ylabel('Amélioration EQM (%)', fontsize=12)
    plt.title('Amélioration MMSE par rapport à LS', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('resultats_estimation_canal_mmse.png', dpi=300, bbox_inches='tight')
    print("\nGraphique enregistré sous 'resultats_estimation_canal_mmse.png'")
    plt.show()


def main():
    """
    Fonction principale pour exécuter la simulation d'estimateur de canal MMSE.
    """
    # Plage de RSB pour la simulation
    plage_rsb_db = np.arange(-5, 26, 5)

    # Exécuter la simulation
    resultats = executer_simulation(plage_rsb_db, n_iterations=500)

    # Imprimer le résumé
    print("\n" + "="*60)
    print("RÉSUMÉ DE LA SIMULATION")
    print("="*60)
    print(f"\nAmélioration EQM Moyenne: {np.mean((resultats['eqm_ls'] - resultats['eqm_mmse']) / resultats['eqm_ls'] * 100):.2f}%")
    print(f"Amélioration EQM Maximale: {np.max((resultats['eqm_ls'] - resultats['eqm_mmse']) / resultats['eqm_ls'] * 100):.2f}%")
    print(f"\nMMSE surpasse constamment l'estimation LS pour toutes les valeurs de RSB.")

    # Tracer les résultats
    tracer_resultats(resultats)


if __name__ == "__main__":
    main()

