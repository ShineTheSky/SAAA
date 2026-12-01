"""Default experiment configuration aligned with the SAAA paper (Section VI-A)."""

# =============================================================================
# Core Federated Learning Settings
# =============================================================================
N_CLIENTS = 100          # Total number of clients n
P_FRACs = [              # Malicious client ratio m/n (paper evaluates 0.1, 0.2, 0.4)
    # 0.1,
    0.2,
    # 0.4,
]
N_ROUNDS = 50            # Number of communication rounds T
LEARNING_RATE = 0.01     # Base learning rate (local Adam optimizer uses lr * 0.1 = 0.001)

# Data heterogeneity parameter lambda (Dirichlet concentration):
#   1.0 = IID; 0.9 = mild Non-IID; 0.5 = moderate Non-IID; 0.1 = severe Non-IID
NON_IID_ALPHAs = [
    1.0,
    0.9,
    0.5,
    0.1,
]

# =============================================================================
# Datasets
# Supported: 'mnist', 'fmnist', 'cifar10'
# =============================================================================
DataSet_Names = [
    # 'mnist',
    # 'fmnist',
    'cifar10',
]

# =============================================================================
# Attacks
# Supported: 'none', 'labelflip', 'lie', 'sine',
#            'SAAA' (IC: incomplete knowledge), 'SAAA_FC' (FC: full knowledge)
# =============================================================================
ATTACK_METHODS = [
    # 'none',
    # 'labelflip',
    # 'lie',
    # 'sine',
    'SAAA',
    # 'SAAA_FC',
]

# =============================================================================
# Attack Hyperparameters
# =============================================================================
ATTACK_PARAMS = {
    # Baseline attacks
    'labelflip': {2: 6, 3: 6, 4: 6, 5: 6, 7: 6, 8: 6, 9: 6, 0: 6},
    'magnitude_factor_Max': 1,    # MinMax scaling factor
    'magnitude_factor_Sum': 1,    # MinSum scaling factor
    'z_max': 1.5,                 # LIE perturbation factor z^max
    'perturbation_style': 'auto',
    'alpha': 2,                   # Sine target cosine parameter
    'gamma_n': 100,               # Sine maximum norm multiplier
    'noise_sin_std': 0.01,        # Sine small Gaussian perturbation std

    # SAAA(IC) attacker reference dataset D_c (Appendix A sensitivity defaults)
    'saaa_overlap_ratio': 0.6,    # Overlap ratio gamma with server root dataset D_s (0.0~1.0)
    'saaa_quantity': 100,         # Number of samples |D_c| in attacker reference set
    'saaa_alpha': 1.0,            # Distribution concentration lambda_ref of D_c (1.0=IID)

    # SAAA subspace rotation parameters (Tables IV-VI defaults)
    'saaa_sigmoid_scale': 10,     # Sigmoid steepness alpha (default: 10)
    'saaa_sigmoid_shift': 0,      # Sigmoid shift beta (default: 0)
    'saaa_jitter_delta': 'pi/20', # Angular jitter range delta (expression, e.g. 'pi/20', '0')
}

# =============================================================================
# Aggregation Defenses (11 total: 8 main-paper + 3 Appendix B)
# Supported:
#   Main paper (Tables II-III):
#     'fedavg' (FA), 'multikrum' (MK), 'fltrust' (FT), 'DnC' (DNC),
#     'Romoa' (RM), 'shieldfl' (SFL), 'trimmed-mean' (TM), 'fltc' (FLTC)
#   Appendix B (Adaptive / Advanced Defenses):
#     'flame' (FLAME), 'freqfed' (FreqFed), 'mesas' (MESAS)
# =============================================================================
defense_methods = [
    'fedavg',
    'multikrum',
    'fltrust',
    'DnC',
    'Romoa',
    'shieldfl',
    'trimmed-mean',
    'fltc',
    # 'flame',
    # 'freqfed',
    # 'mesas',
]

# =============================================================================
# SAAA(IC) Reference-Dataset Grid Sweep (used when 'SAAA' is in ATTACK_METHODS)
# Default runs a single reference set setting (gamma=0.6, |D_c|=100, lambda_ref=1.0).
# For Appendix A ablations, expand to e.g.:
#   SAAA_OVERLAP_RATIOS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
#   SAAA_QUANTITIES     = [100, 200]
#   SAAA_ALPHAS         = [1.0, 0.9, 0.5, 0.1]
# =============================================================================
SAAA_OVERLAP_RATIOS = [0.6]
SAAA_QUANTITIES = [100]
SAAA_ALPHAS = [1.0]
