"""Every constant of the paper model in one place.

Values follow the 0801_V2 configuration of the first-place ROGII solution plus the
paper's two changes: the multiscale slope loss (teacher) and distillation (student).
"""

# ---- Data split -----------------------------------------------------------------------
TRAIN_FRAC = 0.8                 # first 80% of the sorted well ids train, the rest validate

# ---- Window and grid --------------------------------------------------------------------
PREFIX_LEN = 1024                # known rows kept before the anchor
TARGET_LEN = 10_000              # predicted rows after the anchor
RAW_LEN = PREFIX_LEN + TARGET_LEN
BLOCK = 32                       # rows per block (one image column)
NUM_BLOCKS = 345                 # ceil(11024 / 32)
TW_WINDOW = 100.0                # candidate depths span anchor TVT +/- 100 ft ...
TW_LEN = 400                     # ... in 400 steps of 0.5 ft

# ---- Normalisation constants (inherited from 0801_V2) ------------------------------------
TARGET_MEAN, TARGET_STD = 1.591691, 15.853182          # TVT - TVT0, ft
GEO_DIFF_MEAN, GEO_DIFF_STD = 0.005535, 0.037389       # d(TVT+Z) per row
GR_MEAN, GR_STD = 87.43, 21.09                         # horizontal-well GR
TW_GR_MEAN, TW_GR_STD = 78.62, 28.81                   # typewell GR
SEEN_TVT_MEAN, SEEN_TVT_STD = -18.08, 48.21            # known TVT relative to the anchor
TVT_REL_STD = 57.73                                    # candidate depth scale
TVT_DIFF_CLIP = 100.0
GR_DIFF_STD = 21.09                                    # GR mismatch scale
GR_PENALTY_CLIP = 25.0
FEATURE_CLIP = 8.0
GR_QUADRATIC_STATS = {                                 # (mean, std) after GR scaling
    "gr_quadratic_a": (0.000585828, 0.38249254),
    "gr_quadratic_b": (0.001914565, 0.338615701),
    "gr_quadratic_c": (-0.006968186, 1.025529919),
    "gr_quadratic_rmse": (0.212819023, 0.131140903),
}

CHANNELS = (
    "tw_gr", "gr", "gr_abs_diff", "gr_isnan_rate", "gr_std", "gr_first_last_delta",
    "gr_slope", "gr_quadratic_a", "gr_quadratic_b", "gr_quadratic_c", "gr_quadratic_rmse",
    "tw_gr_is_nan", "tw_tvt_rel", "seen_tvt_rel", "tw_seen_tvt_abs_diff", "geo_tvt_diff",
)
NUM_CHANNELS = len(CHANNELS)

# ---- Typewell calibration ----------------------------------------------------------------
CALIBRATION_WINDOW = 100.0       # ft around the anchor TVT
CALIBRATION_BLEND = 0.7          # weight of the pseudo-typewell built from the known prefix

# ---- Geological prior (anisotropic IDW weighted least squares) ---------------------------
GEO = dict(
    neighbor_wells=12, point_neighbors=112, idw_power=2.0,
    anisotropy_angle_deg=50.0, anisotropy_ratio=1.3,
    train_bin_size=64, query_bin_size=32, prefix_bin_size=32, prefix_support_rows=512,
    filter_ds_thr=0.15, wls_ridge_frac=0.01, wls_min_eig_ratio=0.05, wls_max_grad=0.25,
    wls_robust_scale=0.1, wls_robust_iters=1, distance_eps=1e-6,
)

# ---- Synthetic wells and augmentation ----------------------------------------------------
SYNTH_PROB = 0.85                # z-shift path generator
JUMP_THR = 0.15                  # TVT jumps >= this are faults and are kept
SEGMENT_LENGTHS = (1024, 2048, 4096)
SEGMENT_WEIGHTS = (0.45, 0.40, 0.15)
SEGMENT_JOIN = 16
FAULT_PROB, FAULT_MAX, FAULT_SCALE = 0.05, 3, 1.75
SHIFT_RANGE = 40.0               # uniform vertical shift of the whole well, ft
GR_NOISE = dict(tvt_std=0.95, windows=(1536, 256, 2), weights=(0.68, 0.20, 0.12),
                std_ranges=((5.6, 8.4), (8.4, 12.2), (12.2, 17.5)),
                std_weights=(0.24, 0.51, 0.25), offset_std=2.0, clip=36.0)
AUG = dict(
    typewell_jitter=dict(p=0.2, gain_std=0.04, gain_clip=(0.9, 1.1), offset_std=2.0,
                         drift_std=1.5, drift_window_ft=(15.0, 30.0, 60.0),
                         smooth_p=0.1, smooth_windows=(5, 11, 21), smooth_blend=(0.1, 0.35)),
    reverse=dict(p=0.25, head_tvt_bound=10, head_rows=256),
    gr_transform=dict(p=0.6, a_std=0.05, b_std=2.0, smooth_p=0.1, sharpen_p=0.1,
                      window=5, sharpen_alpha=(0.0, 0.3)),
    typewell_drift=dict(p=0.3, std=1.0),
    stretch=dict(p=0.4, ratio=(0.7, 1.3)),
    tail_cut=dict(p=0.2, max_ratio=0.5),
    channel_mask=dict(p=0.7, channel_p=0.1),
    seq_mask=dict(p=0.1, max_ratio=0.3),
)

# ---- Network -------------------------------------------------------------------------------
EMB_DIM = 32
STEM_STRIDE = (2, 4)
ENCODER_BN_EPS = 1e-4
ENCODER_BN_MOMENTUM = 0.1
TEACHER_ENCODER = "convnext_small.in12k_ft_in1k_384"
STUDENT_ENCODER = "fastvit_sa12.apple_dist_in1k"

# ---- Losses ---------------------------------------------------------------------------------
TARGET_SIGMA = 1.25              # ft, width of the Gaussian target over candidate depths
HUBER_DELTA = 1.0
W_ALIGN, W_REG, W_GR = 4 / 60, 1 / 60, 1 / 60
W_SLOPE = 5 / 60                 # teacher only; the student has no direct slope loss
SLOPE_WINDOWS = (16, 64, 128)
KD_WEIGHT, KD_TEMPERATURE = 1.0, 2.0

# ---- Optimisation -----------------------------------------------------------------------------
EPOCHS = 150
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR, MIN_LR, WEIGHT_DECAY = 2e-4, 5e-7, 0.02
GRAD_CLIP = 10.0
EMA_DECAY = 0.99
EVAL_EVERY = 5                   # validate at epoch 1, every 5 epochs and the last epoch
LATE_FROM = 100                  # late-average RMSE: mean over epochs >= 100

# ---- Post-processing ----------------------------------------------------------------------------
SG_WINDOW, SG_ORDER, SG_BLEND = 577, 1, 0.7261960515627183
