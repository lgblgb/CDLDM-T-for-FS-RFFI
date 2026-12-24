"""ORACLE settings for the revised manuscript protocol."""
SOURCE = ('3123D7B','3123D7D','3123D7E','3123D52','3123D54','3123D58','3123D64','3123D65','3123D70','3123D76')
TARGET = ('3123D78','3123D79','3123D80','3123D89','3123EFE','3124E4A')
DEVICES = {'P1': (SOURCE, TARGET), 'P2': (SOURCE[6:]+TARGET, SOURCE[:6])}
DISTANCE_FT = 62
IQ_LEN = 1024
SOURCE_SPLIT = (1, 0, 2000)  # run, start, stop (exclusive)
TARGET_SPLITS = {'pool': (1,0,1000), 'val': (1,2000,2100), 'test': (2,0,1000)}
SHOTS = (5, 10, 15, 20, 25, 30)
RANDOM_SEEDS = (42, 123, 456, 789, 1024, 2048, 3072, 4096, 5120, 6144)
RUNS = len(RANDOM_SEEDS)
SEEDS = {k: RANDOM_SEEDS for k in SHOTS}
PCA_DIM = 10
CLASSIFIER = {'lr': 1e-4, 'source_batch': 256, 'target_batch': 16,
              'source_epochs': 100, 'target_epochs': 100, 'dropout': 0.5,
              'optimizer': 'Adam', 'loss': 'cross_entropy'}
GENERATOR = {'ae_epochs': 80, 'diffusion_epochs': 600, 'timesteps': 100,
             'generated_per_class': 100, 'lambda': 0.1, 'tau': 0.1,
             'dispersive_layers': (0,1,2), 'latent_dim':64, 'batch_size':256,
             'lr':1e-4, 'ae_lr':1e-3, 'beta_start':1e-4, 'beta_end':0.02}

