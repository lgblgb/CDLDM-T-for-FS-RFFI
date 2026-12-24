# CDLDM-T-FS-RFFI

Python implementation of the revised manuscript’s CDLDM and CDLDM-T methods for few-shot radio-frequency fingerprint identification. This release provides a runnable **ORACLE** example, not an ADS-B data loader. The model, loss, and metric modules can be reused when adding an ADS-B data adapter.

## Setup

Use Python 3.10+ and install the dependencies from the repository root:

```sh
python -m pip install -r requirements.txt
```

The examples use CPU unless `--device cuda` is supplied. For GPU use, install a PyTorch build compatible with your system.

## ORACLE example

Put the original 62-ft SigMF recordings and their metadata in `./62ft` and prepare one P1 5-shot draw:

```sh
python data_preprocessing.py prepare --raw-root ./62ft --out ./prepared --partition P1 --shot 5 --run 0
python data_preprocessing.py indices --partition P1 --out ./p1_support_indices.json
```

The loader reads the SigMF datatype from metadata by default. Set `--dtype` explicitly only if the raw recording's actual datatype has been verified. P1 supports 5, 10, 15, 20, 25 and 30 shots; P2 is provided for 5-shot. For every shot, run IDs 0–9 map in order to seeds `42, 123, 456, 789, 1024, 2048, 3072, 4096, 5120, 6144`. NumPy RandomState shuffles the zero-based pool indices in the listed device order and takes the first K without replacement per device. All methods in a trial should use the same prepared directory.

The bundled indices are generated from this release protocol; they are not verified archived experiment indices. To use a saved draw, pass `--index-file` to `prepare`. It accepts the exported manifest format or a single record with `partition`, `shot`, `run`, `seed`, and a device-to-index-list `indices` map.

### Train and generate

```sh
python main.py run --data ./prepared --out ./run0 --method both
```

This command **starts training** and writes new artifacts to `./run0`; the directory must not already exist. Use `--method CDLDM` or `--method CDLDM-T` to run only one variant. With `both`, both classifiers use the same synthetic waveforms. CDLDM trains the classifier from scratch; CDLDM-T transfers the source feature extractor and starts with a new target classification head. Use `--evaluate-test` only when you want to run the final test evaluation. See `python main.py --help` for separate AE, diffusion, and generation commands.

### Independently evaluate generated signals

```sh
python independent_evaluator.py fit --pool ./prepared/pool.npz --support ./prepared/support.npz --checkpoint ./evaluator.pt
python main.py quality --data ./prepared --generated ./run0/generated.npz --evaluator ./evaluator.pt --pca-dim 10
```

The evaluator is trained only on real samples, excluding the chosen support set, then frozen. FD defaults to 10 PCA components, fitted separately for each device on the combined sampled real support and generated IQ waveforms. The waveform metrics are also reported as device means. The seven formulas and metric definitions are in `generation_metrics.py`.

### Quick checks, no training

```sh
python cdldm.py --self-test
python dispersive_loss.py --self-test
python generation_metrics.py --self-test
```
