# Experiment Registry

Every training, fine tuning, or OMR evaluation experiment is recorded here as a JSON manifest conforming to `experiments/schema.json` and indexed in `experiments/registry.jsonl`.

## Required Fields

* `experiment_id`: unique identifier (`YYYY-MM-DD_slug`)
* `date`: ISO date (`YYYY-MM-DD`)
* `model_version`: trained checkpoint or evaluated model version
* `base_model`: starting checkpoint identifier
* `dataset`: dataset name or corpus description
* `splits`: dictionary describing train, validation, and test partitions (zero leakage)
* `seed`: integer random seed used for reproducibility
* `hyperparameters`: key training or evaluation configuration values
* `metrics`: quantitative results (loss, CER, SER, MAE, Pearson r, or benchmark counts)
* `reproduction_command`: exact CLI or script command to reproduce the run
* `artifacts`: list of tracked reports and gitignored weight locations
* `notes`: short takeaway or limitation summary

Raw model weights (`*.safetensors`, `*.pth`, `*.ckpt`, `*.onnx`) remain gitignored and must never be committed.
