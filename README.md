# Code for *Measuring and Aligning Abstraction in Vision–Language Models with Medical Taxonomies*

This repository contains the code to reproduce the benchmarking and fine-tuning experiments from the thesis *Measuring and Aligning Abstraction in Vision–Language Models with Medical Taxonomies*.

## Benchmarking
Three separate `conda` environments are provided in the `benchmarking` directory:  
- `environment.yml` for standard VLMs using the `transformers` implementation  
- `environment_medclip.yml` for MedCLIP models  
- `environment_openclip.yml` for OpenCLIP models  

Model-specific configuration files are stored in:
```
benchmarking/src/configs/
```

To benchmark a single model:
```bash
cd benchmarking/src/scripts
./run_benchmarking.sh /path/to/model-config.yml /path/to/output-dir
```

For **MedSigLIP**, append the `--siglip` flag:
```bash
./run_benchmarking.sh /path/to/siglip-config.yml /path/to/output-dir --siglip
```

The outputs (metrics, curves, plots) are stored in:
```
benchmarking/src/scripts/runs/
```

## Fine-Tuning
Fine-tuning scripts are in:
```
fine_tuning/src/scripts/
```

**SigLIP fine-tuning**:
```bash
python fine_tuning/src/scripts/siglip_fine_tuning.py --config /path/to/siglip-config.yml
```

**Radial Embedding fine-tuning**:
```bash
python fine_tuning/src/scripts/re_fine_tuning.py --config /path/to/re-config.yml
```

Configuration files for fine-tuning are located in:
```
fine_tuning/src/configs/
```
