# Invoice Information Extraction using Llama-3.2-3B-Instruct

## Project Overview
This repository explores invoice information extraction on a text-based invoice dataset using the `Llama-3.2-3B-Instruct` model. The goal is to extract structured key-value fields — such as invoice number, date, subtotal, tax, and total amount — from raw invoice text. The project includes a baseline prompting approach and a parameter-efficient fine-tuning approach, with detailed evaluation and comparisons.

## Repository Structure
- `Data/`
  - `invoice_dataset.csv`: Text-based invoice dataset with ground-truth key-value fields.
- `NLU_Invoice_Extraction_Base_Model.ipynb`: Baseline, zero/few-shot prompting workflow using `Llama-3.2-3B-Instruct`.
- `NLU_Invoice_Extraction_Finetune_Model.ipynb.ipynb`: Parameter-efficient fine-tuning workflow and evaluation.
- `results/`
  - `base_model_metrics.csv`, `base_model_metrics_with_f1.csv`: Baseline model per-invoice metrics.
  - `finetune_model_metrics.csv`, `finetuned_model_metrics_with_f1.csv`: Finetuned model per-invoice metrics.
  - `finetuned_model_key_matches.png`: Visual of key-wise matches after fine-tuning.
  - `funetuned_model_accuracy.png`: Accuracy distribution for the finetuned model.
  - `overall_performance_comparison.jpeg`: Baseline vs finetuned comparison.

## Dataset
- Path: `Data/invoice_dataset.csv`
- Format: CSV with invoice text and labeled key-value fields.
- Task: Extract a predefined set of fields (e.g., `invoice_number`, `invoice_date`, `subtotal`, `tax`, `total`).

## Methodology
- Baseline: Prompt `Llama-3.2-3B-Instruct` to extract target fields from invoice text. Parse outputs into structured key-value pairs.
- Fine-tuning: Apply parameter-efficient fine-tuning (LoRA) on labeled data to improve consistency and accuracy across invoices.
- Evaluation: Compute per-invoice and aggregate metrics (accuracy, precision, recall, F1). Export per-invoice metrics to CSV and visualize with plots.

## Environment Setup
Suggested packages (install as needed):
- Python 3.10+
- jupyter / jupyterlab
- pandas, numpy, scikit-learn, matplotlib, seaborn
- transformers, peft, accelerate, datasets, sentencepiece
- Optional for efficient LLM loading: bitsandbytes

Example installation:
```bash
pip install -U jupyterlab pandas numpy scikit-learn matplotlib seaborn \
  transformers peft accelerate datasets sentencepiece bitsandbytes
```

If running on GPU, ensure CUDA-compatible PyTorch is installed (see PyTorch installation instructions for your CUDA version).

## How to Run
1. Start Jupyter Lab/Notebook in the repository root:
   ```bash
   jupyter lab
   ```
2. Open and execute the notebooks in order:
   - `NLU_Invoice_Extraction_Base_Model.ipynb`
   - `NLU_Invoice_Extraction_Finetune_Model.ipynb.ipynb`
3. Outputs will be saved under `results/` (metrics CSVs and plots).

## Reproducing Experiments
- Ensure `Data/invoice_dataset.csv` exists.
- Configure any model/token settings inside the notebooks (e.g., model ID, max tokens, device).
- Run all cells. Metrics tables and figures will be generated into `results/`.

## Results
- Baseline vs Finetuned Comparison:

  ![Overall Performance Comparison](results/overall_performance_comparison.jpeg)

- Key-wise Matches (Finetuned):

  ![Finetuned Model Key Matches](results/finetuned_model_key_matches.png)

- Accuracy Distribution (Finetuned):

  ![Finetuned Model Accuracy](results/funetuned_model_accuracy.png)

### Metrics Tables (per invoice)
- Baseline:
  - [`results/base_model_metrics.csv`](results/base_model_metrics.csv)
  - [`results/base_model_metrics_with_f1.csv`](results/base_model_metrics_with_f1.csv)
- Finetuned:
  - [`results/finetune_model_metrics.csv`](results/finetune_model_metrics.csv)
  - [`results/finetuned_model_metrics_with_f1.csv`](results/finetuned_model_metrics_with_f1.csv)

## Notes & Tips
- Large model weights may require GPU and sufficient VRAM. Consider 4/8-bit quantization for memory efficiency.
- For reproducibility, set random seeds where applicable and pin package versions.
- If you plan to run inference without internet access, download and cache the model weights locally via `transformers` first.

## License
Specify a license here (e.g., MIT) if you plan to distribute the project.

## Acknowledgements
- Meta Llama model family.
- Hugging Face ecosystem (`transformers`, `datasets`, `peft`, `accelerate`).
