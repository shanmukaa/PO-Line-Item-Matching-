# PO Line Item Matching

**Order Entry Automation for an Industrial Supplies Distributor**

## Project Overview

This project automates the matching of customer-provided purchase order descriptions to the correct product SKU in an industrial supplies catalogue.

The system uses text preprocessing, hybrid TF-IDF similarity, candidate generation, feature-based reranking and confidence-based routing to identify catalogue products.

Uncertain matches are routed to human reviewers rather than being automatically accepted.

## Business Problem

- The distributor operates across 8 branches in India.
- The product catalogue contains approximately 15,000 items.
- Approximately 41,700 order lines are processed monthly.
- Manual matching takes approximately 2 minutes per order line.
- Historical wrong shipments were approximately 2.2%.
- The supplied pending backlog contains 25,000 order lines.

## Project Objectives

- Analyse customer order descriptions and catalogue data.
- Identify missing values, ambiguous products and shipment-error patterns.
- Develop multiple text-similarity baselines.
- Evaluate local and hosted LLMs for product-attribute extraction.
- Improve matching using candidate reranking.
- Apply confidence-based automatic and human-review routing.
- Generate predictions for the 25,000 pending order lines.

## Dataset Files

Place the supplied datasets in the `data_set/` directory.

| File | Description |
|---|---|
| `MUC03_Catalogue.csv` | Product catalogue and SKU attributes |
| `MUC03_Order_Lines.csv` | Historical and pending order lines |
| `MUC03_Customer_Cross_Reference.csv` | Customer-specific part-number mappings |
| `MUC03_Attribute_Gold_Set.csv` | Reference labels for attribute evaluation |

The datasets are required to execute the complete notebook. They are not included in this repository unless separately provided.

## Project Structure

```text
usecase3/
│
├── data_set/
│   ├── MUC03_Catalogue.csv
│   ├── MUC03_Order_Lines.csv
│   ├── MUC03_Customer_Cross_Reference.csv
│   └── MUC03_Attribute_Gold_Set.csv
│
├── results/
│   ├── MUC03_Pending_Predictions.csv
│   ├── phi3_v2_validation_results.csv
│   ├── phi3_v2_locked_test_results.csv
│   ├── gemini_3_1_flash_lite_validation_results.csv
│   ├── gemini_3_1_flash_lite_locked_test_results.csv
│   └── phi3_vs_gemini_strict_accuracy_labeled.png
│
├── PO_Line_Item_Matching.ipynb
├── section6_project_checkpoint.joblib
├── requirements.txt
└── README.md
```

Some intermediate result files may be present depending on the notebook execution and experiment history.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF vectorization
- SciPy sparse matrices
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- Phi-3 Mini 4K Instruct
- Gemini 3.1 Flash-Lite
- Matplotlib and Seaborn
- Joblib
- Jupyter Notebook

## Environment

The recorded development environment included:

- Windows 10
- Python 3.10.11
- NVIDIA RTX 2050 GPU
- PyTorch 2.11.0+cu128
- Transformers 5.3.0
- Accelerate 1.15.0
- BitsAndBytes 0.50.2
- Google Gen AI SDK 2.33.0

GPU and CUDA compatibility must be checked when reproducing the local Phi-3 experiment.

## Installation

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate the environment

Windows Command Prompt:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU-based Phi-3 execution, install a PyTorch build compatible with the available CUDA environment if the installed build is not suitable.

### 4. Configure the Gemini API key

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_api_key_here
```

Do not commit the `.env` file or expose API credentials in notebook outputs.

Gemini execution requires API access and is subject to the applicable model quota and billing conditions.

## Running the Project

1. Place all four supplied CSV datasets in `data_set/`.
2. Open `PO_Line_Item_Matching.ipynb` using Jupyter Notebook or JupyterLab.
3. Configure the required environment variables if running Gemini experiments.
4. Execute the notebook cells in the documented order.
5. Review the data audit and chronological split outputs.
6. Run the baseline text representations and matching experiments.
7. Run the LLM extraction experiments if the required local hardware and API access are available.
8. Execute candidate generation, reranking and confidence-based routing.
9. Generate the pending predictions CSV.

If the notebook uses a previously generated project checkpoint, retain the corresponding checkpoint file and ensure its saved objects are compatible with the current notebook and environment.

## Methodology

### Data preparation and leakage prevention

- Audit missing values and duplicate records.
- Preserve missing optional catalogue attributes rather than inventing product specifications.
- Separate training, validation and test data chronologically.
- Keep target SKU, shipment outcome and evaluation-time fields out of model inputs.
- Keep Gold Set labels separate from model prompts and features.
- Retain all catalogue candidates.

### Text similarity baselines

The following representations were evaluated:

- Standard word-level TF-IDF.
- Custom technical word-level TF-IDF.
- Character-level TF-IDF.
- Hybrid word and character TF-IDF.
- Sentence embeddings using `all-MiniLM-L6-v2`.

### LLM attribute extraction

Two models were evaluated:

- Phi-3 Mini 4K Instruct (local).
- Gemini 3.1 Flash-Lite (hosted).

The extraction task covered product type, material, size, length, grade and finish.

LLM attributes were tested as an additional reranking signal but were not retained in the final matching algorithm because they reduced Top-1 and Top-5 performance.

### Improved matching

The final hybrid matcher uses:

- Hybrid TF-IDF similarity.
- Top-20 candidate generation.
- Token recall.
- Numeric recall.

The reranking formula is:

```text
Final Score =
    0.60 × Similarity Score
  + 0.30 × Token Recall
  + 0.10 × Numeric Recall
```

### Confidence-based routing

The frozen confidence thresholds are:

- Top-1 score threshold: approximately 0.51744.
- Top-1 margin threshold: approximately 0.03439.

Records meeting the confidence requirements are eligible for automatic routing. Other records are sent for human review.

Customer-specific part numbers are handled through a separate cross-reference lookup. Ambiguous and disputed mappings are not automatically accepted.

## Evaluation Results

### Baseline comparison

| Representation | Top-1 | Top-5 |
|---|---:|---:|
| Standard word TF-IDF | 14.81% | 35.48% |
| Technical word TF-IDF | 25.23% | 47.70% |
| Character TF-IDF | 31.81% | 56.98% |
| Hybrid TF-IDF | 35.64% | 62.63% |
| Sentence embeddings | 20.60% | 37.39% |

### Locked historical test results

| Metric | Result |
|---|---:|
| Test records | 14,974 |
| Top-1 accuracy | 35.43% |
| Top-5 accuracy | 63.39% |
| Automatic records | 2,082 |
| Human-review records | 12,892 |
| Automatic coverage | 13.90% |
| Incorrect automatic matches | 39 |
| Wrong-match rate among automatic matches | 1.8732% |

The locked-test wrong-match rate met the business requirement of at most 2%.

### Pending backlog results

| Route | Records |
|---|---:|
| Automatic | 4,129 |
| Human review | 20,871 |
| Total | 25,000 |

Automatic coverage: 16.516%.

The pending records do not contain ground-truth SKU labels. Their actual wrong-match rate is therefore unknown.

## Output File

The final prediction file is:

`results/MUC03_Pending_Predictions.csv`

It contains exactly three columns:

| Column | Description |
|---|---|
| `line_id` | Original pending order-line identifier |
| `predicted_sku` | Predicted catalogue SKU |
| `route` | `auto` or `human` |

All 25,000 pending line IDs were retained and the output passed the structural validation checks.

## Business Impact

- Monthly order volume: approximately 41,700 lines.
- Manual processing time: approximately 2 minutes per line.
- Estimated manual workload: approximately 1,390 hours per month.
- Pending automatic coverage: 16.516%.
- Projected monthly automatic matches: approximately 6,887.
- Projected manual effort saved: approximately 230 hours per month.

These savings are estimates assuming the pending backlog represents normal monthly demand and automatic matches do not require rework.

## Limitations

- Correct SKUs absent from the top 20 candidates cannot be recovered through reranking.
- Some technical expressions are still tokenized imperfectly.
- LLM full-record exact extraction accuracy remains low.
- The customer cross-reference file has no date/version information.
- The pending backlog has no ground-truth labels for accuracy measurement.
- New-customer generalisation was not independently established.
- Paid Gemini cost per 1,000 records was not measured.

## Final Recommendation

Proceed with a controlled pilot of the hybrid TF-IDF matching system with confidence-based routing and human review.

Use customer cross-reference mappings as a separate lookup mechanism after business validation. Keep LLM extraction outside the ranking algorithm unless future experiments demonstrate a measurable improvement.

Monitor wrong-match rate, automatic coverage, human-review outcomes and cross-reference conflicts before expanding production automation.

## Security

- Keep API keys in environment variables.
- Do not commit `.env` files.
- Do not publish confidential customer or order data.
- Restrict access to project checkpoints and generated prediction files.

## Project Deliverables

- `PO_Line_Item_Matching.ipynb`
- `MUC03_Pending_Predictions.csv`
- `requirements.txt`
- `README.md`
- Detailed project report
- Final presentation