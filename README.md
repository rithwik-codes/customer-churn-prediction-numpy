# Custom Logistic Regression for Customer Churn Prediction using NumPy

**Patibandla Rithwik** · PES University, Bengaluru · Second-year B.Tech CSE (AI & ML)  
LaunchEd Global · Machine Learning · October 2026 Major Capstone · Option 2

A retention team has time to contact only some customers. This offline experiment asks which IBM Telco records carry the churn label and how many stayers would also enter a review list. Yes is 1 and No is 0. A record has no dated prediction point, so the experiment does not establish future-month performance or the effect of an intervention.

## Demo and highlights

[Watch the capstone demonstration on LinkedIn](https://www.linkedin.com/posts/patibandla-rithwik-2a83a5370_machinelearning-artificialintelligence-datascience-ugcPost-7543965147623768064-3qun/) · [Read the analytical report](Churn_Report.pdf)

![Held-out ROC and precision–recall comparisons](results/04_ranking.png)

## Start here

- Read **Churn_Report.pdf** for the analysis. Open **Churn_Prediction.html** locally in a browser for a script-free, offline rendering of the complete executed notebook.
- **Churn_Prediction.ipynb** contains all model code, Markdown explanations, tables and four embedded figures. Use its section 4 to work through one update and section 9 to score the fictional customer. It can use downloaded, checksum-verified data offline.
- **churn_numpy.py** is the reusable, NumPy-only classifier. **test_churn.py** checks its functions against the notebook and exercises training, preprocessing and scoring.
- **run_notebook.py** executes the trusted notebook in a new in-process Jupyter kernel. **preview.py** regenerates the HTML. **verify_results.py** independently checks the saved evidence.
- **results/** holds aggregate training summaries, validation and holdout metrics, budget and cutoff comparisons, loss history, figures and run.json with seeds, features, checks, versions and example scores. Row numbers start at zero in the original CSV.

## Windows PowerShell

Install 64-bit CPython 3.12 with its Windows launcher. Clone the repository or extract the archive first. Open PowerShell **in the directory containing requirements.txt**. Use a local working copy. The public repository excludes the raw dataset and row-level predictions. The checksum-verified fetch helper retrieves the original dataset; the runner regenerates the notebook, preview and row-level results locally. The environment goes next to Project and stays outside the submission folder.

```powershell
py -3.12 -m venv ..\.churn-venv
$py = "..\.churn-venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py fetch_data.py
& $py -X utf8 -Xfrozen_modules=off run_notebook.py
& $py -X utf8 test_churn.py
& $py -X utf8 verify_results.py
```

A successful run prints 23 executed code cells and four figures, 11 passing unit tests and successful validation and test audits. Keep assertions enabled. Install dependencies once with internet access. A new PowerShell session needs the `$py` assignment again. If Python is missing, check `py -0p` and install Python 3.12 before continuing.

To present interactively, run the following in the same shell.

```powershell
& $py -m jupyterlab Churn_Prediction.ipynb
```

Select the Python kernel from this environment. Use **Restart Kernel and Run All Cells** and wait for the final confirmation. Rerun the toy cell and fictional prediction cell with Shift+Enter. Save a rehearsal copy if you reorder or rerun cells. To restore sequential counts, run the supplied Python runner again. Keep a fresh clone of the repository for reproduction.

## Linux reproduction

```bash
python3.12 -m venv ../.churn-venv
source ../.churn-venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python fetch_data.py
python -Xfrozen_modules=off run_notebook.py
python test_churn.py
python verify_results.py
```

The tested environment was Linux x86-64 with CPython 3.12.16. The direct pins are in requirements.txt. The exact Linux freeze in environment-linux.txt is for reference. Windows-specific transitive dependencies can differ. A local network-interface discovery warning in this sandbox did not stop in-process execution. Socket-based JupyterLab execution was blocked here. The author subsequently ran a Windows dependency check and verified the stored results on December 30, 2026. macOS and the optional remote fallback were not exercised.

## Source and preprocessing

The 970,457-byte [IBM-Labs CSV](https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv) is pinned to commit `d5371f5d83a446ad5673cbcca3b814b926491f8a`. [Source and integrity notes](data/SOURCE.md) document the digest, attribution and repository-level [Apache 2.0 license](data/LICENSE.txt). A mismatch stops execution. Run fetch_data.py before training or testing; the raw dataset and per-row scores are intentionally not checked into Git.

All 7,043 customer IDs are unique. No duplicate rows or invalid labels were found. All 11 blank TotalCharges occur at zero tenure, eight in outer training. The notebook keeps these rows and treats blank amounts as missing. Nonblank malformed amounts raise an error.

The stratified 80/20 split with seed 42 reserves 1,409 customers for evaluation. Seed 17 splits the 5,634 training rows into 4,507 fit and 1,127 validation rows. EDA uses outer training only. For each fit, the transformer learns numeric medians and scale parameters, categorical modes and one-hot levels from fitting rows alone. Unknown groups become all zeros for that field. Refit all models with new transforms on the 5,634 rows after validation.

Exclude ID and label. Add a tenure ≤3 months indicator and count six subscribed add-ons. Six numeric and 41 indicator columns remain. Indicators and the count overlap, so individual coefficients need careful interpretation. The final TotalCharges median is 1,398.125.

## Training and evaluation

The NumPy implementation uses a stable sigmoid, signed-logit binary cross-entropy, analytic weight and bias gradients, and 1,200 full-batch updates at learning rate 0.15 from zero. Ordinary training gives each record equal weight. Balanced fits give each row n / (2 × class count), equalizing total class influence. Scikit-learn 1.8 uses the same inputs and balancing with unregularized L-BFGS, C set to infinity, tolerance 1e-8 and at most 3,000 iterations. The old project used C = 1e6. A version-specific redundant notice about infinite C is filtered narrowly. Convergence warnings fail the run.

All rules use the preselected cutoff 0.50. The majority rule learns the most frequent training class. No test outcomes were used for choosing features, weights or cutoffs. The supplied project had already shown this holdout, so this is a replication. Cutoffs 0.30, 0.50 and 0.70 and a fixed top-fifth budget are illustrations on validation only.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 1035 | 0 | 374 | 0 |
| NumPy ordinary | 0.8112 | 0.6800 | 0.5455 | 0.6053 | 0.8464 | 939 | 96 | 170 | 204 |
| NumPy balanced | 0.7424 | 0.5094 | 0.7941 | 0.6207 | 0.8470 | 749 | 286 | 77 | 297 |
| scikit-learn balanced | 0.7402 | 0.5068 | 0.7914 | 0.6180 | 0.8453 | 747 | 288 | 78 | 296 |

The majority rule makes no positive decisions, so precision and F1 are recorded as zero. Holding the cutoff at 0.50, balanced NumPy finds 93 more churners on net and adds 190 false alarms. It flags 583 customers versus 300. With only 225 validation reviews per rule, ordinary and balanced NumPy catch 142 and 144 churners. Workload changes the interpretation. The approximate 95% paired bootstrap interval for the balanced NumPy minus balanced benchmark ROC-AUC difference is [−0.00014, +0.00340]. It includes zero and excludes training variation.

## Prediction and scope

After training, run the fictional profile in section 9. The two-month, month-to-month customer produces 0.8240 ordinary and 0.9283 balanced. Both cross 0.50. For your own example, edit the 19 input fields together and rerun that cell. The row needs neither a target nor an ID. A balanced score requires calibration before use as a probability.

There is no production deployment, agreed intervention cost, feature-time audit or retention experiment. Check later cohorts, field availability, subgroup error rates and calibration before a pilot. Estimate incremental impact with an appropriate control group.

**Provenance.** This project builds on the supplied earlier LaunchEd Option 2 project and its referenced walkthrough. Developed with substantial AI assistance in implementation, execution, testing, analysis, figures and documentation. No claim of independent student authorship is made. The applicable AI-use rule remains unverified.
