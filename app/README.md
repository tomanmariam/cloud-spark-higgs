# Cloud-based parallel data processing service (web app)

A Streamlit application that lets a user upload a dataset to Amazon S3, choose data-preparation
operations and Spark analytics / machine-learning tasks, submit them as Spark steps on Amazon EMR,
follow job status and history, view the results and download the outputs.

```
Browser -> Streamlit app -> S3 (datasets, results, job history)
                         -> EMR (Spark steps: prep_data.py, analytics_app.py)
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface (5 tabs) |
| `jobs.py` | AWS logic: S3 datasets, EMR job submission, status, history, results, benchmark table |
| `requirements.txt` | Python dependencies |
| `iam_policy.json` | Minimal permissions for the IAM user the app runs as |
| `secrets.toml.example` | The configuration keys the app expects |

The Spark scripts live in `../spark_jobs/` and must be copied to `s3://<bucket>/code/`:
`prep_data.py`, `analytics_app.py` (used by the app) and `analytics.py` (benchmark).

## 1. Prepare AWS (once)

1. **IAM user for the app:** IAM -> Users -> Create user (no console access) -> Attach policy
   -> Create policy -> JSON -> paste `iam_policy.json`. Replace `ACCOUNT_ID` with your 12-digit
   account id. Then create an **access key** for this user (use case: "Application running outside AWS").
2. Upload the three Spark scripts to `s3://<bucket>/code/`.
3. Find your EMR values: open an existing cluster -> **Clone in AWS CLI**. The command contains the
   release label, the service role, the instance profile and the subnet id.

## 2. Deploy on Streamlit Community Cloud

1. Push this folder to GitHub (the `.gitignore` keeps secrets out). Do **not** commit keys.
2. https://share.streamlit.io -> New app -> choose the repo, branch and `app/app.py`.
3. App -> Settings -> **Secrets**: paste the contents of `secrets.toml.example` with the real values
   (access key, secret key, password).
4. Open the app link, log in with `APP_PASSWORD`.

The password gate matters: anyone with the link could otherwise start EMR clusters on your credits.

## 3. Using the app

1. **Dataset:** upload a CSV / JSON-lines / Parquet file (up to 200 MB) or pick the built-in HIGGS data.
   Basic information (rows, columns, types, missing values, preview) is shown.
2. **Run a job:** choose the dataset, the target column, the preparation operations and the tasks,
   then a new cluster (workers 1-8, terminates itself) or an existing cluster id. Submit.
3. **Jobs & history:** status (queued / running / completed / failed), start and end times and
   error messages for every step; the error log of a failed step can be displayed.
4. **Results:** data measures, applied operations, and per-task results with charts; download JSON
   results and links to the prepared Parquet data.
5. **Benchmark:** speedup and efficiency from `results/bench/w{1,2,4,8}/`.

The sidebar lists running EMR clusters and can terminate them. EMR clusters are billed while running.

## Notes

* A step failing is expected for **Naive Bayes (multinomial)** on data with negative values; the
  app shows the failure and its log, and the Gaussian variant works.
* Text / PDF inputs are not supported in this version.
