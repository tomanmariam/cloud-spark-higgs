"""Cloud-based parallel data processing service (Streamlit front end).

Upload a dataset to S3, choose preparation operations and analytics / ML tasks, submit them as
Spark steps on Amazon EMR, follow their status and history, view results and download outputs.
"""
import json
import time

import pandas as pd
import streamlit as st

import jobs

st.set_page_config(page_title="Cloud Spark Analytics", page_icon="⚡", layout="wide")


# ------------------------------------------------------------------ configuration
def load_config():
    s = st.secrets
    try:
        return {
            "access_key": s["AWS_ACCESS_KEY_ID"], "secret_key": s["AWS_SECRET_ACCESS_KEY"],
            "region": s.get("AWS_REGION", "us-east-2"), "bucket": s["S3_BUCKET"],
            "subnet_id": s["EMR_SUBNET_ID"], "service_role": s["EMR_SERVICE_ROLE"],
            "instance_profile": s["EMR_INSTANCE_PROFILE"],
            "release_label": s.get("EMR_RELEASE", "emr-spark-8.0.0"),
            "instance_type": s.get("EMR_INSTANCE_TYPE", "m5.xlarge"),
            "password": s.get("APP_PASSWORD", ""),
        }
    except KeyError as e:
        st.error(f"Missing secret: {e}. See README.md for the configuration.")
        st.stop()


cfg = load_config()

# ------------------------------------------------------------------ simple password gate
if cfg["password"] and not st.session_state.get("auth"):
    st.title("⚡ Cloud Spark Analytics")
    with st.form("login"):
        pw = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            if pw == cfg["password"]:
                st.session_state["auth"] = True
                st.rerun()
            else:
                st.error("Wrong password.")
    st.stop()

S = st.session_state
S.setdefault("datasets", None)
S.setdefault("previews", {})
S.setdefault("selected_job", None)


def datasets():
    if S["datasets"] is None:
        S["datasets"] = jobs.list_datasets(cfg)
    return S["datasets"]


def preview(ds):
    if ds["s3_path"] not in S["previews"]:
        S["previews"][ds["s3_path"]] = jobs.dataset_preview(cfg, ds)
    return S["previews"][ds["s3_path"]]


STATUS_ICON = {"queued": "🕓 queued", "running": "🟢 running", "completed": "✅ completed",
               "failed": "❌ failed", "completed_with_errors": "⚠️ completed with errors"}

# ------------------------------------------------------------------ sidebar: cluster safety
with st.sidebar:
    st.header("⚡ Cloud Spark Analytics")
    st.caption(f"Region: {cfg['region']}  |  Bucket: {cfg['bucket']}")
    st.subheader("Running clusters")
    st.caption("EMR clusters are billed while they run. Stop any you do not need.")
    if st.button("Check clusters"):
        S["clusters"] = jobs.running_clusters(cfg)
    for c in S.get("clusters", []):
        st.write(f"**{c['name']}**  \n`{c['id']}` - {c['state']}")
        if st.button("Terminate", key="term_" + c["id"]):
            jobs.terminate_cluster(cfg, c["id"])
            S["clusters"] = [x for x in S["clusters"] if x["id"] != c["id"]]
            st.rerun()
    if "clusters" in S and not S["clusters"]:
        st.success("No running clusters.")

st.title("Cloud-based parallel data processing service")
st.caption("Apache Spark on Amazon EMR  |  data in Amazon S3")
tab_data, tab_run, tab_jobs, tab_res, tab_bench = st.tabs(
    ["1. Dataset", "2. Run a job", "3. Jobs & history", "4. Results", "5. Benchmark"])

# ------------------------------------------------------------------ tab 1: dataset
with tab_data:
    st.subheader("Upload a dataset")
    up = st.file_uploader("CSV, JSON (one record per line) or Parquet", type=["csv", "json", "jsonl", "parquet"])
    if up is not None:
        data = up.getvalue()
        try:
            df = jobs.file_info(up.name, data)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", f"{len(df):,}")
            c2.metric("Columns", df.shape[1])
            c3.metric("Size", f"{len(data) / 1e6:.2f} MB")
            st.dataframe(pd.DataFrame({
                "column": df.columns, "type": df.dtypes.astype(str).values,
                "missing": df.isna().sum().values,
                "missing %": (df.isna().mean() * 100).round(2).values,
                "distinct": df.nunique().values}), width="stretch")
            st.dataframe(df.head(10), width="stretch")
            if st.button("Upload to cloud storage (S3)", type="primary"):
                with st.spinner("Uploading to S3..."):
                    ds = jobs.upload_dataset(cfg, up.name, data)
                S["datasets"] = None
                st.success(f"Uploaded to {ds['s3_path']}")

    st.divider()
    st.subheader("Datasets in cloud storage")
    if st.button("Refresh list"):
        S["datasets"] = None
    ds_list = datasets()
    st.dataframe(pd.DataFrame([{"name": d["name"], "format": d["format"],
                                "location": d["s3_path"],
                                "size (MB)": round(d.get("size_bytes", 0) / 1e6, 2) or None}
                               for d in ds_list]), width="stretch")
    pick = st.selectbox("Preview a dataset", [d["name"] for d in ds_list], key="preview_pick")
    if st.button("Show preview"):
        d = next(x for x in ds_list if x["name"] == pick)
        try:
            pdf, size, nfiles = preview(d)
            st.caption(f"{nfiles} file(s), {size / 1e6:,.1f} MB in storage. First rows of the first file:")
            st.dataframe(pdf, width="stretch")
        except Exception as e:
            st.error(f"Preview failed: {e}")

# ------------------------------------------------------------------ tab 2: run a job
with tab_run:
    st.subheader("Configure and submit a Spark job")
    ds_list = datasets()
    ds_name = st.selectbox("Dataset", [d["name"] for d in ds_list], key="run_ds")
    ds = next(d for d in ds_list if d["name"] == ds_name)
    try:
        columns = list(preview(ds)[0].columns)
    except Exception as e:
        columns = []
        st.warning(f"Could not read the dataset columns: {e}")
    label = st.selectbox("Target (label) column for supervised tasks", ["(none)"] + columns,
                         index=(columns.index("label") + 1) if "label" in columns else 0)
    label = "" if label == "(none)" else label

    st.markdown("**Data preparation** (the dataset is always converted to Parquet and profiled)")
    c1, c2 = st.columns(2)
    drop_dup = c1.checkbox("Remove duplicate rows", value=True)
    missing = c2.selectbox("Missing values", ["none", "drop", "mean"], index=1,
                           format_func={"none": "leave as is", "drop": "drop rows with missing values",
                                        "mean": "fill numeric columns with the mean"}.get)
    filt = st.text_input("Filter rows (Spark SQL expression, optional)", placeholder="e.g. age > 18 AND price < 1000")
    rename = st.text_input("Rename columns (optional)", placeholder="old:new,old2:new2")

    st.markdown("**Analytics / machine-learning tasks**")
    labels = {"rf": "Random Forest classification (supervised)",
              "kmeans": "K-Means clustering (unsupervised)",
              "correlation": "Correlation analysis (feature analysis)",
              "class_stats": "Per-class statistics (group-by aggregation)",
              "naive_bayes_multinomial": "Naive Bayes, multinomial (fails on negative features)",
              "naive_bayes_gaussian": "Naive Bayes, Gaussian (supervised)"}
    chosen = st.multiselect("Tasks", list(labels), default=["rf", "kmeans"], format_func=labels.get)
    params = {}
    if "rf" in chosen:
        a, b = st.columns(2)
        params["rf"] = {"num_trees": a.number_input("RF: trees", 5, 300, 50),
                        "max_depth": b.number_input("RF: max depth", 2, 20, 8)}
    if "kmeans" in chosen:
        a, b = st.columns(2)
        params["kmeans"] = {"k": a.number_input("K-Means: k", 2, 30, 3),
                            "max_iter": b.number_input("K-Means: iterations", 2, 100, 20)}

    st.markdown("**Cluster**")
    mode = st.radio("Where to run", ["Launch a new cluster for this job (terminates itself afterwards)",
                                     "Use an existing running cluster"])
    new = mode.startswith("Launch")
    workers, cluster_id = 2, ""
    if new:
        workers = st.slider("Worker nodes", 1, jobs.MAX_WORKERS, 2)
        st.caption(f"A new cluster takes several minutes to start and is billed while it runs: roughly "
                   f"0.24 USD per {cfg['instance_type']} instance-hour including the EMR fee "
                   f"({workers + 1} instances), an approximate figure.")
    else:
        cluster_id = st.text_input("Cluster ID", placeholder="j-XXXXXXXXXXXXX").strip()

    problems = []
    if any(t in jobs.SUPERVISED for t in chosen) and not label:
        problems.append("Supervised tasks need a target column. Choose one above or remove those tasks.")
    if not new and not cluster_id:
        problems.append("Enter the ID of a running cluster.")
    for p in problems:
        st.error(p)
    if st.button("Submit job", type="primary", disabled=bool(problems)):
        job = {"job_id": jobs.new_job_id(), "created_at": jobs.now_iso(), "dataset": ds,
               "label_col": label,
               "prep": {"drop_duplicates": drop_dup, "handle_missing": missing,
                        "filter": filt, "rename": rename},
               "tasks": [{"task": t, "params": params.get(t, {})} for t in chosen],
               "cluster": {"mode": "new" if new else "existing", "workers": workers,
                           "cluster_id": cluster_id}}
        try:
            with st.spinner("Submitting to Amazon EMR..."):
                job = jobs.submit_job(cfg, job)
            S["selected_job"] = job["job_id"]
            S.pop("job_list", None)
            st.success(f"Job {job['job_id']} submitted to cluster {job['cluster']['cluster_id']}. "
                       "Follow it in the 'Jobs & history' tab.")
        except Exception as e:
            st.error(f"Submission failed: {e}")

# ------------------------------------------------------------------ tab 3: jobs & history
with tab_jobs:
    st.subheader("Job status and history")
    auto = st.checkbox("Auto-refresh every 15 seconds while jobs are active")
    if st.button("Refresh now") or "job_list" not in S:
        S["job_list"] = jobs.load_jobs(cfg)
    active = False
    for i, j in enumerate(S["job_list"]):
        if j.get("status") not in ("completed", "failed", "completed_with_errors"):
            try:
                S["job_list"][i] = jobs.refresh_job(cfg, j)
            except Exception as e:
                st.warning(f"Could not refresh {j['job_id']}: {e}")
            active = active or S["job_list"][i].get("status") in ("queued", "running")
    if not S["job_list"]:
        st.info("No jobs yet. Submit one from the 'Run a job' tab.")
    else:
        rows = []
        for j in S["job_list"]:
            started = [s.get("started") for s in j.get("steps", []) if s.get("started")]
            ended = [s.get("ended") for s in j.get("steps", []) if s.get("ended")]
            errs = [f"{s['kind']}: {s['error']}" for s in j.get("steps", []) if s.get("error")]
            rows.append({"job": j["job_id"], "status": STATUS_ICON.get(j.get("status"), j.get("status")),
                         "dataset": j["dataset"]["name"],
                         "tasks": ", ".join(t["task"] for t in j["tasks"]),
                         "cluster": j["cluster"].get("cluster_id"),
                         "submitted": j.get("submitted_at"),
                         "first start": min(started) if started else None,
                         "last end": max(ended) if ended else None,
                         "error": "; ".join(errs)[:200]})
        st.dataframe(pd.DataFrame(rows), width="stretch")
        ids = [j["job_id"] for j in S["job_list"]]
        sel = st.selectbox("Job details", ids,
                           index=ids.index(S["selected_job"]) if S["selected_job"] in ids else 0)
        S["selected_job"] = sel
        job = next(j for j in S["job_list"] if j["job_id"] == sel)
        st.write(f"**Status:** {STATUS_ICON.get(job.get('status'), job.get('status'))}  |  "
                 f"cluster `{job['cluster'].get('cluster_id')}` ({job.get('cluster_state', 'unknown')})")
        st.dataframe(pd.DataFrame([{"step": s["kind"], "state": s.get("state", "PENDING"),
                                    "started": s.get("started"), "ended": s.get("ended"),
                                    "error": s.get("error")} for s in job["steps"]]),
                     width="stretch")
        for s in job["steps"]:
            if s.get("state") == "FAILED":
                if st.button(f"Show error log of '{s['kind']}'", key="log_" + s["step_id"]):
                    st.code(jobs.step_stderr_tail(cfg, job["cluster"]["cluster_id"], s["step_id"]))
        with st.expander("Job configuration"):
            st.json(job)
    if auto and active:
        time.sleep(15)
        S.pop("job_list", None)
        st.rerun()

# ------------------------------------------------------------------ tab 4: results
def show_prep(r, job_id):
    raw, prep = r["raw"], r["prepared"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (raw)", f"{raw['rows']:,}")
    c2.metric("Rows (prepared)", f"{prep['rows']:,}")
    c3.metric("Columns", raw["columns"])
    c4.metric("Size in storage", f"{raw['size_bytes_on_storage'] / 1e6:,.1f} MB")
    if r.get("operations"):
        st.markdown("**Operations applied**")
        st.dataframe(pd.DataFrame(r["operations"]), width="stretch")
    st.markdown("**Data measures (prepared data)**")
    st.dataframe(pd.DataFrame(prep["per_column"]), width="stretch")
    st.caption("Timings (seconds): " + ", ".join(f"{k}={v}" for k, v in r["timings"].items()))


def show_task(key, r):
    keys = ["rows", "features", "classes", "accuracy", "auc", "f1", "silhouette", "label_purity",
            "iterations"]
    shown = {k: r[k] for k in keys if k in r}
    cols = st.columns(max(len(shown), 1))
    for c, (k, v) in zip(cols, shown.items()):
        c.metric(k, f"{v:,.4f}" if isinstance(v, float) else f"{v:,}")
    if r.get("feature_importances"):
        st.markdown("**Feature importances**")
        st.bar_chart(pd.DataFrame(r["feature_importances"][:15]).set_index("feature"))
    if r.get("cluster_sizes"):
        st.markdown("**Cluster sizes**")
        st.bar_chart(pd.Series(r["cluster_sizes"], name="rows"))
    if r.get("correlation_with_label"):
        st.markdown("**Correlation with the label**")
        st.dataframe(pd.DataFrame(r["correlation_with_label"]), width="stretch")
    if r.get("top_correlated_pairs"):
        st.markdown("**Most correlated feature pairs**")
        st.dataframe(pd.DataFrame(r["top_correlated_pairs"]), width="stretch")
    if r.get("per_class"):
        st.markdown("**Statistics per class**")
        st.dataframe(pd.DataFrame(r["per_class"]), width="stretch")
    if r.get("params") or r.get("model_type"):
        st.caption(f"Parameters: {r.get('params') or r.get('model_type')}")
    st.caption("Timings (seconds): " + ", ".join(f"{k}={v}" for k, v in r["timings"].items()))


with tab_res:
    st.subheader("Results")
    all_jobs = S.get("job_list") or jobs.load_jobs(cfg)
    if not all_jobs:
        st.info("No jobs yet.")
    else:
        ids = [j["job_id"] for j in all_jobs]
        sel = st.selectbox("Job", ids, key="res_job",
                           index=ids.index(S["selected_job"]) if S["selected_job"] in ids else 0)
        job = next(j for j in all_jobs if j["job_id"] == sel)
        base = f"results/jobs/{sel}"
        prep_r = jobs.get_result(cfg, f"{base}/prep/summary/")
        if prep_r:
            st.markdown("### Data preparation")
            show_prep(prep_r, sel)
            st.download_button("Download data summary (JSON)", json.dumps(prep_r, indent=2),
                               file_name=f"{sel}-prep-summary.json")
            links, n = jobs.presigned_urls(cfg, f"{base}/prep/prepared_data/")
            if links:
                with st.expander(f"Download prepared data ({n} Parquet part files)"):
                    st.caption("Links are valid for one hour; the first files are listed.")
                    for name, size, url in links:
                        st.markdown(f"- [{name}]({url}) ({size / 1e6:.1f} MB)")
        else:
            st.info("The data summary is not available yet (the preparation step has not finished).")
        for t in job["tasks"]:
            r = jobs.get_result(cfg, f"{base}/{t['task']}/result/")
            st.markdown(f"### {labels.get(t['task'], t['task'])}")
            if r:
                show_task(t["task"], r)
                st.download_button("Download result (JSON)", json.dumps(r, indent=2),
                                   file_name=f"{sel}-{t['task']}.json", key="dl_" + t["task"])
            else:
                step = next((s for s in job.get("steps", []) if s["kind"] == t["task"]), {})
                if step.get("state") == "FAILED":
                    st.error("This task failed, so there is no result. See 'Jobs & history' for the error log.")
                else:
                    st.info("No result yet.")

# ------------------------------------------------------------------ tab 5: benchmark
with tab_bench:
    st.subheader("Performance evaluation: 1, 2, 4 and 8 worker nodes")
    st.caption("Read from results/bench/w{n}/ (written by the benchmark runs).")
    if st.button("Load benchmark results"):
        S["bench"] = jobs.load_benchmark(cfg)
    rows = S.get("bench")
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, width="stretch")
        for algo in table["algorithm"].unique():
            t = table[table["algorithm"] == algo].set_index("workers")
            st.markdown(f"**{algo}**")
            a, b, c = st.columns(3)
            a.caption("Median fit time (s)")
            a.line_chart(t["median_s"])
            ideal = pd.Series({w: float(w) for w in t.index}, name="ideal")
            b.caption("Speedup (ideal = number of workers)")
            b.line_chart(pd.DataFrame({"measured": t["speedup"], "ideal": ideal}))
            c.caption("Efficiency")
            c.line_chart(t["efficiency"])
        st.download_button("Download table (CSV)", table.drop(columns=["runs_s"]).to_csv(index=False),
                           file_name="benchmark.csv")
    elif rows is not None:
        st.info("No benchmark results found yet.")
