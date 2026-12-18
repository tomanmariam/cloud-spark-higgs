"""AWS helpers for the web app: S3 datasets, EMR job submission, job history, results.

Everything the UI needs lives here so that it can be tested without Streamlit.
"""
import gzip
import io
import json
import re
import statistics
import uuid
from datetime import datetime, timezone

import boto3

MAX_WORKERS = 8
TERMINAL_STEP_STATES = {"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"}

# analytics tasks offered in the UI -> (script task name, extra fixed arguments)
TASKS = {
    "rf": ("rf", []),
    "kmeans": ("kmeans", []),
    "correlation": ("correlation", []),
    "class_stats": ("class_stats", []),
    "naive_bayes_multinomial": ("naive_bayes", ["--model-type", "multinomial"]),
    "naive_bayes_gaussian": ("naive_bayes", ["--model-type", "gaussian"]),
}
SUPERVISED = {"rf", "class_stats", "naive_bayes_multinomial", "naive_bayes_gaussian"}


# ------------------------------------------------------------------ clients
def make_clients(cfg):
    session = boto3.Session(
        aws_access_key_id=cfg.get("access_key") or None,
        aws_secret_access_key=cfg.get("secret_key") or None,
        region_name=cfg["region"],
    )
    return session.client("s3"), session.client("emr")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_job_id():
    return datetime.now(timezone.utc).strftime("job-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


def slugify(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "dataset"


# ------------------------------------------------------------------ datasets
def builtin_datasets(cfg):
    return [{"name": "HIGGS (11M rows, Parquet)", "s3_path": f"s3://{cfg['bucket']}/parquet/",
             "format": "parquet", "builtin": True}]


def detect_format(filename):
    ext = filename.lower().rsplit(".", 1)[-1]
    return {"csv": "csv", "json": "json", "jsonl": "json", "parquet": "parquet"}.get(ext)


def upload_dataset(cfg, filename, data: bytes):
    s3, _ = make_clients(cfg)
    fmt = detect_format(filename)
    if fmt is None:
        raise ValueError("Only CSV, JSON (lines) and Parquet files are supported.")
    key = f"uploads/{slugify(filename.rsplit('.', 1)[0])}/{slugify(filename)}"
    s3.put_object(Bucket=cfg["bucket"], Key=key, Body=data)
    return {"name": filename, "s3_path": f"s3://{cfg['bucket']}/{key}", "format": fmt,
            "size_bytes": len(data), "builtin": False}


def list_datasets(cfg):
    s3, _ = make_clients(cfg)
    out = builtin_datasets(cfg)
    resp = s3.list_objects_v2(Bucket=cfg["bucket"], Prefix="uploads/")
    for obj in resp.get("Contents", []):
        fmt = detect_format(obj["Key"])
        if fmt:
            out.append({"name": obj["Key"].split("/")[-1],
                        "s3_path": f"s3://{cfg['bucket']}/{obj['Key']}", "format": fmt,
                        "size_bytes": obj["Size"], "builtin": False})
    return out


def split_s3(path):
    bucket, _, key = path[len("s3://"):].partition("/")
    return bucket, key


def dataset_preview(cfg, dataset, rows=10):
    """Return (pandas DataFrame of the first rows, total size in bytes, number of files)."""
    import pandas as pd
    s3, _ = make_clients(cfg)
    bucket, key = split_s3(dataset["s3_path"])
    if dataset["format"] == "parquet" and key.endswith("/"):
        objs = [o for o in s3.list_objects_v2(Bucket=bucket, Prefix=key).get("Contents", [])
                if o["Key"].endswith(".parquet")]
        if not objs:
            raise FileNotFoundError("No Parquet files found at " + dataset["s3_path"])
        body = s3.get_object(Bucket=bucket, Key=objs[0]["Key"])["Body"].read()
        df = pd.read_parquet(io.BytesIO(body)).head(rows)
        return df, sum(o["Size"] for o in objs), len(objs)
    obj = s3.get_object(Bucket=bucket, Key=key)
    body = obj["Body"].read()
    bio = io.BytesIO(body)
    if dataset["format"] == "csv":
        df = pd.read_csv(bio, nrows=rows)
    elif dataset["format"] == "json":
        df = pd.read_json(bio, lines=True, nrows=rows)
    else:
        df = pd.read_parquet(bio).head(rows)
    return df, len(body), 1


def file_info(filename, data: bytes, rows=1000):
    """Basic information for a just-uploaded file (read locally, before upload)."""
    import pandas as pd
    fmt = detect_format(filename)
    bio = io.BytesIO(data)
    if fmt == "csv":
        df = pd.read_csv(bio)
    elif fmt == "json":
        df = pd.read_json(bio, lines=True)
    elif fmt == "parquet":
        df = pd.read_parquet(bio)
    else:
        raise ValueError("Unsupported format")
    return df


# ------------------------------------------------------------------ job building
def _task_args(key, params):
    task, fixed = TASKS[key]
    args = ["--task", task] + fixed
    if task == "rf":
        args += ["--num-trees", str(params.get("num_trees", 50)),
                 "--max-depth", str(params.get("max_depth", 8))]
    if task == "kmeans":
        args += ["--k", str(params.get("k", 3)), "--max-iter", str(params.get("max_iter", 20))]
    return args


def build_steps(cfg, job):
    """EMR step definitions: one data-preparation step, then one step per analytics task."""
    b = cfg["bucket"]
    base = f"s3://{b}/results/jobs/{job['job_id']}"
    code = f"s3://{b}/code"
    prep = job["prep"]

    label = job["label_col"] or ""
    rename_pairs = [p.split(":") for p in (prep.get("rename") or "").split(",") if ":" in p]
    for old, new in rename_pairs:
        if label and old.strip() == label:
            label = new.strip()

    prep_args = ["--input", job["dataset"]["s3_path"], "--format", job["dataset"]["format"],
                 "--output", f"{base}/prep/"]
    if prep.get("drop_duplicates"):
        prep_args.append("--drop-duplicates")
    if prep.get("handle_missing", "none") != "none":
        prep_args += ["--handle-missing", prep["handle_missing"]]
    if (prep.get("filter") or "").strip():
        prep_args += ["--filter", prep["filter"].strip()]
    if (prep.get("rename") or "").strip():
        prep_args += ["--rename", prep["rename"].strip()]

    def step(kind, script, args):
        return {"Name": f"{job['job_id']}:{kind}", "ActionOnFailure": "CONTINUE",
                "HadoopJarStep": {"Jar": "command-runner.jar",
                                  "Args": ["spark-submit", "--deploy-mode", "client",
                                           f"{code}/{script}"] + args}}

    steps = [step("prep", "prep_data.py", prep_args)]
    for t in job["tasks"]:
        args = ["--input", f"{base}/prep/prepared_data/", "--output", f"{base}/{t['task']}/",
                "--label-col", label] + _task_args(t["task"], t.get("params", {}))
        steps.append(step(t["task"], "analytics_app.py", args))
    return steps


def submit_job(cfg, job):
    """Submit the job to EMR (existing cluster or a new auto-terminating one) and save it."""
    _, emr = make_clients(cfg)
    steps = build_steps(cfg, job)
    cl = job["cluster"]
    if cl["mode"] == "existing":
        resp = emr.add_job_flow_steps(JobFlowId=cl["cluster_id"], Steps=steps)
        ids = resp["StepIds"]
    else:
        workers = max(1, min(int(cl["workers"]), MAX_WORKERS))
        itype = cfg.get("instance_type", "m5.xlarge")
        resp = emr.run_job_flow(
            Name=f"app-{job['job_id']}",
            ReleaseLabel=cfg["release_label"],
            Applications=[{"Name": "Spark"}],
            LogUri=f"s3://{cfg['bucket']}/logs/",
            ServiceRole=cfg["service_role"],
            JobFlowRole=cfg["instance_profile"],
            VisibleToAllUsers=True,
            # the console-created service role only manages resources that carry this tag
            Tags=[{"Key": "for-use-with-amazon-emr-managed-policies", "Value": "true"}],
            Instances={
                "InstanceGroups": [
                    {"Name": "Primary", "InstanceRole": "MASTER", "InstanceType": itype,
                     "InstanceCount": 1},
                    {"Name": "Core", "InstanceRole": "CORE", "InstanceType": itype,
                     "InstanceCount": workers}],
                "KeepJobFlowAliveWhenNoSteps": False,
                "TerminationProtected": False,
                "Ec2SubnetId": cfg["subnet_id"]},
            Steps=steps)
        cl["cluster_id"] = resp["JobFlowId"]
        by_name = {s["Name"]: s["Id"] for s in
                   emr.list_steps(ClusterId=cl["cluster_id"])["Steps"]}
        ids = [by_name.get(s["Name"]) for s in steps]
    kinds = ["prep"] + [t["task"] for t in job["tasks"]]
    job["steps"] = [{"kind": k, "name": s["Name"], "step_id": i}
                    for k, s, i in zip(kinds, steps, ids)]
    job["status"] = "queued"
    job["submitted_at"] = now_iso()
    save_job(cfg, job)
    return job


# ------------------------------------------------------------------ history
def save_job(cfg, job):
    s3, _ = make_clients(cfg)
    s3.put_object(Bucket=cfg["bucket"], Key=f"history/{job['job_id']}.json",
                  Body=json.dumps(job, default=str).encode(), ContentType="application/json")


def load_jobs(cfg):
    s3, _ = make_clients(cfg)
    jobs = []
    for obj in s3.list_objects_v2(Bucket=cfg["bucket"], Prefix="history/").get("Contents", []):
        if obj["Key"].endswith(".json"):
            jobs.append(json.loads(s3.get_object(Bucket=cfg["bucket"],
                                                 Key=obj["Key"])["Body"].read()))
    return sorted(jobs, key=lambda j: j["created_at"], reverse=True)


def overall_status(cluster_state, step_states):
    if step_states and all(s in TERMINAL_STEP_STATES for s in step_states):
        if all(s == "COMPLETED" for s in step_states):
            return "completed"
        return "completed_with_errors" if any(s == "COMPLETED" for s in step_states) else "failed"
    if any(s == "RUNNING" for s in step_states):
        return "running"
    if cluster_state in ("TERMINATED", "TERMINATED_WITH_ERRORS"):
        return "failed"
    return "queued"


def refresh_job(cfg, job):
    """Query EMR for the current state of the job's steps and update + save the record."""
    if job.get("status") in ("completed", "failed", "completed_with_errors"):
        return job
    _, emr = make_clients(cfg)
    cid = job["cluster"]["cluster_id"]
    cluster = emr.describe_cluster(ClusterId=cid)["Cluster"]["Status"]
    job["cluster_state"] = cluster["State"]
    job["cluster_reason"] = cluster.get("StateChangeReason", {}).get("Message", "")
    ids = [s["step_id"] for s in job["steps"] if s.get("step_id")]
    by_id = {s["Id"]: s for s in emr.list_steps(ClusterId=cid, StepIds=ids)["Steps"]}
    for s in job["steps"]:
        info = by_id.get(s.get("step_id"))
        if not info:
            continue
        st = info["Status"]
        s["state"] = st["State"]
        tl = st.get("Timeline", {})
        s["started"] = str(tl.get("StartDateTime", "")) or None
        s["ended"] = str(tl.get("EndDateTime", "")) or None
        fd = st.get("FailureDetails") or {}
        s["error"] = (fd.get("Message") or fd.get("Reason") or "") if st["State"] == "FAILED" else ""
    states = [s.get("state", "PENDING") for s in job["steps"]]
    job["status"] = overall_status(job["cluster_state"], states)
    save_job(cfg, job)
    return job


def step_stderr_tail(cfg, cluster_id, step_id, lines=25):
    """Last lines of the step's stderr from the EMR log folder (may appear a few minutes late)."""
    s3, _ = make_clients(cfg)
    key = f"logs/{cluster_id}/steps/{step_id}/stderr.gz"
    try:
        body = s3.get_object(Bucket=cfg["bucket"], Key=key)["Body"].read()
        text = gzip.decompress(body).decode("utf-8", "replace")
        err = [ln for ln in text.splitlines() if "ERROR" in ln or "Exception" in ln]
        return "\n".join((err or text.splitlines())[-lines:])
    except Exception as e:  # logs not yet delivered
        return f"(logs not available yet: {type(e).__name__})"


# ------------------------------------------------------------------ results
def get_result(cfg, prefix):
    """Read the single JSON part file that a Spark job wrote under `prefix` (None if absent)."""
    s3, _ = make_clients(cfg)
    resp = s3.list_objects_v2(Bucket=cfg["bucket"], Prefix=prefix)
    for obj in resp.get("Contents", []):
        if "/part-" in obj["Key"]:
            return json.loads(s3.get_object(Bucket=cfg["bucket"], Key=obj["Key"])["Body"].read())
    return None


def job_result_keys(job_id):
    return {"prep": f"results/jobs/{job_id}/prep/summary/"}


def presigned_urls(cfg, prefix, suffix=".parquet", limit=5, expires=3600):
    s3, _ = make_clients(cfg)
    objs = [o for o in s3.list_objects_v2(Bucket=cfg["bucket"], Prefix=prefix).get("Contents", [])
            if o["Key"].endswith(suffix)]
    return [(o["Key"].split("/")[-1], o["Size"],
             s3.generate_presigned_url("get_object", ExpiresIn=expires,
                                       Params={"Bucket": cfg["bucket"], "Key": o["Key"]}))
            for o in objs[:limit]], len(objs)


# ------------------------------------------------------------------ benchmark
def load_benchmark(cfg, sizes=(1, 2, 4, 8)):
    """Read results/bench/w{n}/ and compute median time, speedup and efficiency."""
    raw = {}
    for n in sizes:
        r = get_result(cfg, f"results/bench/w{n}/result/")
        if r:
            raw[n] = r
    rows = []
    for algo, key in (("Random Forest", "rf_fit_times_s"), ("K-Means", "kmeans_fit_times_s")):
        base = statistics.median(raw[1][key]) if 1 in raw else None
        for n, r in sorted(raw.items()):
            times = r[key]
            med = statistics.median(times)
            speed = (base / med) if base else None
            rows.append({"algorithm": algo, "workers": n, "runs_s": times,
                         "median_s": round(med, 2), "mean_s": round(statistics.mean(times), 2),
                         "speedup": round(speed, 2) if speed else None,
                         "efficiency": round(speed / n, 2) if speed else None,
                         "executors": r.get("executors"),
                         "parallelism": r.get("default_parallelism")})
    return rows


# ------------------------------------------------------------------ cluster safety
def running_clusters(cfg):
    _, emr = make_clients(cfg)
    resp = emr.list_clusters(ClusterStates=["STARTING", "BOOTSTRAPPING", "RUNNING", "WAITING"])
    return [{"id": c["Id"], "name": c["Name"], "state": c["Status"]["State"]}
            for c in resp.get("Clusters", [])]


def terminate_cluster(cfg, cluster_id):
    _, emr = make_clients(cfg)
    emr.terminate_job_flows(JobFlowIds=[cluster_id])
