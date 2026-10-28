# Running the anonymization on bwUniCluster 3.0

`anonymize_hpc.py` is self-contained: it runs the same pipeline as `anonymize_presidio.py`
(the ids, time and text stages are copies of it), but uses vLLM offline inference on the job's
GPUs instead of an HTTP LLM server.

## Files

| File | Purpose |
|---|---|
| `hpc/config.sh` | Shared settings (workspace name, Python module, model id, input file) |
| `hpc/setup_env.sh` | One-time setup on a login node: workspace, venv, spaCy model, Gemma weights |
| `hpc/submit_v1.sh` | Submits the first version (ids, time, text) on the `cpu` partition (`--test`: `dev_cpu`) |
| `hpc/submit_v2.sh` | Submits the second version (all stages) on `gpu_h100` with 2 GPUs (`--test`: `dev_gpu_h100`) |

## Steps

1. Log in: `ssh <user>@uc3.scc.kit.edu`
2. Edit `hpc/config.sh` (check `module avail devel/python` and the Gemma model id).
3. One-time setup on the login node: `bash hpc/setup_env.sh`
   (Gemma is gated: accept the license on Hugging Face and run `hf auth login` first.)
4. Copy the project from your computer (only what the jobs need, not the Neo4j dump):
   `rsync -av anonymize_hpc.py prompts hpc sample_1200_seed42_with_text.csv <user>@uc3.scc.kit.edu:$(ws_find anon)/AAAI/`
   (run `ws_find anon` on the cluster to get the path)
5. Submit (from any folder): `bash $(ws_find anon)/AAAI/hpc/submit_v1.sh --test` first, then without `--test`;
   same for `submit_v2.sh`. Use `--input <file>` for another input. Logs go to `AAAI/logs/`.
6. Monitor with `squeue --me` (not in a loop; the cluster forbids polling more often than every 30 s).
7. Copy results back: `rsync -av <user>@uc3.scc.kit.edu:<workspace>/AAAI/*_anonymized_*.csv .`

## Cluster rules that shaped these scripts

- No computation on login nodes; only setup, downloads and job submission happen there.
- Every job sets `--partition` and `--time`; GPU partitions need at least `--gres=gpu:1`.
- Data lives in a workspace (not backed up, deleted after expiry: extend with `ws_extend anon 60`).
- Dev partitions (`dev_cpu`, `dev_gpu_h100`) are for tests only: max 30 min, one running job.

## Data protection

The input contains raw tweets (personal data). The workspace is set to `chmod 700`.
`id_mappings/` and `llm_cache/` contain re-identifiable information: never share or publish them,
and release the workspace (`ws_release anon`) when the project is finished.
