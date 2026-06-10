# MLOps Batch Job: Rolling Mean Signal Generation

A minimal, reproducible batch pipeline that computes a rolling-mean signal over OHLCV market data — demonstrating reproducibility, observability, and deployment readiness.

---

## Local Run

**Install dependencies:**

```bash
pip install -r requirements.txt
```

**Execute:**

```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

**Outputs:**

| File | Description |
|---|---|
| `metrics.json` | Machine-readable metrics (success or error) |
| `run.log` | Structured execution log |
| stdout | Final metrics JSON printed at job end |

---

## Docker

**Build:**

```bash
docker build -t mlops-task .
```

**Run:**

```bash
docker run --rm mlops-task
```

Prints metrics JSON to stdout. Exit code `0` on success, `1` on failure.

---

## Configuration (`config.yaml`)

```yaml
seed: 42        # NumPy random seed — guarantees deterministic runs
window: 5       # Rolling mean window size
version: "v1"   # Pipeline version label
```

All three fields are required. A missing or invalid field writes an error metrics file and exits with code `1`.

---

## Signal Logic

```
rolling_mean  =  close.rolling(window=5).mean()

signal = 1    if close > rolling_mean
signal = 0    otherwise

rows 0–3:  rolling_mean is NaN → signal = 0  (insufficient window data)

signal_rate    = mean(signal)   over all 10,000 rows
rows_processed = 10,000         total rows loaded
```

---

## Example `metrics.json`

**Success:**

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 23,
  "seed": 42,
  "status": "success"
}
```

**Error:**

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Input file not found: missing.csv"
}
```

The metrics file is always written — on both success and failure.

---

## Error Handling

| Failure case | Behaviour |
|---|---|
| Missing input file | error metrics written + exit 1 |
| Invalid CSV format | error metrics written + exit 1 |
| Empty file | error metrics written + exit 1 |
| Missing `close` column | error metrics written + exit 1 |
| Missing or invalid config fields | error metrics written + exit 1 |

---

## Determinism Check

```bash
python run.py --input data.csv --config config.yaml --output m1.json --log-file l1.log
python run.py --input data.csv --config config.yaml --output m2.json --log-file l2.log
diff m1.json m2.json
# → no output (outputs are identical)
```

Same seed + same data = identical output on every run.

---

## Design Decisions

**NaN rows assigned signal=0, not dropped.**
The first `window-1` rows have no valid rolling mean. Assigning `signal=0` keeps `rows_processed` consistent with total input size and avoids silent row count mismatches in downstream consumers.

**Metrics written on failure.**
A missing metrics file is harder to debug than an explicit error payload. Writing `status: error` + `error_message` on every failure makes the pipeline observable even when it crashes.

**No hardcoded paths.**
All file paths flow through CLI arguments. The Docker `CMD` supplies defaults — fully overridable with `docker run ... python run.py --input ... --output ...`.

**Quotes stripped from CSV at load time.**
The provided `data.csv` wraps each row in double-quotes (Google Sheets export artifact). The loader handles this transparently — no manual preprocessing required.

---

## File Structure

```
.
├── run.py              # Pipeline: load → validate → compute → output
├── config.yaml         # Seed, window, version
├── data.csv            # 10,000-row OHLCV input
├── requirements.txt    # numpy, pandas, pyyaml
├── Dockerfile          # python:3.9-slim, one-command run
├── README.md           # This file
├── metrics.json        # Sample success output
└── run.log             # Sample success log
```

---

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Success — `metrics.json` written, `status: "success"` |
| `1` | Failure — `metrics.json` written, `status: "error"` |
