#!/usr/bin/env python3
"""
MLOps Batch Job: Rolling Mean Signal Generation
Demonstrates: reproducibility, observability, deployment readiness
"""

import argparse
import json
import logging
import sys
import time
import io
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure structured logging with file + console output."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)
    
    # Prevent handler duplication if function is run multiple times
    if logger.handlers:
        logger.handlers.clear()
        
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def load_and_validate_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config and validate required fields."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        if config is None:
            raise ValueError("Config file is empty")
        
        required_fields = {'seed', 'window', 'version'}
        missing = required_fields - set(config.keys())
        
        if missing:
            raise ValueError(f"Missing required config fields: {missing}")
        
        # Validate types
        if not isinstance(config['seed'], int):
            raise ValueError(f"seed must be int, got {type(config['seed'])}")
        if not isinstance(config['window'], int) or config['window'] <= 0:
            raise ValueError(f"window must be positive int, got {config['window']}")
        if not isinstance(config['version'], str):
            raise ValueError(f"version must be str, got {type(config['version'])}")
        
        return config
    
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML syntax: {e}")


def load_and_validate_data(input_path: str) -> pd.DataFrame:
    """Load CSV and validate required columns + data integrity."""
    try:
        # Preprocess rows to handle wrapped quotes cleanly
        with open(input_path, 'r', encoding='utf-8') as f:
            cleaned_lines = [line.strip().strip('"') for line in f if line.strip()]
        
        if not cleaned_lines:
            raise ValueError("Input CSV is empty (no data rows)")
        
        csv_data = "\n".join(cleaned_lines)
        df = pd.read_csv(io.StringIO(csv_data))
        
        # Clean column headers
        df.columns = df.columns.str.strip()
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {input_path}")
    except pd.errors.ParserError as e:
        raise ValueError(f"Invalid CSV format: {e}")
    
    if df.empty:
        raise ValueError("Input CSV is empty (no data rows)")
    
    if 'close' not in df.columns:
        raise ValueError(f"Missing required column 'close'. Found: {list(df.columns)}")
    
    # Validate close column has numeric values
    try:
        df['close'] = pd.to_numeric(df['close'], errors='coerce')
    except Exception as e:
        raise ValueError(f"Failed to parse 'close' column as numeric: {e}")
    
    if df['close'].isna().all():
        raise ValueError("All 'close' values are NaN")
    
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int) -> pd.Series:
    """Compute rolling mean on close column."""
    return df['close'].rolling(window=window).mean()


def generate_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    # First window-1 rows: rolling_mean is NaN → signal = 0
    signal = (close > rolling_mean).astype(int)
    signal = signal.where(rolling_mean.notna(), 0)  # NaN rows → 0
    return signal


def compute_metrics(
    signal: pd.Series,
    rows_processed: int,
    latency_ms: float,
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Compute final metrics ensuring exact typing match with the prompt schema."""
    signal_rate = signal.mean()
    
    metrics = {
        "version": config['version'],
        "rows_processed": int(rows_processed),
        "metric": "signal_rate",
        "value": round(float(signal_rate), 4),
        "latency_ms": int(latency_ms),  # Strict Type Cast to Int
        "seed": config['seed'],
        "status": "success"
    }
    
    return metrics


def run_pipeline(
    input_path: str,
    config_path: str,
    output_path: str,
    log_file: str
) -> Tuple[bool, Dict[str, Any]]:
    """Execute the full pipeline with error handling. Returns (success, metrics)."""
    start_time = time.time()
    logger = setup_logging(log_file)
    config = None
    
    logger.info("=" * 60)
    logger.info("MLOps Batch Job Started")
    logger.info("=" * 60)
    
    try:
        # 1. Load config
        logger.info(f"Loading config from: {config_path}")
        config = load_and_validate_config(config_path)
        logger.info(f"Config loaded: seed={config['seed']}, window={config['window']}, version={config['version']}")
        
        # 2. Set seed for reproducibility
        np.random.seed(config['seed'])
        logger.info(f"Random seed set to {config['seed']}")
        
        # 3. Load data
        logger.info(f"Loading dataset from: {input_path}")
        df = load_and_validate_data(input_path)
        rows_processed = len(df)
        logger.info(f"Dataset loaded: {rows_processed} rows, columns: {list(df.columns)}")
        
        # 4. Compute rolling mean
        logger.info(f"Computing rolling mean (window={config['window']})")
        rolling_mean = compute_rolling_mean(df, config['window'])
        logger.info("Rolling mean computed successfully")
        
        # 5. Generate signal
        logger.info("Generating trading signal (close > rolling_mean)")
        signal = generate_signal(df['close'], rolling_mean)
        logger.info("Signal generated successfully")
        
        # 6. Compute metrics
        latency_ms = (time.time() - start_time) * 1000
        metrics = compute_metrics(signal, rows_processed, latency_ms, config)
        
        logger.info("=" * 60)
        logger.info("Pipeline Summary:")
        logger.info(f"  Rows processed: {metrics['rows_processed']}")
        logger.info(f"  Signal rate: {metrics['value']}")
        logger.info(f"  Latency: {metrics['latency_ms']} ms")
        logger.info(f"  Status: {metrics['status']}")
        logger.info("=" * 60)
        
        # 7. Write metrics
        logger.info(f"Writing metrics to: {output_path}")
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info("Metrics written successfully")
        
        # 8. Print pure JSON string directly to stdout (essential for standard Docker parsing pipelines)
        print(json.dumps(metrics, indent=2))
        
        logger.info("Job completed successfully")
        return True, metrics
    
    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        logger.exception(f"Error during pipeline execution: {e}")
        
        error_metrics = {
            "version": config.get('version', 'v1') if (config and isinstance(config, dict)) else 'v1',
            "status": "error",
            "error_message": str(e)
        }
        
        logger.info(f"Writing error metrics to: {output_path}")
        with open(output_path, 'w') as f:
            json.dump(error_metrics, f, indent=2)
        
        print(json.dumps(error_metrics, indent=2))
        logger.info("Job completed with errors")
        
        return False, error_metrics


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="MLOps Batch Job: Rolling Mean Signal Generation"
    )
    parser.add_argument('--input', type=str, required=True, help='Path to input CSV file')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--output', type=str, required=True, help='Path to output metrics JSON file')
    parser.add_argument('--log-file', type=str, required=True, help='Path to log file')
    
    args = parser.parse_args()
    
    success, _ = run_pipeline(
        input_path=args.input,
        config_path=args.config,
        output_path=args.output,
        log_file=args.log_file
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()