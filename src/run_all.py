"""Run the full pipeline in order: bronze -> silver -> gold -> train -> decision -> monitor."""
import subprocess, sys
for step in ["ingest_bronze", "silver_flights", "gold_connections", "train", "decision", "monitor"]:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, "-W", "ignore", f"src/{step}.py"], check=True)
