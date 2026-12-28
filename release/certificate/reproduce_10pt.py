"""Rebuild both ten-point certificates from the stated arc fractions and verify them."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def run(script, argument):
    subprocess.run([sys.executable, str(HERE / script), argument], cwd=HERE, check=True)


if __name__ == "__main__":
    run("geom_bounds.py", "10pt")
    run("interval_verify.py", "certificate_10pt_bounds.json")
    run("make_certificate.py", "10pt")
    run("verify_certificate.py", "certificate_10pt.json")
