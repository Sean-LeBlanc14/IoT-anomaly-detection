"""Run the live-lab self test (feature math, PCAP parsing, scoring) as part of pytest."""

import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent / "experiments" / "live_packet_lab"


def test_live_packet_lab_self_test():
    done = subprocess.run([sys.executable, "self_test.py"], cwd=LAB,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "PASS" in done.stdout
