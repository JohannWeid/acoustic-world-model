"""Measure the decay time (RT20 extrapolated to 60 dB) of simulated rooms for several wall absorptions.

    python scripts/rt60_demo.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.fdtd import Room, room_impulse_response  # noqa: E402
from awm.metrics import schroeder_rt60  # noqa: E402


if __name__ == "__main__":
    print("target RT60  measured RT60 [s]")
    for a in (0.2, 0.4, 0.6, 0.9):
        room = Room(rt60=a)
        h = room_impulse_response(room, (1.2, 1.5), (3.7, 2.6), duration=1.5)
        print(f"{a:10.1f}  {schroeder_rt60(h, room.fs):12.2f}")
