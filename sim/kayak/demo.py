"""Run the continuous preview without a display."""

import numpy as np
from evaluate_kayak import check_inputs, release, run

PROGRAM = [(12, 0, 0.10), (12, 0.15, 0.0), (12, -0.15, 0.0)]

if __name__ == "__main__":
    check_inputs()
    release()
    for speed, yaw, distance, _, turn, gap, shift, *wet in run((0, PROGRAM)):
        print(
            f"Request {speed:+.2f} m/s {yaw:+.3f} rad/s | travel {distance:.3f} m | turn {np.degrees(turn):.1f} deg | peak grip offset {gap:.2f} mm | seat shift {shift:.2f} mm"
        )

