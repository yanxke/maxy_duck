"""Run the three preview maneuvers without a display."""

import numpy as np
from evaluate_kayak import check_inputs, release, run

if __name__ == "__main__":
    check_inputs()
    release()
    for speed, yaw in [(0, 0.10), (0.15, 0.0), (-0.15, 0.0)]:
        _, _, distance, _, turn, gap, shift, *wet = run((0, [(12, speed, yaw)]))[0]
        print(
            f"Request {speed:+.2f} m/s {yaw:+.3f} rad/s | travel {distance:.3f} m | turn {np.degrees(turn):.1f} deg | peak grip offset {gap:.2f} mm | seat shift {shift:.2f} mm"
        )

