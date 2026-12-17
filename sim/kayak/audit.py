"""Compare raw ONNX outputs with every target passed to the servo simulator."""

import numpy as np
from kayak import Kayak, PaddleCommands
from cycle_sensors import sensors


def audit():
    ride = Kayak()
    ride.reset()
    cmd = PaddleCommands(ride, 0.15, 0.025)
    advance = ride.step
    sent = []

    def record(targets):
        sent.append(targets.copy())
        advance(targets)

    ride.step = record
    memory = np.zeros(7)
    trace = []
    for tick in range(300):
        if tick == 100:
            cmd.speed, cmd.yaw = 0.0, -0.1
        if tick == 200:
            cmd.speed, cmd.yaw = -0.15, 0.05
        feedback = sensors(ride)
        # Zero every input other than the four IMU components read by the graph.
        feedback[[0, 3]] = 0
        feedback[6:] = 0
        inputs = dict(
            sensors=feedback,
            command=np.array([cmd.speed, cmd.yaw, cmd.mouth]),
            memory=memory,
        )
        cmd.step()
        targets, memory, estimates = ride.policy.run(None, inputs)
        np.testing.assert_array_equal(sent[tick], targets)
        np.testing.assert_array_equal(cmd.memory, memory)
        np.testing.assert_array_equal(cmd.estimates, estimates)
        trace.append(np.r_[targets, memory, ride.d.qpos])
    print(
        "300 ticks matched all 15 raw targets, memory and diagnostics using only IMU feedback."
    )
    return np.stack(trace)


if __name__ == "__main__":
    audit()
