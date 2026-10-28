"""
Isaac Sim actuator config — generated from SysID + URDF inertias.

Paste into your robot actuator configuration.
Delay must be handled separately (e.g. action delay in RL env).
"""

ACTUATOR_PARAMS = {
    # DOF 0: little_finger
    # ωn=8.17 rad/s, ζ=0.577, BW=1.3 Hz, delay=17.7ms
    # J_link=3.42e-05, J_armature=1.00e-02, J_total=1.00e-02
    0: {
        "stiffness": 0.669774,
        "damping":   0.094605,
        "armature":  0.010000,
    },
    # DOF 1: ring_finger
    # ωn=8.23 rad/s, ζ=0.591, BW=1.3 Hz, delay=19.1ms
    # J_link=5.12e-05, J_armature=1.00e-02, J_total=1.01e-02
    1: {
        "stiffness": 0.680795,
        "damping":   0.097776,
        "armature":  0.010000,
    },
    # DOF 2: middle_finger
    # ωn=8.31 rad/s, ζ=0.599, BW=1.3 Hz, delay=18.5ms
    # J_link=6.42e-05, J_armature=1.00e-02, J_total=1.01e-02
    2: {
        "stiffness": 0.694997,
        "damping":   0.100193,
        "armature":  0.010000,
    },
    # DOF 3: index_finger
    # ωn=8.18 rad/s, ζ=0.604, BW=1.3 Hz, delay=17.8ms
    # J_link=4.91e-05, J_armature=1.00e-02, J_total=1.00e-02
    3: {
        "stiffness": 0.672406,
        "damping":   0.099299,
        "armature":  0.010000,
    },
    # DOF 4: thumb_bend
    # ωn=16.18 rad/s, ζ=0.480, BW=2.6 Hz, delay=45.4ms
    # J_link=1.15e-04, J_armature=1.00e-02, J_total=1.01e-02
    4: {
        "stiffness": 2.648145,
        "damping":   0.157121,
        "armature":  0.010000,
    },
    # DOF 5: thumb_rotation
    # ωn=8.79 rad/s, ζ=0.564, BW=1.4 Hz, delay=15.1ms
    # J_link=1.29e-04, J_armature=1.00e-02, J_total=1.01e-02
    5: {
        "stiffness": 0.782625,
        "damping":   0.100432,
        "armature":  0.010000,
    },
}

# Transport delay per DOF (handle via action_delay in your RL env)
ACTION_DELAY = {
    0: 0.0177,  # little_finger
    1: 0.0191,  # ring_finger
    2: 0.0185,  # middle_finger
    3: 0.0178,  # index_finger
    4: 0.0454,  # thumb_bend
    5: 0.0151,  # thumb_rotation
}

# Domain randomization ranges (±percentage)
DR_RANGES = {
    0: {  # little_finger
        "stiffness_range": (0.535819, 0.803729),
        "damping_range":   (0.075684, 0.113525),
        "armature_range":  (0.008000, 0.012000),
    },
    1: {  # ring_finger
        "stiffness_range": (0.544636, 0.816954),
        "damping_range":   (0.078221, 0.117332),
        "armature_range":  (0.008000, 0.012000),
    },
    2: {  # middle_finger
        "stiffness_range": (0.555998, 0.833997),
        "damping_range":   (0.080155, 0.120232),
        "armature_range":  (0.008000, 0.012000),
    },
    3: {  # index_finger
        "stiffness_range": (0.537925, 0.806887),
        "damping_range":   (0.079439, 0.119159),
        "armature_range":  (0.008000, 0.012000),
    },
    4: {  # thumb_bend
        "stiffness_range": (1.853701, 3.442588),
        "damping_range":   (0.109985, 0.204257),
        "armature_range":  (0.007000, 0.013000),
    },
    5: {  # thumb_rotation
        "stiffness_range": (0.547838, 1.017413),
        "damping_range":   (0.070303, 0.130562),
        "armature_range":  (0.007000, 0.013000),
    },
}
