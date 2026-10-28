"""Isaac Sim actuator parameters — paste into your robot config."""

# Method: cmaes
# armature = J_identified. Subtract URDF link inertia if needed.

ACTUATOR_PARAMS = {
    # DOF 0: little_finger  (wn=8.2 rad/s, zeta=0.577, BW=1.3 Hz)
    0: {
        "stiffness": 328.3340,
        "damping":   46.3381,
        "armature":  4.910819,
        "friction":  0.000000,
    },
    # DOF 1: ring_finger  (wn=8.2 rad/s, zeta=0.594, BW=1.3 Hz)
    1: {
        "stiffness": 334.8304,
        "damping":   48.3256,
        "armature":  4.948256,
        "friction":  0.000000,
    },
    # DOF 2: middle_finger  (wn=8.3 rad/s, zeta=0.598, BW=1.3 Hz)
    2: {
        "stiffness": 346.8637,
        "damping":   49.9317,
        "armature":  5.024397,
        "friction":  0.000000,
    },
    # DOF 3: index_finger  (wn=8.2 rad/s, zeta=0.611, BW=1.3 Hz)
    3: {
        "stiffness": 328.4484,
        "damping":   49.0752,
        "armature":  4.903288,
        "friction":  0.000000,
    },
    # DOF 4: thumb_bend  (wn=16.2 rad/s, zeta=0.480, BW=2.6 Hz)
    4: {
        "stiffness": 499.8433,
        "damping":   29.6297,
        "armature":  1.908139,
        "friction":  0.039157,
    },
    # DOF 5: thumb_rotation  (wn=8.8 rad/s, zeta=0.564, BW=1.4 Hz)
    5: {
        "stiffness": 386.6968,
        "damping":   49.5990,
        "armature":  5.006465,
        "friction":  0.016461,
    },
}
