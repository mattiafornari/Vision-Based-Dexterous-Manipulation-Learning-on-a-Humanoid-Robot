"""Isaac Sim actuator parameters — paste into your robot config."""

# Method: grid
# armature = J_identified. Subtract URDF link inertia if needed.

ACTUATOR_PARAMS = {
    # DOF 0: little_finger  (wn=8.2 rad/s, zeta=0.582, BW=1.3 Hz)
    0: {
        "stiffness": 347.0918,
        "damping":   48.9797,
        "armature":  5.102286,
        "friction":  0.000000,
    },
    # DOF 1: ring_finger  (wn=7.9 rad/s, zeta=0.572, BW=1.3 Hz)
    1: {
        "stiffness": 347.0918,
        "damping":   50.0000,
        "armature":  5.510429,
        "friction":  0.381180,
    },
    # DOF 2: middle_finger  (wn=7.9 rad/s, zeta=0.572, BW=1.3 Hz)
    2: {
        "stiffness": 347.0918,
        "damping":   50.0000,
        "armature":  5.510429,
        "friction":  0.000000,
    },
    # DOF 3: index_finger  (wn=8.2 rad/s, zeta=0.612, BW=1.3 Hz)
    3: {
        "stiffness": 285.9286,
        "damping":   42.8579,
        "armature":  4.286000,
        "friction":  0.381180,
    },
    # DOF 4: thumb_bend  (wn=10.1 rad/s, zeta=0.433, BW=1.6 Hz)
    4: {
        "stiffness": 500.0000,
        "damping":   42.8579,
        "armature":  4.898214,
        "friction":  0.217293,
    },
    # DOF 5: thumb_rotation  (wn=8.9 rad/s, zeta=0.577, BW=1.4 Hz)
    5: {
        "stiffness": 245.1531,
        "damping":   31.6345,
        "armature":  3.061571,
        "friction":  0.000000,
    },
}
