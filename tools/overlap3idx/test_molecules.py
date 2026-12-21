import numpy as np

ANGSTROM_TO_BOHR = 1.8897259886

# Small distorted test molecules (angstrom); geometries are arbitrary, only used for integral checks.
MOLECULES = {
    "CONFHH": (
        [6, 8, 7, 9, 1, 1],
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [-0.7, 1.15, 0.1], [-0.7, -1.1, -0.2], [-0.3, 2.0, 0.4], [-1.7, 1.1, -0.1]],
    ),
    "H2O": ([8, 1, 1], [[0.0, 0.0, 0.1], [0.76, 0.0, -0.45], [-0.8, 0.1, -0.5]]),
    "SPClHH": (
        [16, 15, 17, 1, 1],
        [[0.0, 0.0, 0.0], [2.1, 0.0, 0.1], [-0.6, 1.9, 0.2], [-0.3, -0.6, 1.2], [2.5, 1.3, 0.3]],
    ),
}


def random_rotation(seed=0):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def molecules_bohr(rotation_seed=0):
    """Each molecule and a rotated copy of it, coordinates in bohr."""
    rot = random_rotation(rotation_seed)
    out = {}
    for name, (z, xyz) in MOLECULES.items():
        xyz = np.array(xyz) * ANGSTROM_TO_BOHR
        out[name] = (np.array(z), xyz)
        out[name + "_rot"] = (np.array(z), xyz @ rot.T)
    return out
