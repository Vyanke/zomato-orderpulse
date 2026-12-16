"""Vectorized Haversine distance computation in NumPy."""

import numpy as np
import numpy.typing as npt

EARTH_RADIUS_KM = 6371.0

def haversine_km(
    lat1: npt.NDArray[np.floating],
    lon1: npt.NDArray[np.floating],
    lat2: npt.NDArray[np.floating],
    lon2: npt.NDArray[np.floating],
) -> npt.NDArray[np.float32]:
    phi1 = np.radians(lat1.astype(np.float64))
    phi2 = np.radians(lat2.astype(np.float64))
    dphi = np.radians((lat2 - lat1).astype(np.float64))
    dlambda = np.radians((lon2 - lon1).astype(np.float64))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * (np.sin(dlambda / 2.0) ** 2)
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return (EARTH_RADIUS_KM * c).astype(np.float32)
