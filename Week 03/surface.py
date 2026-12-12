
import numpy as np

def f(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Terrain Objective Function.
    
    This function models a 2D surface with several peaks (positive Gaussian bumps),
    valleys (negative Gaussian bumps), and periodic variation.

    Parameters:
        x: float or np.ndarray
        y: float or np.ndarray

    Returns:
        z: altitude value(s) at position (x, y)
    """
    # Peaks: (center_x, center_y, amplitude, sigma_x, sigma_y)
    peaks = [
        (2.0,  2.2, 1.0, 0.4, 0.8),
        (-2.3, -1.8, 0.8, 0.6, 1.2),
        (1.0, -2.0, 0.7, 0.7, 0.5),
        (-3.0,  2.5, 0.5, 1.0, 0.6),
    ]
    
    # Valleys: same form, but subtracted
    valleys = [
        (0.8,  0.0, 0.5, 0.5, 0.7),
        (-0.5, 1.2, 0.4, 0.8, 0.8),
    ]
    
    # Start with flat surface
    z = np.zeros_like(x, dtype=float)

    # Add Gaussian peaks
    for cx, cy, amp, sx, sy in peaks:
        z += amp * np.exp(-(((x - cx) ** 2) / (2 * sx ** 2) + ((y - cy) ** 2) / (2 * sy ** 2)))

    # Subtract Gaussian valleys
    for cx, cy, amp, sx, sy in valleys:
        z -= amp * np.exp(-(((x - cx) ** 2) / (2 * sx ** 2) + ((y - cy) ** 2) / (2 * sy ** 2)))

    # Add small periodic variation
    z += 0.1 * np.sin(1.2 * x) * np.cos(0.8 * y)

    return z
