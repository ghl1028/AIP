
import numpy as np
from surface import f

def generate_data(x_range: tuple[float, float], y_range: tuple[float, float], num_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a grid of points over x_range and y_range, evaluate f on that grid.

    Parameters:
        x_range: (xmin, xmax)
        y_range: (ymin, ymax)
        num_points: number of points along each axis (grid is num_points x num_points)

    Returns:
        X: 2D numpy array of x coordinates
        Y: 2D numpy array of y coordinates
        Z: 2D numpy array of altitude values f(X, Y)
    """
    xmin, xmax = x_range
    ymin, ymax = y_range
    xs = np.linspace(xmin, xmax, num_points)
    ys = np.linspace(ymin, ymax, num_points)
    X, Y = np.meshgrid(xs, ys)
    Z = f(X, Y)
    return X, Y, Z

def find_peak_path(start_x: float, start_y: float, step_size: float, max_steps: int, tol: float = 1e-6) -> list[tuple[float, float]]:
    """
    Starting from (start_x, start_y), move in the direction where altitude increases the most,
    among the 8 neighbors (up/down/left/right and diagonals), stepping by step_size.
    Stop when no neighbor has altitude higher by at least tol, or max_steps is reached.

    Parameters:
        start_x: x-coordinate of start
        start_y: y-coordinate of start
        step_size: movement distance in each step
        max_steps: maximum allowed steps
        tol: minimum altitude difference to consider moving

    Returns:
        path: a list of (x, y) positions visited, including starting position and final position
    """
    path = [(start_x, start_y)]
    # current_x, current_y -> current_z
    cx, cy = start_x, start_y
    cz     = float(f(np.array(cx), np.array(cy)))

    # offsets for 8 neighbors
    dirs = [
        ( 1,  0), (-1,  0), ( 0,  1), ( 0, -1),
        ( 1,  1), ( 1, -1), (-1,  1), (-1, -1),
    ]

    for _ in range(max_steps):
        best_x, best_y, best_z = cx, cy, cz
        for dx, dy in dirs:
            nx = cx + dx * step_size
            ny = cy + dy * step_size
            nz = float(f(np.array(nx), np.array(ny)))
            if nz > best_z:
                best_x, best_y, best_z = nx, ny, nz

        if best_z > cz + tol:
            cx, cy, cz = best_x, best_y, best_z
            path.append((best_x, best_y))
                    
    
    return path
