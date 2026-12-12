
#import matplotlib.pyplot as plt
import numpy as np
from hill_path import generate_data, find_peak_path
from surface import f

def plot_terrain_and_path(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, path: list[tuple[float, float]], start_point: tuple[float, float], title: str):
    """
    Plot filled contour of Z over (X, Y), and overlay the path.
    Marks start and end points.
    All labels/titles in English.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    # Filled contours
    levels = np.linspace(np.min(Z), np.max(Z), 24)
    cf = ax.contourf(X, Y, Z, levels=levels, cmap='terrain', alpha=0.6)
    cbar = fig.colorbar(cf, ax=ax, shrink=0.85, label='Altitude')

    # Contour lines
    cs = ax.contour(X, Y, Z, levels=levels, colors='black', linewidths=0.4, alpha=0.6)
    ax.clabel(cs, inline=True, fontsize=8, fmt='%.2f')

    # Path
    path_arr = np.array(path)
    ax.plot(path_arr[:, 0], path_arr[:, 1], '-', linewidth=1.0, color='blue', alpha=0.9, label='Path')
    ax.scatter(path_arr[:, 0], path_arr[:, 1], s=10, color='blue', alpha=0.5)

    # Start & end
    ax.scatter(start_point[0], start_point[1], s=50, c='green', marker='o', label='Start')
    end_point = (path_arr[-1, 0], path_arr[-1, 1])
    ax.scatter(end_point[0], end_point[1], s=50, c='red', marker='o', label='End')

    # Annotations
    ax.annotate(f"Start: {f(np.array(start_point[0]), np.array(start_point[1])):.2f}", (start_point[0], start_point[1]),
                textcoords="offset points", xytext=(5, 5), fontsize=9, color='black')
    ax.annotate(f"End: {f(np.array(end_point[0]), np.array(end_point[1])):.2f}", (end_point[0], end_point[1]),
                textcoords="offset points", xytext=(5, -15), fontsize=9, color='black')

    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def main():
    # Generate terrain data
    X, Y, Z = generate_data((-5.0, 5.0), (-5.0, 5.0), num_points=400)

    # Define start points
    start_points = [
        (-3.0, -1.0),
        (-1.0,  2.0),        
        (0.0,  0.0),
        (0.0,  2.0),
    ]
    step_size = 0.15
    max_steps = 400
    tol = 1e-6

    for i, sp in enumerate(start_points, start=1):
        path = find_peak_path(sp[0], sp[1], step_size, max_steps, tol)
        end_point = path[-1]
        print(f"Start point {i}: {sp}, Reached Peak at: ({end_point[0]:.2f}, {end_point[1]:.2f})")
        # Optionally plot for each
        #plot_title = f"Terrain & Path from Start {i}"
        #plot_terrain_and_path(X, Y, Z, path, sp, plot_title)

if __name__ == "__main__":
    main()
