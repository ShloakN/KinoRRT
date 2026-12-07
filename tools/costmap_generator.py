from matplotlib import pyplot as plt
import numpy as np
np.set_printoptions(threshold=5000)

def draw_polygon(n, m, points, fill_value=10, init_value=1000):
    """
    Create an n x m array filled with init_value, then fill any polygon (3+ vertices)
    defined by points in cyclic order.

    Parameters:
        n, m         : int
            Dimensions of the output array.
        points       : list of tuples (row, col)
            Polygon vertices in cyclic order.
        fill_value   : int
            Value to fill inside polygon.
        init_value   : int
            Background value.

    Returns:
        arr : ndarray
            Array with polygon interior filled.
    """
    arr = np.full((n, m), init_value, dtype=int)
    pts = np.array(points)

    rows = pts[:,0]
    cols = pts[:,1]

    rmin, rmax = rows.min(), rows.max()

    for y in range(rmin, rmax+1):
        intersections = []

        for i in range(len(pts)):
            r1, c1 = pts[i]
            r2, c2 = pts[(i+1) % len(pts)]  # next vertex → wrap around

            # Check if scanline intersects this edge
            if (r1 <= y <= r2) or (r2 <= y <= r1):

                # Avoid division by zero on horizontal edges
                if r1 == r2:
                    intersections.extend([c1, c2])
                else:
                    # Linear interpolation to find intersection column (X-coord)
                    t = (y - r1) / (r2 - r1)
                    x = c1 + t * (c2 - c1)
                    intersections.append(x)

        intersections.sort()

        # Fill between intersection pairs
        for x1, x2 in zip(intersections[::2], intersections[1::2]):
            cmin, cmax = int(np.ceil(x1)), int(np.floor(x2))
            arr[y, cmin:cmax+1] = fill_value

    return arr

def show(cost_map):
    plt.figure(figsize=(6, 6))

    plt.imshow(
        cost_map,
        origin='lower',
        vmax = 1e4,
        extent=[0, 60,
                0, 60],
        cmap='Greys',       
        alpha=1
    )
    plt.show()


if __name__ == '__main__':

    n, m = 60, 60

    # Pentagon example
    points = [(8, 0), (25,5), (35, 10),(45, 20),(53, 40), (45, 55),(37, 35),(30, 26), (3, 15)] # (y, x)

    array = draw_polygon(n, m, points)
    #print(repr(array))
    show(array)