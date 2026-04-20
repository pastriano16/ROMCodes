import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def velocity_animation(u, v, u_rec, v_rec, meta, nt, title1, title2, interval=1):

    # Normalize magnitude
    norm_mag = np.sqrt(u**2 + v**2) / meta["vel_in"]
    norm_mag_rec = np.sqrt(u_rec**2 + v_rec**2) / meta["vel_in"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax1, ax2 = axes

    im1 = ax1.imshow(norm_mag[0], origin="lower", vmin=0, vmax=1)
    im2 = ax2.imshow(norm_mag_rec[0], origin="lower", vmin=0, vmax=1)

    ax1.set_title(title1)
    ax2.set_title(title2)

    def update(frame):
        im1.set_array(norm_mag[frame])
        im2.set_array(norm_mag_rec[frame])
        return [im1, im2]

    ani = FuncAnimation(
        fig,
        update,
        frames=nt,
        interval=interval
    )

    plt.tight_layout()
    plt.show()
    return ani
