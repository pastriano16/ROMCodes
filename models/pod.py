import numpy as np

class POD:
    def __init__(self, r=None, energy_thresh=None):
        """
        r: number of modes to keep
        energy_thresh: alternatively, keep modes capturing this fraction of energy (e.g. 0.99)
        """
        self.r = r
        self.energy_thresh = energy_thresh

        self.mean = None
        self.modes = None
        self.singular_values = None

    def basis_decomp(self, u, v):
        """
        u, v: arrays of shape (nt, nx, ny)
        """

        nt, nx, ny = u.shape

        u_flat = u.reshape(nt, -1)
        v_flat = v.reshape(nt, -1)
        X = np.concatenate([u_flat, v_flat], axis=1) 

        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        Xc = X_centered.T 
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

        # Energy
        energy = S**2 / np.sum(S**2)

        if self.energy_thresh is not None:
            cumulative_energy = np.cumsum(energy)
            r = np.searchsorted(cumulative_energy, self.energy_thresh) + 1
        else:
            r = self.r

        print(f"Selected modes: {r}")

        self.modes = U[:, :r]
        self.singular_values = S[:r]

        # Store shape for reconstruction
        self.nx = nx
        self.ny = ny

    def modal_coefficients(self, u, v):
        nt = u.shape[0]

        u_flat = u.reshape(nt, -1)
        v_flat = v.reshape(nt, -1)

        X = np.concatenate([u_flat, v_flat], axis=1)
        X_centered = X - self.mean

        coeffs = X_centered @ self.modes
        return coeffs

    def recreate_flow(self, coeffs):
        X_rec = coeffs @ self.modes.T + self.mean  # (nt, 2N)

        # Split back into u and v
        N = self.nx * self.ny

        u_rec = X_rec[:, :N].reshape(-1, self.nx, self.ny)
        v_rec = X_rec[:, N:].reshape(-1, self.nx, self.ny)

        return u_rec, v_rec
