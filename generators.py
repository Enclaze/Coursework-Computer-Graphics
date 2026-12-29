import numpy as np


class TerrainGenerator:

    @staticmethod
    def _fade(t: np.ndarray) -> np.ndarray:
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    @staticmethod
    def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        return a + t * (b - a)

    @staticmethod
    def normalize(array: np.ndarray) -> np.ndarray:
        min_val = np.min(array)
        max_val = np.max(array)
        if np.isclose(max_val, min_val):
            return np.zeros_like(array)
        return (array - min_val) / (max_val - min_val)

    @classmethod
    def perlin_noise_2d(cls, shape: tuple[int, int], scale: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)

        p = np.arange(256, dtype=int)
        rng.shuffle(p)
        p = np.stack([p, p]).flatten()

        y_idx, x_idx = np.indices(shape)
        x = x_idx / max(scale, 1.0)
        y = y_idx / max(scale, 1.0)

        xi = x.astype(int) & 255
        yi = y.astype(int) & 255

        xf = x - np.floor(x)
        yf = y - np.floor(y)

        u = cls._fade(xf)
        v = cls._fade(yf)

        aa = p[p[xi] + yi]
        ab = p[p[xi] + yi + 1]
        ba = p[p[xi + 1] + yi]
        bb = p[p[xi + 1] + yi + 1]

        def grad(hash_val: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
            h = hash_val & 7
            u_vec = np.where(h < 4, dx, dy)
            v_vec = np.where(h < 4, dy, dx)
            return np.where(h & 1, -u_vec, u_vec) + np.where(h & 2, -2.0 * v_vec, 2.0 * v_vec)

        n00 = grad(aa, xf, yf)
        n01 = grad(ab, xf, yf - 1.0)
        n10 = grad(ba, xf - 1.0, yf)
        n11 = grad(bb, xf - 1.0, yf - 1.0)

        x1 = cls._lerp(n00, n10, u)
        x2 = cls._lerp(n01, n11, u)
        return cls._lerp(x1, x2, v)

    @classmethod
    def generate_fbm(cls, size: int, scale: float, octaves: int,
                     persistence: float, lacunarity: float, seed: int) -> np.ndarray:
        heightmap = np.zeros((size, size), dtype=np.float64)
        amplitude = 1.0
        frequency = 1.0

        for i in range(octaves):
            layer_scale = max(scale / frequency, 1.0)
            noise = cls.perlin_noise_2d((size, size), layer_scale, seed + i * 101)
            heightmap += noise * amplitude
            amplitude *= persistence
            frequency *= lacunarity

        return cls.normalize(heightmap)

    @classmethod
    def generate_diamond_square(cls, size: int, roughness: float, seed: int) -> np.ndarray:
        n = int(np.ceil(np.log2(size - 1)))
        ds_size = (1 << n) + 1

        rng = np.random.default_rng(seed)
        grid = np.zeros((ds_size, ds_size), dtype=np.float64)

        grid[0, 0] = rng.uniform(-1.0, 1.0)
        grid[0, -1] = rng.uniform(-1.0, 1.0)
        grid[-1, 0] = rng.uniform(-1.0, 1.0)
        grid[-1, -1] = rng.uniform(-1.0, 1.0)

        step = ds_size - 1
        spread = 1.0

        while step > 1:
            half = step // 2

            y, x = np.mgrid[half:ds_size:step, half:ds_size:step]
            avg = 0.25 * (
                grid[y - half, x - half] +
                grid[y - half, x + half] +
                grid[y + half, x - half] +
                grid[y + half, x + half]
            )
            grid[y, x] = avg + rng.uniform(-spread, spread, size=avg.shape)

            for r in range(0, ds_size, half):
                c_start = half if (r // half) % 2 == 0 else 0
                for c in range(c_start, ds_size, step):
                    vals = []
                    if r >= half: vals.append(grid[r - half, c])
                    if r + half < ds_size: vals.append(grid[r + half, c])
                    if c >= half: vals.append(grid[r, c - half])
                    if c + half < ds_size: vals.append(grid[r, c + half])
                    grid[r, c] = np.mean(vals) + rng.uniform(-spread, spread)

            step = half
            spread *= (2.0 ** -roughness)

        return cls.normalize(grid[:size, :size])