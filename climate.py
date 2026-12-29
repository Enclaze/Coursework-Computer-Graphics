import numpy as np
from generators import TerrainGenerator


class ClimateModel:

    @staticmethod
    def generate_temperature(heightmap: np.ndarray, sea_level: float,
                             lapse_rate: float, seed: int) -> np.ndarray:
        size = heightmap.shape[0]
        rng = np.random.default_rng(seed + 303)

        y_norm, x_norm = np.mgrid[-1.0:1.0:complex(0, size), -1.0:1.0:complex(0, size)]

        warp_x = TerrainGenerator.perlin_noise_2d((size, size), size * 0.45, seed + 510)
        warp_y = TerrainGenerator.perlin_noise_2d((size, size), size * 0.45, seed + 520)
        xw = x_norm + 0.35 * warp_x
        yw = y_norm + 0.35 * warp_y

        angle = rng.uniform(0.0, 2.0 * np.pi)
        proj = xw * np.cos(angle) + yw * np.sin(angle)

        mode = int(rng.integers(0, 3))
        if mode == 0:
            base_lat = 0.5 + 0.42 * proj
        elif mode == 1:
            offset = rng.uniform(-0.45, 0.45)
            steepness = rng.uniform(0.65, 1.15)
            base_lat = 1.0 - np.abs(proj - offset) * steepness
        else:
            base_lat = 0.5 + 0.25 * proj

        base_lat = np.clip(base_lat, 0.0, 1.0)

        thermal_noise = TerrainGenerator.generate_fbm(
            size=size, scale=size * 0.30, octaves=4,
            persistence=0.55, lacunarity=2.0, seed=seed + 550
        )

        regional_bias = rng.uniform(-0.10, 0.12)

        altitude_above_sea = np.maximum(0.0, heightmap - sea_level) / max(1.0 - sea_level, 0.01)

        temp = (
            0.52 * base_lat
            + 0.48 * thermal_noise
            + regional_bias
            - lapse_rate * (altitude_above_sea ** 1.15)
        )
        return np.clip(temp, 0.0, 1.0)

    @staticmethod
    def generate_moisture(heightmap: np.ndarray, sea_level: float,
                          river_mask: np.ndarray, seed: int) -> np.ndarray:
        size = heightmap.shape[0]
        base_moisture = TerrainGenerator.generate_fbm(
            size=size, scale=size * 0.28, octaves=4,
            persistence=0.55, lacunarity=2.0, seed=seed + 900
        )

        water_bonus = np.where(heightmap < sea_level, 0.35, 0.0)
        river_bonus = np.where(river_mask > 0, 0.25, 0.0)

        moisture = base_moisture + water_bonus + river_bonus
        return np.clip(moisture, 0.0, 1.0)

    @staticmethod
    def classify_biomes(heightmap: np.ndarray, temp: np.ndarray,
                        moisture: np.ndarray, sea_level: float,
                        river_mask: np.ndarray | None = None) -> np.ndarray:
        biomes = np.zeros_like(heightmap, dtype=int)
        rel_h = (heightmap - sea_level) / max(1.0 - sea_level, 0.01)

        biomes[heightmap < sea_level * 0.82] = 0
        biomes[(heightmap >= sea_level * 0.82) & (heightmap < sea_level)] = 1

        land = heightmap >= sea_level

        beach_mask = land & (rel_h < 0.055) & (temp >= 0.22)
        biomes[beach_mask] = 2

        main_land = land & (~beach_mask) & (rel_h < 0.68)

        hot = main_land & (temp >= 0.62)
        biomes[hot & (moisture < 0.33)] = 3
        biomes[hot & (moisture >= 0.33) & (moisture < 0.62)] = 4
        biomes[hot & (moisture >= 0.62)] = 5

        temperate = main_land & (temp >= 0.30) & (temp < 0.62)
        biomes[temperate & (moisture < 0.35)] = 6
        biomes[temperate & (moisture >= 0.35) & (moisture < 0.65)] = 7
        biomes[temperate & (moisture >= 0.65)] = 8

        cold = main_land & (temp < 0.30)
        biomes[cold & (temp >= 0.14)] = 9
        biomes[cold & (temp < 0.14)] = 11

        mountains = land & (rel_h >= 0.68) & (rel_h < 0.85)
        peaks = land & (rel_h >= 0.85)
        biomes[mountains] = np.where(temp[mountains] < 0.18, 11, 10)
        biomes[peaks] = 11

        if river_mask is not None:
            biomes[land & (river_mask > 0)] = 12

        return biomes