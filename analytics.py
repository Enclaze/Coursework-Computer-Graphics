from dataclasses import dataclass
import numpy as np
from config import BIOMES


@dataclass
class WorldMetrics:
    elapsed_ms: float
    grid_size: int
    water_percent: float
    land_percent: float
    mean_height: float
    mean_temp: float
    mean_moisture: float
    mean_slope: float
    active_rivers: int
    biome_distribution: list[tuple[str, float, str]]


class TerrainAnalyzer:

    @staticmethod
    def analyze(heightmap: np.ndarray, temp: np.ndarray, moisture: np.ndarray,
                biomes: np.ndarray, river_paths: list, sea_level: float,
                elapsed_ms: float) -> WorldMetrics:
        size = heightmap.shape[0]
        water_pct = float(np.mean(heightmap < sea_level) * 100.0)
        land_pct = 100.0 - water_pct

        gy, gx = np.gradient(heightmap)
        mean_slope = float(np.mean(np.hypot(gx, gy)))

        biome_stats = []
        for b_id, b_name, b_color in BIOMES:
            pct = float(np.mean(biomes == b_id) * 100.0)
            if pct > 0.05:
                biome_stats.append((b_name, pct, b_color))

        return WorldMetrics(
            elapsed_ms=elapsed_ms,
            grid_size=size,
            water_percent=water_pct,
            land_percent=land_pct,
            mean_height=float(np.mean(heightmap)),
            mean_temp=float(np.mean(temp)),
            mean_moisture=float(np.mean(moisture)),
            mean_slope=mean_slope,
            active_rivers=len(river_paths),
            biome_distribution=biome_stats
        )