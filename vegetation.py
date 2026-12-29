from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PlantSpec:
    plant_id: int
    name_en: str
    name_ru: str
    min_dist: int
    crown_radius: int
    shape: str 
    min_height_m: float
    max_height_m: float
    highlight_hex: str
    color_hex: str
    border_hex: str


BIOME_PLANTS: dict[int, PlantSpec] = {
    3: PlantSpec(
        plant_id=1, name_en="Cactus", name_ru="Кактус",
        min_dist=16, crown_radius=1, shape="cactus", min_height_m=2.0, max_height_m=6.5,
        highlight_hex="#80ffdb", color_hex="#06d6a0", border_hex="#073b4c"
    ),
    4: PlantSpec(
        plant_id=2, name_en="Umbrella Acacia", name_ru="Зонтичная акация",
        min_dist=14, crown_radius=2, shape="umbrella", min_height_m=6.0, max_height_m=15.0,
        highlight_hex="#ffbf69", color_hex="#ff9f1c", border_hex="#9b2226"
    ),
    5: PlantSpec(
        plant_id=3, name_en="Tropical Kapok", name_ru="Тропический капок",
        min_dist=4, crown_radius=3, shape="circle", min_height_m=24.0, max_height_m=48.0,
        highlight_hex="#80ed99", color_hex="#38b000", border_hex="#004b23"
    ),
    6: PlantSpec(
        plant_id=4, name_en="Steppe Shrub", name_ru="Степной кустарник",
        min_dist=10, crown_radius=1, shape="cluster", min_height_m=0.8, max_height_m=2.5,
        highlight_hex="#fefae0", color_hex="#ccd5ae", border_hex="#6c584c"
    ),
    7: PlantSpec(
        plant_id=5, name_en="Broadleaf Oak", name_ru="Широколиственный дуб",
        min_dist=7, crown_radius=2, shape="circle", min_height_m=12.0, max_height_m=26.0,
        highlight_hex="#d4d700", color_hex="#55a630", border_hex="#1b4332"
    ),
    8: PlantSpec(
        plant_id=6, name_en="Boreal Spruce", name_ru="Сибирская ель",
        min_dist=5, crown_radius=2, shape="star", min_height_m=15.0, max_height_m=32.0,
        highlight_hex="#90e0ef", color_hex="#0096c7", border_hex="#03045e"
    ),
    9: PlantSpec(
        plant_id=7, name_en="Dwarf Birch", name_ru="Карликовая береза",
        min_dist=12, crown_radius=1, shape="cross", min_height_m=0.3, max_height_m=1.4,
        highlight_hex="#ffccd5", color_hex="#c77dff", border_hex="#5a189a"
    ),
}

PLANT_LOOKUP: dict[int, PlantSpec] = {spec.plant_id: spec for spec in BIOME_PLANTS.values()}


class VegetationModel:

    @classmethod
    def generate_vegetation(
        cls,
        biomes: np.ndarray,
        moisture: np.ndarray,
        density_scale: float,
        seed: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:

        size = biomes.shape[0]
        plant_id_map = np.zeros((size, size), dtype=np.int32)
        plant_height_map = np.zeros((size, size), dtype=np.float32)
        canopy_rgba = np.zeros((size, size, 4), dtype=np.float32)

        poisson_layer_rgb = cls._create_analytical_background(biomes)

        if density_scale <= 0.05:
            return plant_id_map, plant_height_map, canopy_rgba, poisson_layer_rgb, 0

        rng = np.random.default_rng(seed + 1337)

        yy, xx = np.mgrid[3:size - 3, 3:size - 3]
        coords = np.column_stack((yy.ravel(), xx.ravel()))
        rng.shuffle(coords)

        occupied = np.zeros((size, size), dtype=bool)
        accepted_trees: list[tuple[int, int, PlantSpec, float, int]] = []

        for cy, cx in coords:
            if occupied[cy, cx]:
                continue

            b_id = int(biomes[cy, cx])
            spec = BIOME_PLANTS.get(b_id)
            if spec is None:
                continue

            eff_dist = max(2, int(np.round(spec.min_dist / density_scale)))

            y0 = max(0, cy - eff_dist)
            y1 = min(size, cy + eff_dist + 1)
            x0 = max(0, cx - eff_dist)
            x1 = min(size, cx + eff_dist + 1)

            sub_y, sub_x = np.ogrid[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
            disk_sq = sub_y * sub_y + sub_x * sub_x
            occupied[y0:y1, x0:x1] |= (disk_sq <= eff_dist * eff_dist)

            local_m = float(moisture[cy, cx])
            height_factor = np.clip(0.35 + 0.45 * local_m + rng.uniform(-0.15, 0.20), 0.0, 1.0)
            plant_h = spec.min_height_m + height_factor * (spec.max_height_m - spec.min_height_m)

            accepted_trees.append((int(cy), int(cx), spec, float(plant_h), eff_dist))

        for cy, cx, spec, _, eff_dist in accepted_trees:
            cls._draw_poisson_disk(cy, cx, eff_dist, spec, biomes, poisson_layer_rgb)

        for cy, cx, spec, plant_h, _ in accepted_trees:
            cls._stamp_crown(
                cy, cx, spec, plant_h, biomes,
                plant_id_map, plant_height_map, canopy_rgba, poisson_layer_rgb
            )

        return plant_id_map, plant_height_map, canopy_rgba, poisson_layer_rgb, len(accepted_trees)

    @staticmethod
    def _create_analytical_background(biomes: np.ndarray) -> np.ndarray:
        size = biomes.shape[0]
        bg = np.zeros((size, size, 3), dtype=np.float32)

        water_mask = np.isin(biomes, [0, 1, 12])
        bg[water_mask] = (0.06, 0.13, 0.20)
        bg[~water_mask] = (0.15, 0.18, 0.16)

        biome_tints = {
            3: (0.28, 0.22, 0.15),  # Desert
            4: (0.24, 0.21, 0.15),  # Savanna
            5: (0.10, 0.20, 0.14),  # Jungle
            7: (0.14, 0.22, 0.16),  # Temperate
            8: (0.11, 0.19, 0.20),  # Taiga
            9: (0.20, 0.19, 0.23),  # Tundra
            10: (0.22, 0.22, 0.22), # Mountains
            11: (0.32, 0.34, 0.36), # Snow
        }
        for b_id, rgb in biome_tints.items():
            bg[biomes == b_id] = rgb

        return bg

    @classmethod
    def _draw_poisson_disk(
        cls, cy: int, cx: int, radius: int, spec: PlantSpec,
        biomes: np.ndarray, poisson_rgb: np.ndarray
    ):
        size = biomes.shape[0]
        vis_r = max(2, int(radius * 0.65))
        y0, y1 = max(0, cy - vis_r), min(size, cy + vis_r + 1)
        x0, x1 = max(0, cx - vis_r), min(size, cx + vis_r + 1)

        sub_y, sub_x = np.ogrid[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
        dist_sq = sub_y * sub_y + sub_x * sub_x

        land_sub = ~np.isin(biomes[y0:y1, x0:x1], [0, 1, 12])
        fill_mask = (dist_sq <= vis_r * vis_r) & land_sub
        ring_mask = (dist_sq >= (vis_r - 1) ** 2) & (dist_sq <= vis_r * vis_r) & land_sub

        c_rgb = np.array(cls._hex_to_rgba(spec.color_hex)[:3], dtype=np.float32)

        poisson_rgb[y0:y1, x0:x1][fill_mask] = (
            0.78 * poisson_rgb[y0:y1, x0:x1][fill_mask] + 0.22 * c_rgb
        )
        poisson_rgb[y0:y1, x0:x1][ring_mask] = (
            0.45 * poisson_rgb[y0:y1, x0:x1][ring_mask] + 0.55 * c_rgb
        )

    @staticmethod
    def _hex_to_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
        h = hex_str.lstrip("#")
        return (
            int(h[0:2], 16) / 255.0,
            int(h[2:4], 16) / 255.0,
            int(h[4:6], 16) / 255.0,
            alpha
        )

    @staticmethod
    def _in_shape(dy: int, dx: int, r: int, shape: str) -> bool:
        dist_sq = dy * dy + dx * dx
        if shape == "circle":
            return dist_sq <= (r * r + 1)
        elif shape == "star":
            return (dy == 0 or dx == 0 or abs(dy) == abs(dx)) and dist_sq <= (r * r + 1)
        elif shape == "umbrella":
            return abs(dx) <= r and abs(dy) <= 1 and (abs(dx) + abs(dy) <= r + 1)
        elif shape == "cactus":
            return (dx == 0 and abs(dy) <= 1) or (dy == 0 and abs(dx) <= 1)
        elif shape == "cluster":
            return (dy == 0 and dx == 0) or (abs(dy) == 1 and abs(dx) == 1 and dy <= 0)
        else:
            return abs(dy) + abs(dx) <= 1

    @classmethod
    def _stamp_crown(
        cls,
        cy: int,
        cx: int,
        spec: PlantSpec,
        plant_h: float,
        biomes: np.ndarray,
        plant_id_map: np.ndarray,
        plant_height_map: np.ndarray,
        canopy_rgba: np.ndarray,
        poisson_rgb: np.ndarray
    ):
        size = biomes.shape[0]
        r = spec.crown_radius
        hi_rgba = cls._hex_to_rgba(spec.highlight_hex, 1.0)
        core_rgba = cls._hex_to_rgba(spec.color_hex, 0.96)
        edge_rgba = cls._hex_to_rgba(spec.border_hex, 0.92)

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ny, nx = cy + dy, cx + dx
                if not (0 <= ny < size and 0 <= nx < size):
                    continue
                if not cls._in_shape(dy, dx, r, spec.shape):
                    continue

                target_biome = int(biomes[ny, nx])
                if target_biome in (0, 1, 12):
                    continue

                dist_sq = dy * dy + dx * dx
                plant_id_map[ny, nx] = spec.plant_id

                if dy <= 0 and dx <= 0 and dist_sq <= 1:
                    chosen_rgba = hi_rgba
                    plant_height_map[ny, nx] = round(plant_h, 1)
                elif dy >= r - 1 or dx >= r - 1 or dist_sq >= r * r:
                    chosen_rgba = edge_rgba
                    plant_height_map[ny, nx] = round(plant_h * 0.80, 1)
                else:
                    chosen_rgba = core_rgba
                    plant_height_map[ny, nx] = round(plant_h * 0.92, 1)

                canopy_rgba[ny, nx] = chosen_rgba
                poisson_rgb[ny, nx] = chosen_rgba[:3]

    @staticmethod
    def get_plant_name(plant_id: int, lang: str = "EN") -> str:
        spec = PLANT_LOOKUP.get(plant_id)
        if spec is None:
            return "None" if lang == "EN" else "Нет"
        return spec.name_en if lang == "EN" else spec.name_ru