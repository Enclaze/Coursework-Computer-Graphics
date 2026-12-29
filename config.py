from matplotlib.colors import ListedColormap, BoundaryNorm

DEFAULT_PARAMS = {
    "algorithm": "fBm",
    "size": 257,
    "seed": 54285,
    "scale": 65.0,
    "octaves": 6,
    "persistence": 0.5,
    "lacunarity": 2.0,
    "roughness": 0.85,
    "sea_level": 0.4,
    "lapse_rate": 0.55,
    "river_count": 35,
    "veg_density": 1.0,
    "slice_y_ratio": 0.5
}

BIOMES_DATA = [
    (0,  "Deep Ocean",         "Глубокий океан",      "#1b4965"),
    (1,  "Shallow Water",      "Мелководье",          "#2b7a78"),
    (2,  "Beach",              "Пляж",                "#e9d8a6"),
    (3,  "Desert",             "Пустыня",             "#f4a261"),
    (4,  "Savanna",            "Саванна",             "#ddb892"),
    (5,  "Tropical Jungle",    "Тропические джунгли", "#1b4332"),
    (6,  "Steppe",             "Степь",               "#b5c99a"),
    (7,  "Temperate Forest",   "Умеренный лес",       "#52b788"),
    (8,  "Taiga",              "Тайга",               "#2d6a4f"),
    (9,  "Tundra",             "Тундра",              "#8d99ae"),
    (10, "Mountains",          "Горы",                "#6c757d"),
    (11, "Snow Peaks & Ice",   "Снежные пики и льды", "#f8f9fa"),
    (12, "River",              "Река",                "#0096c7"),
]

BIOMES = [(b[0], b[1], b[3]) for b in BIOMES_DATA]

TRANSLATIONS = {
    "EN": {
        "window_title": "Interactive Procedural 2D Map Generator",
        "lang_btn": "Language: EN",
        "sec_terrain": "1. Terrain Core",
        "alg_label": "Generation Algorithm:",
        "grid_label": "Grid Resolution (N x N):",
        "seed_label": "World Seed:",
        "rand_seed": "Random Seed",
        "alg_params": "Algorithm Parameters",
        "scale": "Scale:",
        "octaves": "Octaves:",
        "persistence": "Persistence:",
        "lacunarity": "Lacunarity:",
        "roughness": "Roughness:",
        "sec_climate": "2. Climate, Hydrology & Flora",
        "sea_level": "Sea Level:",
        "cooling": "Altitude Cooling:",
        "rivers": "River Sources:",
        "veg_density": "Flora Density:",
        "slice_y": "Cross-Section Y:",
        "map_layer": "Map Layer:",
        "chart_mode": "Analytics Chart:",
        "gen_btn": "Generate World",
        "reset_zoom": "Reset Zoom",
        "telemetry": "Metrics:",
        "hover_default": "Hover over map to inspect cell & flora | Scroll: Zoom | L-Drag: Pan",
        "algs": ["fBm", "Perlin Noise", "Diamond-Square"],
        "layers": [
            "Biomes, Rivers & Flora",
            "Flora & Poisson Disks",
            "Color Elevation Map",
            "Temperature Field",
            "Moisture Field",
            "Heightmap (Grayscale)"
        ],
        "charts": [
            "Biome Distribution (%)",
            "Cross-Section Profile",
            "Whittaker Diagram"
        ],
        "biome_axis_x": "Map Area Share (%)",
        "biome_title": "World Biome Distribution",
        "cs_title": "Cross-Section Profile (Y = {y}, Right-Click Map to Move)",
        "cs_x": "X Coordinate",
        "cs_y": "Normalized Value [0..1]",
        "cs_elev": "Elevation H(x)",
        "cs_temp": "Temperature T(x)",
        "cs_land": "Landmass",
        "cs_ocean": "Ocean",
        "whit_x": "Temperature",
        "whit_y": "Moisture",
        "whit_title": "Whittaker Biome Phase Space"
    },
    "RU": {
        "window_title": "Интерактивный процедурный генератор 2D-карт",
        "lang_btn": "Язык: RU",
        "sec_terrain": "1. Ядро рельефа",
        "alg_label": "Алгоритм генерации:",
        "grid_label": "Разрешение сетки (N x N):",
        "seed_label": "Зерно мира:",
        "rand_seed": "Случайное зерно",
        "alg_params": "Параметры алгоритма",
        "scale": "Масштаб:",
        "octaves": "Октавы:",
        "persistence": "Стойкость:",
        "lacunarity": "Лакунарность:",
        "roughness": "Шероховатость:",
        "sec_climate": "2. Климат, гидрология и флора",
        "sea_level": "Уровень моря:",
        "cooling": "Охлаждение гор:",
        "rivers": "Истоки рек (шт.):",
        "veg_density": "Плотность флоры:",
        "slice_y": "Линия среза Y:",
        "map_layer": "Слой карты:",
        "chart_mode": "Аналитика:",
        "gen_btn": "Сгенерировать мир",
        "reset_zoom": "Сброс зума",
        "telemetry": "Метрики:",
        "hover_default": "Наведите курсор для инспекции биома и растений | Колесико: Зум | ЛКМ: Сдвиг",
        "algs": ["fBm", "Шум Перлина", "Diamond-Square"],
        "layers": [
            "Биомы, реки и флора",
            "Карта флоры и дисков Пуассона",
            "Цветная карта высот",
            "Поле температуры",
            "Поле влажности",
            "Матрица высот"
        ],
        "charts": [
            "Распределение биомов (%)",
            "Профиль разреза",
            "Диаграмма Уиттекера"
        ],
        "biome_axis_x": "Доля площади карты (%)",
        "biome_title": "Распределение биомов мира",
        "cs_title": "Профиль разреза (Y = {y}, ПКМ по карте меняет срез)",
        "cs_x": "Координата X",
        "cs_y": "Нормализованное значение [0..1]",
        "cs_elev": "Высота H(x)",
        "cs_temp": "Температура T(x)",
        "cs_land": "Суша",
        "cs_ocean": "Океан",
        "whit_x": "Температура",
        "whit_y": "Влажность",
        "whit_title": "Фазовое пространство биомов Уиттекера"
    }
}


def get_biome_names(lang: str = "EN") -> dict[int, str]:
    idx = 1 if lang == "EN" else 2
    return {b[0]: b[idx] for b in BIOMES_DATA}


def get_biome_colormap():
    colors = [b[3] for b in BIOMES_DATA]
    bounds = list(range(len(BIOMES_DATA) + 1))
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm