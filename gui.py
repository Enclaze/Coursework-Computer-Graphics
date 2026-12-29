import sys
import time
import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LightSource
from matplotlib.patches import Patch

from config import (
    DEFAULT_PARAMS, BIOMES_DATA, TRANSLATIONS,
    get_biome_names, get_biome_colormap
)
from generators import TerrainGenerator
from climate import ClimateModel
from hydrology import HydrologyModel
from vegetation import VegetationModel
from analytics import TerrainAnalyzer


class MapGeneratorGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.lang = "EN"
        self.root.title(TRANSLATIONS[self.lang]["window_title"])
        self.root.geometry("1380x820")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.current_heightmap: np.ndarray | None = None
        self.current_temp: np.ndarray | None = None
        self.current_moisture: np.ndarray | None = None
        self.current_biomes: np.ndarray | None = None
        self.current_flow: np.ndarray | None = None
        self.current_rivers: list = []
        self.current_plant_ids: np.ndarray | None = None
        self.current_plant_heights: np.ndarray | None = None
        self.current_canopy_rgba: np.ndarray | None = None
        self.current_poisson_rgb: np.ndarray | None = None
        self.current_tree_count: int = 0
        self.last_elapsed_ms: float = 0.0

        self._pan_start: tuple[float, float] | None = None
        self._cur_xlim: tuple[float, float] | None = None
        self._cur_ylim: tuple[float, float] | None = None

        self.alg_idx = 0
        self.layer_idx = 0
        self.chart_idx = 0

        self._init_vars()
        self._build_layout()
        self._update_visible_sliders()
        self.run_generation()

    def _on_close(self):
        plt.close("all")
        self.root.quit()
        self.root.destroy()
        sys.exit(0)

    def _init_vars(self):
        t = TRANSLATIONS[self.lang]
        self.alg_var = tk.StringVar(value=t["algs"][self.alg_idx])
        self.size_var = tk.IntVar(value=DEFAULT_PARAMS["size"])
        self.seed_var = tk.IntVar(value=DEFAULT_PARAMS["seed"])

        self.scale_var = tk.DoubleVar(value=DEFAULT_PARAMS["scale"])
        self.octaves_var = tk.IntVar(value=DEFAULT_PARAMS["octaves"])
        self.persistence_var = tk.DoubleVar(value=DEFAULT_PARAMS["persistence"])
        self.lacunarity_var = tk.DoubleVar(value=DEFAULT_PARAMS["lacunarity"])
        self.roughness_var = tk.DoubleVar(value=DEFAULT_PARAMS["roughness"])

        self.sea_level_var = tk.DoubleVar(value=DEFAULT_PARAMS["sea_level"])
        self.lapse_rate_var = tk.DoubleVar(value=DEFAULT_PARAMS["lapse_rate"])
        self.river_count_var = tk.IntVar(value=DEFAULT_PARAMS["river_count"])
        self.veg_density_var = tk.DoubleVar(value=DEFAULT_PARAMS["veg_density"])
        self.slice_ratio_var = tk.DoubleVar(value=DEFAULT_PARAMS["slice_y_ratio"])

        self.map_layer_var = tk.StringVar(value=t["layers"][self.layer_idx])
        self.right_chart_var = tk.StringVar(value=t["charts"][self.chart_idx])
        self.hover_info_var = tk.StringVar(value=t["hover_default"])

    def _build_layout(self):
        t = TRANSLATIONS[self.lang]

        sidebar_container = ttk.Frame(self.root, width=305)
        sidebar_container.pack(side=tk.LEFT, fill=tk.Y)
        sidebar_container.pack_propagate(False)

        self.sidebar_canvas = tk.Canvas(sidebar_container, highlightthickness=0, width=285)
        scrollbar = ttk.Scrollbar(sidebar_container, orient=tk.VERTICAL, command=self.sidebar_canvas.yview)
        self.sidebar_inner = ttk.Frame(self.sidebar_canvas, padding=10)

        self.sidebar_inner.bind(
            "<Configure>",
            lambda e: self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))
        )
        self.sidebar_canvas.create_window((0, 0), window=self.sidebar_inner, anchor="nw", width=285)
        self.sidebar_canvas.configure(yscrollcommand=scrollbar.set)

        self.sidebar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.sidebar_canvas.bind("<Enter>", self._bind_sidebar_scroll)
        self.sidebar_canvas.bind("<Leave>", self._unbind_sidebar_scroll)

        sidebar = self.sidebar_inner

        self.btn_lang = ttk.Button(sidebar, text=t["lang_btn"], command=self.toggle_language)
        self.btn_lang.pack(fill=tk.X, pady=(0, 8))

        self.lbl_sec_terrain = ttk.Label(sidebar, text=t["sec_terrain"], font=("Segoe UI", 10, "bold"))
        self.lbl_sec_terrain.pack(anchor=tk.W, pady=(0, 4))

        self.lbl_alg, self.cb_alg = self._create_combobox(
            sidebar, t["alg_label"], self.alg_var, t["algs"], on_select=self._on_algorithm_change
        )
        self.lbl_grid, self.cb_grid = self._create_combobox(
            sidebar, t["grid_label"], self.size_var, [129, 257, 513]
        )

        self.lbl_seed = ttk.Label(sidebar, text=t["seed_label"])
        self.lbl_seed.pack(anchor=tk.W)
        seed_row = ttk.Frame(sidebar)
        seed_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Entry(seed_row, textvariable=self.seed_var, width=13).pack(side=tk.LEFT)
        self.btn_rand_seed = ttk.Button(seed_row, text=t["rand_seed"], command=self._random_seed)
        self.btn_rand_seed.pack(side=tk.RIGHT)

        self.alg_sliders_frame = ttk.LabelFrame(sidebar, text=t["alg_params"], padding=6)
        self.alg_sliders_frame.pack(fill=tk.X, pady=4)

        self.slider_scale = self._make_slider_widget(
            self.alg_sliders_frame, "scale", self.scale_var, 15.0, 200.0
        )
        self.slider_octaves = self._make_slider_widget(
            self.alg_sliders_frame, "octaves", self.octaves_var, 1, 8, is_int=True
        )
        self.slider_persistence = self._make_slider_widget(
            self.alg_sliders_frame, "persistence", self.persistence_var, 0.1, 1.0
        )
        self.slider_lacunarity = self._make_slider_widget(
            self.alg_sliders_frame, "lacunarity", self.lacunarity_var, 1.0, 4.0
        )
        self.slider_roughness = self._make_slider_widget(
            self.alg_sliders_frame, "roughness", self.roughness_var, 0.2, 1.5
        )

        self.lbl_sec_climate = ttk.Label(sidebar, text=t["sec_climate"], font=("Segoe UI", 10, "bold"))
        self.lbl_sec_climate.pack(anchor=tk.W, pady=(8, 2))

        self.slider_sea = self._make_slider_widget(sidebar, "sea_level", self.sea_level_var, 0.15, 0.75)
        self.slider_sea["frame"].pack(fill=tk.X, pady=1)

        self.slider_cooling = self._make_slider_widget(sidebar, "cooling", self.lapse_rate_var, 0.0, 1.2)
        self.slider_cooling["frame"].pack(fill=tk.X, pady=1)

        self.slider_rivers = self._make_slider_widget(sidebar, "rivers", self.river_count_var, 0, 80, is_int=True)
        self.slider_rivers["frame"].pack(fill=tk.X, pady=1)

        self.slider_veg = self._make_slider_widget(sidebar, "veg_density", self.veg_density_var, 0.0, 2.0)
        self.slider_veg["frame"].pack(fill=tk.X, pady=1)

        self.slider_slice = self._make_slider_widget(sidebar, "slice_y", self.slice_ratio_var, 0.05, 0.95, redraw_only=True)
        self.slider_slice["frame"].pack(fill=tk.X, pady=1)

        ttk.Separator(sidebar, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        self.lbl_layer, self.cb_layer = self._create_combobox(
            sidebar, t["map_layer"], self.map_layer_var, t["layers"],
            redraw_only=True, on_select=self._on_layer_change
        )
        self.lbl_chart, self.cb_chart = self._create_combobox(
            sidebar, t["chart_mode"], self.right_chart_var, t["charts"],
            redraw_only=True, on_select=self._on_chart_change
        )

        btn_row = ttk.Frame(sidebar)
        btn_row.pack(fill=tk.X, pady=6)
        self.btn_gen = ttk.Button(btn_row, text=t["gen_btn"], command=self.run_generation)
        self.btn_gen.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        self.btn_zoom = ttk.Button(btn_row, text=t["reset_zoom"], command=self._reset_zoom)
        self.btn_zoom.pack(side=tk.RIGHT)

        self.lbl_telemetry_title = ttk.Label(sidebar, text=t["telemetry"], font=("Segoe UI", 9, "bold"))
        self.lbl_telemetry_title.pack(anchor=tk.W, pady=(4, 2))
        self.metrics_lbl = ttk.Label(sidebar, text="", font=("Consolas", 8), justify=tk.LEFT)
        self.metrics_lbl.pack(anchor=tk.W, pady=(0, 10))

        right_panel = ttk.Frame(self.root)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        inspector_bar = ttk.Frame(right_panel, padding=(10, 6))
        inspector_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(
            inspector_bar, textvariable=self.hover_info_var,
            font=("Consolas", 9, "bold"), foreground="#1d3557"
        ).pack(anchor=tk.W)

        self.fig, (self.ax_map, self.ax_analytics) = plt.subplots(
            1, 2, figsize=(10.5, 6.4), gridspec_kw={"width_ratios": [1.3, 1.0]}
        )
        self.fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.08, wspace=0.35)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("scroll_event", self._on_scroll_zoom)
        self.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

    def _bind_sidebar_scroll(self, _event):
        self.sidebar_canvas.bind_all("<MouseWheel>", self._on_sidebar_mousewheel)
        self.sidebar_canvas.bind_all("<Button-4>", self._on_sidebar_mousewheel)
        self.sidebar_canvas.bind_all("<Button-5>", self._on_sidebar_mousewheel)

    def _unbind_sidebar_scroll(self, _event):
        self.sidebar_canvas.unbind_all("<MouseWheel>")
        self.sidebar_canvas.unbind_all("<Button-4>")
        self.sidebar_canvas.unbind_all("<Button-5>")

    def _on_sidebar_mousewheel(self, event):
        if event.num == 4 or event.delta > 0:
            self.sidebar_canvas.yview_scroll(-1, "units")
        elif event.num == 5 or event.delta < 0:
            self.sidebar_canvas.yview_scroll(1, "units")

    def toggle_language(self):
        self.lang = "RU" if self.lang == "EN" else "EN"
        t = TRANSLATIONS[self.lang]

        self.root.title(t["window_title"])
        self.btn_lang.config(text=t["lang_btn"])
        self.lbl_sec_terrain.config(text=t["sec_terrain"])
        self.lbl_alg.config(text=t["alg_label"])
        self.lbl_grid.config(text=t["grid_label"])
        self.lbl_seed.config(text=t["seed_label"])
        self.btn_rand_seed.config(text=t["rand_seed"])
        self.alg_sliders_frame.config(text=t["alg_params"])
        self.lbl_sec_climate.config(text=t["sec_climate"])
        self.lbl_layer.config(text=t["map_layer"])
        self.lbl_chart.config(text=t["chart_mode"])
        self.btn_gen.config(text=t["gen_btn"])
        self.btn_zoom.config(text=t["reset_zoom"])
        self.lbl_telemetry_title.config(text=t["telemetry"])
        self.hover_info_var.set(t["hover_default"])

        self.cb_alg.config(values=t["algs"])
        self.alg_var.set(t["algs"][self.alg_idx])

        self.cb_layer.config(values=t["layers"])
        self.map_layer_var.set(t["layers"][self.layer_idx])

        self.cb_chart.config(values=t["charts"])
        self.right_chart_var.set(t["charts"][self.chart_idx])

        for sl in (
            self.slider_scale, self.slider_octaves, self.slider_persistence,
            self.slider_lacunarity, self.slider_roughness, self.slider_sea,
            self.slider_cooling, self.slider_rivers, self.slider_veg, self.slider_slice
        ):
            sl["update_label"]()

        self.update_plots(keep_zoom=True)

    def _make_slider_widget(self, parent, key: str, var, min_v, max_v,
                            is_int: bool = False, redraw_only: bool = False) -> dict:
        frame = ttk.Frame(parent)
        lbl = ttk.Label(frame, text="")
        lbl.pack(anchor=tk.W)

        def update_label():
            t_label = TRANSLATIONS[self.lang][key]
            v = var.get()
            val_str = f"{int(v)}" if is_int else f"{float(v):.2f}"
            lbl.config(text=f"{t_label} {val_str}")

        update_label()

        s = ttk.Scale(frame, from_=min_v, to=max_v, variable=var, orient=tk.HORIZONTAL)

        def set_from_event(event):
            width = s.winfo_width()
            pad = min(8.0, width * 0.05)
            usable_w = max(width - 2.0 * pad, 1.0)
            ratio = np.clip((event.x - pad) / usable_w, 0.0, 1.0)
            raw_v = min_v + ratio * (max_v - min_v)
            v = int(round(raw_v)) if is_int else round(float(raw_v), 2)
            var.set(v)
            s.set(v)
            update_label()
            if redraw_only and self.current_heightmap is not None:
                self.update_plots(keep_zoom=True)
            return "break"

        s.bind("<Button-1>", set_from_event)
        s.bind("<B1-Motion>", set_from_event)

        s.pack(fill=tk.X)
        return {"frame": frame, "update_label": update_label}

    def _update_visible_sliders(self):
        for sl in (self.slider_scale, self.slider_octaves,
                   self.slider_persistence, self.slider_lacunarity, self.slider_roughness):
            sl["frame"].pack_forget()

        if self.alg_idx == 1:
            self.slider_scale["frame"].pack(fill=tk.X, pady=2)
        elif self.alg_idx == 0:
            self.slider_scale["frame"].pack(fill=tk.X, pady=2)
            self.slider_octaves["frame"].pack(fill=tk.X, pady=2)
            self.slider_persistence["frame"].pack(fill=tk.X, pady=2)
            self.slider_lacunarity["frame"].pack(fill=tk.X, pady=2)
        elif self.alg_idx == 2:
            self.slider_roughness["frame"].pack(fill=tk.X, pady=2)

        self.sidebar_inner.update_idletasks()
        self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

    def _on_algorithm_change(self, _event=None):
        self.alg_idx = self.cb_alg.current()
        self._update_visible_sliders()
        self.run_generation()

    def _on_layer_change(self, _event=None):
        self.layer_idx = self.cb_layer.current()
        self.update_plots(keep_zoom=True)

    def _on_chart_change(self, _event=None):
        self.chart_idx = self.cb_chart.current()
        self.update_plots(keep_zoom=True)

    def _create_combobox(self, parent, label: str, var, values: list,
                         redraw_only: bool = False, on_select=None):
        lbl = ttk.Label(parent, text=label)
        lbl.pack(anchor=tk.W)
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        cb.pack(fill=tk.X, pady=(0, 5))

        cb.bind("<MouseWheel>", lambda _e: "break")
        cb.bind("<Button-4>", lambda _e: "break")
        cb.bind("<Button-5>", lambda _e: "break")

        if on_select:
            cb.bind("<<ComboboxSelected>>", on_select)
        else:
            cb.bind("<<ComboboxSelected>>", lambda e: self.update_plots(keep_zoom=True) if redraw_only else self.run_generation())
        return lbl, cb

    def _random_seed(self):
        self.seed_var.set(int(np.random.randint(1, 99999)))
        self.run_generation()

    def _reset_zoom(self):
        if self.current_heightmap is None:
            return
        size = self.current_heightmap.shape[0]
        self._cur_xlim = (-0.5, size - 0.5)
        self._cur_ylim = (size - 0.5, -0.5)
        self.ax_map.set_xlim(self._cur_xlim)
        self.ax_map.set_ylim(self._cur_ylim)
        self.canvas.draw_idle()

    def _on_scroll_zoom(self, event):
        if event.inaxes != self.ax_map or self.current_heightmap is None:
            return
        if event.xdata is None or event.ydata is None:
            return

        size = self.current_heightmap.shape[0]
        cur_xlim = self.ax_map.get_xlim()
        cur_ylim = self.ax_map.get_ylim()

        scale_factor = 0.80 if event.button == "up" else 1.25
        new_w = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_h = (cur_ylim[0] - cur_ylim[1]) * scale_factor

        if new_w >= size:
            self._reset_zoom()
            return
        if new_w < 12:
            return

        rel_x = (cur_xlim[1] - event.xdata) / (cur_xlim[1] - cur_xlim[0])
        rel_y = (cur_ylim[0] - event.ydata) / (cur_ylim[0] - cur_ylim[1])

        xmin = event.xdata - new_w * (1.0 - rel_x)
        xmax = event.xdata + new_w * rel_x
        ymin = event.ydata - new_h * (1.0 - rel_y)
        ymax = event.ydata + new_h * rel_y

        if xmin < -0.5:
            xmax += (-0.5 - xmin)
            xmin = -0.5
        if xmax > size - 0.5:
            xmin -= (xmax - (size - 0.5))
            xmax = size - 0.5
        if ymin < -0.5:
            ymax += (-0.5 - ymin)
            ymin = -0.5
        if ymax > size - 0.5:
            ymin -= (ymax - (size - 0.5))
            ymax = size - 0.5

        self._cur_xlim = (xmin, xmax)
        self._cur_ylim = (ymax, ymin)
        self.ax_map.set_xlim(self._cur_xlim)
        self.ax_map.set_ylim(self._cur_ylim)
        self.canvas.draw_idle()

    def _on_mouse_press(self, event):
        if event.inaxes != self.ax_map or self.current_heightmap is None:
            return
        if event.dblclick and event.button == 1:
            self._reset_zoom()
            return
        if event.button == 1 and event.xdata is not None and event.ydata is not None:
            self._pan_start = (event.xdata, event.ydata)
        elif event.button == 3 and event.ydata is not None:
            size = self.current_heightmap.shape[0]
            ratio = np.clip(event.ydata / size, 0.01, 0.99)
            self.slice_ratio_var.set(float(ratio))
            self.slider_slice["update_label"]()
            self.update_plots(keep_zoom=True)

    def _on_mouse_release(self, _event):
        self._pan_start = None

    def _on_mouse_move(self, event):
        if event.inaxes != self.ax_map or self.current_heightmap is None:
            return
        if event.xdata is None or event.ydata is None:
            return

        size = self.current_heightmap.shape[0]

        if self._pan_start is not None:
            dx = event.xdata - self._pan_start[0]
            dy = event.ydata - self._pan_start[1]

            cur_xlim = self.ax_map.get_xlim()
            cur_ylim = self.ax_map.get_ylim()
            w = cur_xlim[1] - cur_xlim[0]
            h = cur_ylim[0] - cur_ylim[1]

            xmin = np.clip(cur_xlim[0] - dx, -0.5, size - 0.5 - w)
            xmax = xmin + w
            ymin = np.clip(cur_ylim[1] - dy, -0.5, size - 0.5 - h)
            ymax = ymin + h

            self._cur_xlim = (xmin, xmax)
            self._cur_ylim = (ymax, ymin)
            self.ax_map.set_xlim(self._cur_xlim)
            self.ax_map.set_ylim(self._cur_ylim)
            self.canvas.draw_idle()
            return

        ix = int(np.clip(np.round(event.xdata), 0, size - 1))
        iy = int(np.clip(np.round(event.ydata), 0, size - 1))

        b_id = int(self.current_biomes[iy, ix])
        b_name = get_biome_names(self.lang).get(b_id, "Unknown")
        h_val = self.current_heightmap[iy, ix]
        t_val = self.current_temp[iy, ix]
        m_val = self.current_moisture[iy, ix]

        p_id = int(self.current_plant_ids[iy, ix])
        p_name = VegetationModel.get_plant_name(p_id, self.lang)
        p_height = float(self.current_plant_heights[iy, ix])

        if self.lang == "EN":
            plant_str = f"{p_name} ({p_height:.1f} m)" if p_id > 0 else "None (0.0 m)"
            self.hover_info_var.set(
                f"XY:({ix:3d},{iy:3d}) | Biome: {b_name:<18} | "
                f"H:{h_val:.2f} T:{t_val:.2f} M:{m_val:.2f} | Plant: {plant_str}"
            )
        else:
            plant_str = f"{p_name} ({p_height:.1f} м)" if p_id > 0 else "Нет (0.0 м)"
            self.hover_info_var.set(
                f"XY:({ix:3d},{iy:3d}) | Биом: {b_name:<19} | "
                f"H:{h_val:.2f} T:{t_val:.2f} M:{m_val:.2f} | Растение: {plant_str}"
            )

    def run_generation(self):
        size = self.size_var.get()
        seed = self.seed_var.get()
        scale = self.scale_var.get()
        sea_lvl = self.sea_level_var.get()

        t0 = time.perf_counter()

        if self.alg_idx == 1:
            raw = TerrainGenerator.perlin_noise_2d((size, size), scale, seed)
            self.current_heightmap = TerrainGenerator.normalize(raw)
        elif self.alg_idx == 0:
            self.current_heightmap = TerrainGenerator.generate_fbm(
                size=size, scale=scale, octaves=self.octaves_var.get(),
                persistence=self.persistence_var.get(), lacunarity=self.lacunarity_var.get(), seed=seed
            )
        else:
            self.current_heightmap = TerrainGenerator.generate_diamond_square(
                size=size, roughness=self.roughness_var.get(), seed=seed
            )

        self.current_flow, self.current_rivers = HydrologyModel.generate_rivers(
            self.current_heightmap, sea_lvl, self.river_count_var.get(), seed
        )

        self.current_temp = ClimateModel.generate_temperature(
            self.current_heightmap, sea_lvl, self.lapse_rate_var.get(), seed
        )
        self.current_moisture = ClimateModel.generate_moisture(
            self.current_heightmap, sea_lvl, self.current_flow, seed
        )

        self.current_biomes = ClimateModel.classify_biomes(
            self.current_heightmap, self.current_temp,
            self.current_moisture, sea_lvl, self.current_flow
        )

        (
            self.current_plant_ids,
            self.current_plant_heights,
            self.current_canopy_rgba,
            self.current_poisson_rgb,
            self.current_tree_count
        ) = VegetationModel.generate_vegetation(
            self.current_biomes, self.current_moisture,
            self.veg_density_var.get(), seed
        )

        self.last_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._cur_xlim = None
        self._cur_ylim = None
        self.update_plots(keep_zoom=False)

    def _render_color_elevation(self, h_map: np.ndarray, sea_lvl: float):
        ls = LightSource(azdeg=315, altdeg=45)
        shaded_rgb = ls.shade(
            h_map, cmap=plt.get_cmap("turbo"), vert_exag=2.5, blend_mode="soft"
        )
        self.ax_map.imshow(shaded_rgb, interpolation="nearest")
        self.ax_map.contour(
            h_map, levels=[sea_lvl], colors=["#ffffff"], linewidths=0.9, linestyles="--"
        )

    def update_plots(self, keep_zoom: bool = False):
        if self.current_heightmap is None:
            return

        t = TRANSLATIONS[self.lang]
        h_map = self.current_heightmap
        size = h_map.shape[0]
        sea_lvl = self.sea_level_var.get()
        slice_y = int(self.slice_ratio_var.get() * (size - 1))

        metrics = TerrainAnalyzer.analyze(
            h_map, self.current_temp, self.current_moisture,
            self.current_biomes, self.current_rivers, sea_lvl, self.last_elapsed_ms
        )

        if self.lang == "EN":
            self.metrics_lbl.config(
                text=(
                    f"Gen Time:      {metrics.elapsed_ms:.1f} ms\n"
                    f"Grid Size:     {metrics.grid_size}x{metrics.grid_size}\n"
                    f"Land / Water:  {metrics.land_percent:.1f}% / {metrics.water_percent:.1f}%\n"
                    f"Mean Temp:     {metrics.mean_temp:.2f}\n"
                    f"Mean Moisture: {metrics.mean_moisture:.2f}\n"
                    f"Mean Gradient: {metrics.mean_slope:.4f}\n"
                    f"Active Rivers: {metrics.active_rivers}\n"
                    f"Flora Objects: {self.current_tree_count}"
                )
            )
        else:
            self.metrics_lbl.config(
                text=(
                    f"Время генерации: {metrics.elapsed_ms:.1f} мс\n"
                    f"Размер сетки:    {metrics.grid_size}x{metrics.grid_size}\n"
                    f"Суша / Вода:     {metrics.land_percent:.1f}% / {metrics.water_percent:.1f}%\n"
                    f"Ср. температура: {metrics.mean_temp:.2f}\n"
                    f"Ср. влажность:   {metrics.mean_moisture:.2f}\n"
                    f"Ср. градиент:    {metrics.mean_slope:.4f}\n"
                    f"Активных рек:    {metrics.active_rivers}\n"
                    f"Объектов флоры:  {self.current_tree_count}"
                )
            )

        self.ax_map.clear()
        if self.layer_idx == 0:
            cmap, norm = get_biome_colormap()
            self.ax_map.imshow(self.current_biomes, cmap=cmap, norm=norm, interpolation="nearest")
            if self.current_canopy_rgba is not None:
                self.ax_map.imshow(self.current_canopy_rgba, interpolation="nearest")
        elif self.layer_idx == 1:
            if self.current_poisson_rgb is not None:
                self.ax_map.imshow(self.current_poisson_rgb, interpolation="nearest")
        elif self.layer_idx == 2:
            self._render_color_elevation(h_map, sea_lvl)
        elif self.layer_idx == 3:
            self.ax_map.imshow(self.current_temp, cmap="coolwarm", vmin=0.0, vmax=1.0, interpolation="nearest")
            self.ax_map.contour(h_map, levels=[sea_lvl], colors="black", linewidths=0.8)
        elif self.layer_idx == 4:
            self.ax_map.imshow(self.current_moisture, cmap="YlGnBu", vmin=0.0, vmax=1.0, interpolation="nearest")
            self.ax_map.contour(h_map, levels=[sea_lvl], colors="black", linewidths=0.8)
        else:
            self.ax_map.imshow(h_map, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")

        if self.chart_idx == 1:
            self.ax_map.axhline(slice_y, color="#ff0055", linestyle="--", linewidth=1.6)

        if keep_zoom and self._cur_xlim is not None and self._cur_ylim is not None:
            self.ax_map.set_xlim(self._cur_xlim)
            self.ax_map.set_ylim(self._cur_ylim)

        layer_title = t["layers"][self.layer_idx]
        alg_title = t["algs"][self.alg_idx]
        self.ax_map.set_title(f"{layer_title} — {alg_title} [{size}x{size}]", fontsize=10)
        self.ax_map.axis("off")

        self.ax_analytics.clear()
        if self.chart_idx == 0:
            self._draw_biome_distribution()
        elif self.chart_idx == 1:
            self._draw_cross_section(h_map, self.current_temp, slice_y, sea_lvl)
        else:
            self._draw_whittaker_scatter(h_map, sea_lvl)

        self.canvas.draw_idle()

    def _draw_biome_distribution(self):
        t = TRANSLATIONS[self.lang]
        b_names_dict = get_biome_names(self.lang)

        names, pcts, colors = [], [], []
        for b_id, _, _, b_color in BIOMES_DATA:
            pct = float(np.mean(self.current_biomes == b_id) * 100.0)
            if pct > 0.05:
                names.append(b_names_dict[b_id])
                pcts.append(pct)
                colors.append(b_color)

        y_pos = np.arange(len(names))
        bars = self.ax_analytics.barh(y_pos, pcts, color=colors, edgecolor="#333333")
        self.ax_analytics.set_yticks(y_pos)
        self.ax_analytics.set_yticklabels(names, fontsize=8)
        self.ax_analytics.set_xlim(0, max(max(pcts) * 1.25, 25.0))
        self.ax_analytics.set_xlabel(t["biome_axis_x"])
        self.ax_analytics.set_title(t["biome_title"], fontsize=10)
        self.ax_analytics.grid(axis="x", linestyle=":", alpha=0.6)

        for bar, pct in zip(bars, pcts):
            self.ax_analytics.text(
                bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%", va="center", fontsize=8
            )

    def _draw_cross_section(self, h_map: np.ndarray, t_map: np.ndarray, slice_y: int, sea_lvl: float):
        t = TRANSLATIONS[self.lang]
        profile_h = h_map[slice_y, :]
        profile_t = t_map[slice_y, :]
        x = np.arange(len(profile_h))

        self.ax_analytics.plot(x, profile_h, color="#2b2d42", linewidth=1.5, label=t["cs_elev"])
        self.ax_analytics.plot(x, profile_t, color="#e63946", linestyle="-.", linewidth=1.3, label=t["cs_temp"])
        self.ax_analytics.fill_between(x, 0, profile_h, color="#52b788", alpha=0.45, label=t["cs_land"])
        self.ax_analytics.fill_between(
            x, profile_h, sea_lvl, where=(profile_h < sea_lvl),
            color="#1b4965", alpha=0.75, label="Ocean" if self.lang == "EN" else "Океан"
        )
        self.ax_analytics.axhline(sea_lvl, color="#0077b6", linestyle=":", linewidth=1.2)

        self.ax_analytics.set_ylim(0.0, 1.05)
        self.ax_analytics.set_xlim(0, len(profile_h) - 1)
        self.ax_analytics.set_title(t["cs_title"].format(y=slice_y), fontsize=9)
        self.ax_analytics.set_xlabel(t["cs_x"])
        self.ax_analytics.set_ylabel(t["cs_y"])
        self.ax_analytics.grid(True, linestyle=":", alpha=0.6)
        self.ax_analytics.legend(loc="upper right", fontsize=8)

    def _draw_whittaker_scatter(self, h_map: np.ndarray, sea_lvl: float):
        t = TRANSLATIONS[self.lang]
        b_names_dict = get_biome_names(self.lang)

        land_mask = h_map >= sea_lvl
        t_vals = self.current_temp[land_mask]
        m_vals = self.current_moisture[land_mask]
        b_vals = self.current_biomes[land_mask]

        if len(t_vals) > 2500:
            idx = np.random.default_rng(42).choice(len(t_vals), 2500, replace=False)
            t_vals, m_vals, b_vals = t_vals[idx], m_vals[idx], b_vals[idx]

        color_lookup = {b[0]: b[3] for b in BIOMES_DATA}
        point_colors = [color_lookup[b] for b in b_vals]

        self.ax_analytics.scatter(t_vals, m_vals, c=point_colors, s=10, alpha=0.75, edgecolors="none")
        self.ax_analytics.set_xlim(0.0, 1.0)
        self.ax_analytics.set_ylim(0.0, 1.0)
        self.ax_analytics.set_xlabel(t["whit_x"])
        self.ax_analytics.set_ylabel(t["whit_y"])
        self.ax_analytics.set_title(t["whit_title"], fontsize=10)
        self.ax_analytics.grid(True, linestyle=":", alpha=0.6)

        legend_biomes = [b for b in BIOMES_DATA if 3 <= b[0] <= 11]
        handles = [Patch(facecolor=b[3], edgecolor="#333", label=b_names_dict[b[0]]) for b in legend_biomes]
        self.ax_analytics.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.85)