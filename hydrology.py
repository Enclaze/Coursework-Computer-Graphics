import heapq
import numpy as np


class HydrologyModel:

    NEIGHBORS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    @classmethod
    def generate_rivers(
        cls, heightmap: np.ndarray, sea_level: float, num_rivers: int, seed: int
    ) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
        size = heightmap.shape[0]
        flow_map = np.zeros((size, size), dtype=int)
        valid_paths: list[list[tuple[int, int]]] = []

        if num_rivers <= 0:
            return flow_map, valid_paths

        smoothed_h = cls._box_blur_3x3(heightmap)

        parent_y = np.full((size, size), -1, dtype=np.int32)
        parent_x = np.full((size, size), -1, dtype=np.int32)
        visited = np.zeros((size, size), dtype=bool)
        pq = []

        ocean_mask = heightmap < sea_level
        border_mask = np.zeros((size, size), dtype=bool)
        border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True

        sink_mask = ocean_mask | border_mask
        sy_arr, sx_arr = np.where(sink_mask)
        visited[sy_arr, sx_arr] = True

        for y, x in zip(sy_arr, sx_arr):
            for dy, dx in cls.NEIGHBORS:
                ny, nx = y + dy, x + dx
                if 0 <= ny < size and 0 <= nx < size and not visited[ny, nx]:
                    visited[ny, nx] = True
                    parent_y[ny, nx] = y
                    parent_x[ny, nx] = x
                    heapq.heappush(pq, (float(smoothed_h[ny, nx]), int(ny), int(nx)))

        while pq:
            _, cy, cx = heapq.heappop(pq)
            for dy, dx in cls.NEIGHBORS:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < size and 0 <= nx < size and not visited[ny, nx]:
                    visited[ny, nx] = True
                    parent_y[ny, nx] = cy
                    parent_x[ny, nx] = cx
                    heapq.heappush(pq, (float(smoothed_h[ny, nx]), ny, nx))

        rng = np.random.default_rng(seed + 777)
        min_h = sea_level + (1.0 - sea_level) * 0.35
        max_h = sea_level + (1.0 - sea_level) * 0.88

        inner_mask = np.zeros((size, size), dtype=bool)
        margin = max(6, size // 20)
        inner_mask[margin:-margin, margin:-margin] = True

        candidates = np.argwhere((heightmap >= min_h) & (heightmap <= max_h) & inner_mask)
        if len(candidates) == 0:
            return flow_map, valid_paths

        rng.shuffle(candidates)
        min_dist_sq = max(8, size // 18) ** 2
        chosen_sources = []

        for cy, cx in candidates:
            if len(chosen_sources) >= num_rivers:
                break
            if all((cy - sy) ** 2 + (cx - sx) ** 2 >= min_dist_sq for sy, sx in chosen_sources):
                chosen_sources.append((int(cy), int(cx)))

        for sy, sx in chosen_sources:
            cy, cx = sy, sx
            path = [(cx, cy)]
            while parent_y[cy, cx] != -1:
                ny, nx = int(parent_y[cy, cx]), int(parent_x[cy, cx])
                if heightmap[ny, nx] < sea_level:
                    break

                if ny != cy and nx != cx:
                    if heightmap[ny, cx] < heightmap[cy, nx]:
                        path.append((cx, ny))
                    else:
                        path.append((nx, cy))

                cy, cx = ny, nx
                path.append((cx, cy))

                if cy == 0 or cy == size - 1 or cx == 0 or cx == size - 1:
                    break

            if len(path) >= 10:
                valid_paths.append(path)
                for px, py in path:
                    flow_map[py, px] += 1

        major_y, major_x = np.where(flow_map >= 5)
        for y, x in zip(major_y, major_x):
            for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                ny, nx = y + dy, x + dx
                if 0 < ny < size - 1 and 0 < nx < size - 1 and heightmap[ny, nx] >= sea_level:
                    flow_map[ny, nx] = max(flow_map[ny, nx], 1)

        return flow_map, valid_paths

    @staticmethod
    def _box_blur_3x3(arr: np.ndarray) -> np.ndarray:
        p = np.pad(arr, 1, mode="edge")
        return (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0