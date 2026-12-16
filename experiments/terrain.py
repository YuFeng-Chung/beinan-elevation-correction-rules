"""Generate DEM features from a buffered AOI in the DEM's projected coordinates."""
from contextlib import ExitStack
from heapq import heappop, heappush

import numpy as np
import rasterio
from numba import njit
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds


@njit(cache=True)
def contributing_cells(elevation):
    """Priority-fill depressions, then route D8 downhill or to the spill parent."""
    rows, cols = elevation.shape
    z = elevation.ravel().copy()
    valid = np.isfinite(z)
    seen = ~valid
    parent = np.full(z.size, -1, np.int32)
    order = np.empty(z.size, np.int32)
    position = np.full(z.size, -1, np.int32)
    count = 0
    heap = [(np.float32(0), np.int32(0))]
    heap.pop()
    dy = (-1, -1, -1, 0, 0, 1, 1, 1)
    dx = (-1, 0, 1, -1, 1, -1, 0, 1)
    for i in range(z.size):
        if not valid[i]:
            continue
        r, c = i // cols, i % cols
        edge = r == 0 or c == 0 or r == rows - 1 or c == cols - 1
        if edge or not (valid[i - 1] and valid[i + 1] and valid[i - cols] and valid[i + cols]):
            heappush(heap, (z[i], np.int32(i)))
            seen[i] = True
    while heap:
        height, i = heappop(heap)
        r, c = i // cols, i % cols
        order[count] = i
        position[i] = count
        count += 1
        for k in range(8):
            rr, cc = r + dy[k], c + dx[k]
            if rr < 0 or cc < 0 or rr >= rows or cc >= cols:
                continue
            j = rr * cols + cc
            if not seen[j]:
                seen[j] = True
                z[j] = max(height, z[j])
                parent[j] = i
                heappush(heap, (z[j], np.int32(j)))
    accumulation = valid.astype(np.int32)
    for i in order[:count][::-1]:
        r, c = i // cols, i % cols
        best = parent[i]
        max_gradient = 0.0
        for k in range(8):
            rr, cc = r + dy[k], c + dx[k]
            if rr < 0 or cc < 0 or rr >= rows or cc >= cols:
                continue
            j = rr * cols + cc
            if valid[j] and position[j] < position[i]:
                gradient = (z[i] - z[j]) / (1.41421356237 if dx[k] and dy[k] else 1.0)
                if gradient > max_gradient:
                    max_gradient, best = gradient, j
        if best >= 0:
            accumulation[best] += accumulation[i]
    return accumulation.reshape(elevation.shape)


class Terrain:
    def __init__(self, path, xy, margin=15000):
        with ExitStack() as stack:
            dataset = stack.enter_context(rasterio.open(path))
            if dataset.crs is None:
                raise ValueError("DEM does not identify its CRS")
            if dataset.crs.to_epsg() != 3826:
                dataset = stack.enter_context(WarpedVRT(dataset, crs="EPSG:3826"))
            lo, hi = xy.min(axis=0) - margin, xy.max(axis=0) + margin
            window = from_bounds(*lo, *hi, transform=dataset.transform)
            window = Window(
                int(np.floor(window.col_off)), int(np.floor(window.row_off)),
                int(np.ceil(window.width)) + 1, int(np.ceil(window.height)) + 1,
            ).intersection(Window(0, 0, dataset.width, dataset.height))
            self.z = dataset.read(1, window=window, masked=True).astype('float32').filled(np.nan)
            self.transform = dataset.window_transform(window)
        self.pixel = self.transform.a
        self.incomplete_profiles = 0
        accumulation = contributing_cells(self.z)
        sy, sx = np.gradient(self.z, self.pixel)
        # Slope is rise/run. Floor it at tan(0.5 degrees) before taking the log.
        with np.errstate(divide="ignore", invalid="ignore"):
            self.twi = np.log(accumulation * self.pixel /
                              np.maximum(np.hypot(sx, sy), np.tan(np.deg2rad(0.5))))

    def index(self, xy):
        a = np.atleast_2d(xy)
        cols = np.floor((a[:, 0] - self.transform.c) / self.pixel).astype(int)
        rows = np.floor((self.transform.f - a[:, 1]) / self.pixel).astype(int)
        if (rows < 0).any() or (cols < 0).any() or (rows >= self.z.shape[0]).any() or (cols >= self.z.shape[1]).any():
            raise ValueError("Location outside DEM window")
        return rows, cols

    def features(self, xy):
        rows, cols = self.index(xy)
        result = []
        for (x, y), r, c in zip(xy, rows, cols):
            xx, yy = np.floor(np.array([x, y]) / 500) * 500
            rr, cc = self.index([[xx + 0.01, yy + 499.99], [xx + 499.99, yy + 0.01]])
            block = self.twi[rr[0]:rr[1] + 1, cc[0]:cc[1] + 1]
            result.append([self.z[r, c], np.nanmean(block), self.twi[r, c]])
        if not np.isfinite(result).all():
            raise ValueError("Missing elevation or TWI at a target location")
        return np.asarray(result)

    def ridge(self, targets, gauges, z_target, z_gauge):
        result = np.empty((len(targets), len(gauges)))
        for i, start in enumerate(targets):
            for j, end in enumerate(gauges):
                steps = max(2, int(np.ceil(np.linalg.norm(end - start) / self.pixel)) + 1)
                rows, cols = self.index(np.linspace(start, end, steps))
                profile = self.z[rows, cols]
                if not np.isfinite(profile).all():
                    self.incomplete_profiles += 1
                result[i, j] = max(0, np.nanmax(profile) - max(z_target[i], z_gauge[j]))
        return result
