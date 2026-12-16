"""Recompute 500-m block-mean TWI for the two low-elevation control stations
with the main project's Terrain class and the same 15 km window as run
20261123-exploratory-v2 (9 sources + 16 external stations + 1 km basin grid).

Also re-derives the 9 source-station values as a reproduction check.
Usage: python3 check_low_twi_15km.py <output_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from terrain import Terrain  # noqa: E402

ROOT = HERE.parent
V2 = HERE / 'runs' / '20261123-exploratory-v2'
DEM = next((ROOT / '原始資料').glob('不分幅*/*.tif'))
OLD = {'82S580': 8.3353, '72S200': 7.0513}          # Dataset.xlsx TWI1_2
PREV_3P5KM = {'82S580': 7.5373, '72S200': 5.7751}   # 2026-12-08 value, 3.5 km crop


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    src = pd.read_csv(V2 / 'source_station_inventory.csv')
    ext = pd.read_csv(V2 / 'external_station_inventory.csv')
    grid = pd.read_csv(V2 / 'grid_cells.csv')
    xy = np.vstack((src[['x', 'y']].to_numpy(), ext[['x', 'y']].to_numpy(), grid[['x', 'y']].to_numpy()))
    terrain = Terrain(DEM, xy)  # margin=15000 (main-project default)

    f_src = terrain.features(src[['x', 'y']].to_numpy())
    check = pd.DataFrame(dict(station=src.station, station_id=src.station_id,
                              twi_500m_v2=src.twi_500m, twi_500m_recomputed=f_src[:, 1]))
    check['abs_diff'] = (check.twi_500m_v2 - check.twi_500m_recomputed).abs()

    low = ext[ext['站號'].isin(['82S580', '72S200'])].reset_index(drop=True)
    f_low = terrain.features(low[['x', 'y']].to_numpy())
    res = pd.DataFrame(dict(station=low['station'], station_id=low['站號'], x=low.x, y=low.y,
                            dem_elevation_m=f_low[:, 0], twi_500m_15km=f_low[:, 1], twi_point=f_low[:, 2]))
    res['twi_dataset_xlsx'] = res.station_id.map(OLD)
    res['twi_500m_3p5km_prev'] = res.station_id.map(PREV_3P5KM)
    res['diff_vs_dataset_xlsx'] = res.twi_dataset_xlsx - res.twi_500m_15km
    res['diff_15km_minus_3p5km'] = res.twi_500m_15km - res.twi_500m_3p5km_prev

    check.to_csv(out / 'source_twi_reproduction.csv', index=False)
    res.to_csv(out / 'low_elev_twi_15km.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps(dict(
        script='experiments/check_low_twi_15km.py', dem=str(DEM.relative_to(ROOT)),
        window='9 sources + 16 external + 1705 grid cells, margin 15000 m (same as 20261123-exploratory-v2)',
        dem_shape=list(terrain.z.shape), pixel_m=float(terrain.pixel),
        source_max_abs_diff=float(check.abs_diff.max())), ensure_ascii=False, indent=2))
    print(check.to_string()); print(res.to_string())


if __name__ == '__main__':
    main()
