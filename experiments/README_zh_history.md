# 卑南溪 TSWRT 實驗重現

## 執行

在專案根目錄使用 Python 3.12 的隔離環境。雨量流程只讀原始資料和相鄰 RGNS 專案資料。每次指定新的輸出目錄。

```bash
python3.12 -m venv /tmp/tswrt-env
/tmp/tswrt-env/bin/python -m pip install -r experiments/requirements.txt
/tmp/tswrt-env/bin/python experiments/run_rainfall.py experiments/runs/rain-new --grid
/tmp/tswrt-env/bin/python experiments/run_swat.py experiments/runs/rain-new experiments/runs/swat-new
```

`run_rainfall.py` 的 `--pilot-only` 僅做站籍、旗標與向陽 R0 試跑。SWAT+ 以 Docker 的 `linux/amd64` 執行 RGNS 的官方 ifx 61.0.2。程式先自基準封包重跑 RGNS 並與 m511 的臺東大橋逐日流量核對。已有以相同封包重現的目錄時，可用 `--baseline` 傳入。可用 `--method IDW --all-nine-only` 或 `--method OK --all-nine-only` 在同一模型設定下比較三種輸入。

## 第一輪試跑的設定

- 來源雨量為 2015–2024 年原表。將「無雨」解碼為 0，將 RGNS 記載的新武、向陽與臺東共 168 個可疑站日排除並另列旗標。未用鄰站數值補回，也未完成其他可疑站日與跨機關日累積時段的完整查核。
- DEM 重投影到 EPSG:3826。TWI 採填洼後的 D8 匯流量及原始 DEM 坡度，坡度下限 0.5°，500 m 區塊均值為主。山脊剖面以 DEM 像元距離取樣，主門檻 100 m。遇 NoData 時取有效地面樣點的最高點，含缺口的剖面累計數列在清單。半變異函數以來源站對期間平均半平方差等權擬合，OK 允許負權重，最終負雨量截為零。主比較要求至少兩個有效來源站、候選於預定站日均能推估，站對須滿 365 個共同有效日。
- R1／R2 依當輪來源站對的同期平均比值估計，R3 的目標背景採高程與平均日雨量對數的線性迴歸。重新選參的 OK 使用轉換後雨量擬合；固定權重分支沿用 R0 半變異函數。CAI 對照沿用 RGNS 稿列的 TReAD 高程式，使用共同 DEM 高程和 IDW 平方反比。倍數模型和覆蓋率規則屬第一輪試跑設定。
- 16 站是 RGNS 提供的外部候選站。評分重疊期為 2017 年 1 月至 2023 年 6 月。排除觀測缺值後第一個有值日以降低累積雨量的影響。選參只用來源站 LOSOCV。外部站日累積與既有品管使用角色待逐站審核，所以本輪外部結果標為探索性。區間以同步重抽 2,000 次年月區塊計算，條件為這批測站與已固定模型。
- 1 km 網格依與 RGNS 集水區相交的面積彙整。SWAT+ 則直接在原模型使用的氣象點重建逐日雨量，維持 HRU 指派、非雨量驅動、時間與水文參數。以同方法九站流量作為 S1–S3 參照。SWAT+ 運轉量與發電量為基準模型下的模擬值。

## 查閱結果

- 雨量試跑從 `pilot_xiangyang_R0.csv` 開始查逐日來源與權重。四項實驗摘要在 `four_experiments.csv`，完整候選在 `losocv_candidates.csv`。
- 外部站的站級、分層及配對區間分別在 `independent_stations.csv`、`independent_strata.csv`、`independent_bootstrap.csv`。網格和面雨量分別在 `grid_daily_mm.npz` 和 `basin_daily_mm.csv`。
- SWAT+ 先查 `config.json` 的 RGNS 重現誤差與所選版本，再看 `flow_and_energy.csv` 的 Q80、Q90、S1–S3 與場址重疊。各情境有氣象點雨量、逐河段流量、發電場址表與執行日誌。

## 同站數的山脊前導實驗

前導實驗仍在 2017-01-01 至 2023-06-30 開發期使用原九站資料選參，並使用曾評分的外部站做探索。留給正式驗證的 2015–2016 年外部資料未參與評分。以原設定的 100 m 山脊突出門檻計算阻隔。主比較中的兩個 TSWRT 版本各自使用相同 λ 搜尋範圍，另附固定同一個 λ 的比較。R1 補查在各站網固定 R0 權重，並以當次保留站估計共同高程倍率。

```bash
/tmp/tswrt-env/bin/python experiments/run_ridge_pilot.py experiments/runs/20261123-exploratory-v2 experiments/runs/ridge-pilot-new
/tmp/tswrt-env/bin/python experiments/check_pilot_r1.py experiments/runs/20261123-exploratory-v2 experiments/runs/ridge-pilot-new
```

已完成的結果在 `runs/20261124-ridge-pilot-v1/`。先查 `decision_table.csv` 的 R0 站網比較與 `r1_decision_table.csv` 的倍率對照，再以逐站與逐日檔案核對。主表的流域內高山目標為紅石與摩天，流域外高山站另列。RMSE 差值採距離加山脊減只用距離，負值表示加山脊後誤差變小。年月區塊區間以這批測站為條件。

## 鎖定後的保留期驗證

結果在 `runs/20261124-ridge-holdout-v1/`。 `locked_protocol.json` 記錄評分前鎖定的模型、站網、期間、評分規則及輸入雜湊。使用 2017-01 至 2023-06 擬合各站網的資料相依參數，以 2015–2016 的同日保留來源站雨量進行空間推估。外部高山站只用於評分。

重現時將 `locked_protocol.json` 複製到新的結果目錄，再執行：

```bash
/tmp/tswrt-env/bin/python experiments/run_locked_holdout.py experiments/runs/ridge-holdout-reproduction
```

先看 `ridge_holdout_summary.csv` 的 R0 主對照，再看 `r1_holdout_summary.csv` 的倍率結果。逐站分數和逐日推估可供對帳；`execution.json` 記錄匹配日數與鎖定檔雜湊。

## 因素與倍率擴充探索

這批使用 2017-01-01 至 2023-06-30 的已評分開發資料。先以來源站留一對距離加上高程、山脊、TWI 的各組合選參，再用外部候選站探索 46 種站網配置。山脊門檻與 TWI 空間尺度另做固定權重設定的敏感度比較。倍率分支在 10 種配置固定 R0 權重，對照全年或分季 OLS／Huber；濕季定為 5–10 月，Huber 的對數雨量比殘差尺度固定為 0.15。

```bash
/tmp/tswrt-env/bin/python experiments/run_factor_exploration.py experiments/runs/20261123-exploratory-v2 experiments/runs/factor-exploration-new
/tmp/tswrt-env/bin/python experiments/check_twi_matched_lambda.py experiments/runs/20261123-exploratory-v2 experiments/runs/factor-exploration-new
/tmp/tswrt-env/bin/python experiments/check_network_reselection.py experiments/runs/20261123-exploratory-v2 experiments/runs/factor-exploration-new
```

已完成的結果在 `runs/20261124-factor-exploration-v1/`。先看 `factors_in_basin_high_by_configuration.csv` 的地形與站網對照，`twi_matched_lambda_in_basin_high.csv` 的同 λ 歸因檢查，以及 `amplitude_in_basin_high_by_mask.csv` 的 R1 倍率表。`network_reselection_high_by_mask.csv` 比較共用超參數與依每個站網留一重選。後者只用當次保留的來源站選參。依雨勢分層使用已知評分觀測，供後驗誤差診斷。各遮罩共用部分觀測與來源站，配置摘要只做描述性比較。

## 隨站網調整的距離權重

`run_adaptive_distance.py` 比較固定 λ、利用第 k 近來源站距離調整衰減、依幾何求固定有效來源站數，以及 IDW 和普通克利金。候選以 7、8、9 站三種規模等權的來源站留一 RMSE 選擇。另一組對照在距離權重指數中保留原距離項，額外加入固定 TWI 懲罰，供辨識地形的增益。

```bash
/tmp/tswrt-env/bin/python experiments/run_adaptive_distance.py experiments/runs/20261123-exploratory-v2 experiments/runs/adaptive-distance-new
```

開發期結果在 `runs/20261124-adaptive-distance-v1/`。參數及來源站分數分別在 `selected.json`、`source_tuning_macro.csv`，外部站的分組與逐站分數在 `development_high_by_mask.csv`、`development_by_target.csv.gz`。在已評分的 2017–2023 年中資料做探索，留用日期未打開評分。

可接續分季來源站選參與同日期比較，檔名以 `seasonal_` 開頭。

```bash
/tmp/tswrt-env/bin/python experiments/check_seasonal_distance.py experiments/runs/20261123-exploratory-v2 experiments/runs/adaptive-distance-new
```

## 山脊高度與測站方位

固定前一輪選定的第 2 近站距離權重，逐一加上山脊二元指標、山脊突出高度或來源站方位重疊懲罰。連續山脊值為剖面最高點高於較高端點的高度，每 500 m 為一單位，最多 3 單位。方位懲罰由目標至來源站的投影座標方向算出。懲罰係數只用來源站 LOSOCV 選擇，來源站按每個配置重估測站間幾何。0 懲罰逐組核對回到相同距離預測。

```bash
/tmp/tswrt-env/bin/python experiments/run_terrain_geometry.py experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-adaptive-distance-v1 experiments/runs/terrain-geometry-new
```

輸出在 `runs/20261124-terrain-geometry-v1/`。查閱 `source_selected.csv`、`development_high_by_mask.csv` 和 `target_ridge_prominence_m.csv`。只以既有開發期外部資料探索。

## 高程涵蓋範圍與外推診斷

按目標站與逐日有效來源站的 DEM 高程，記錄來源最低、最高高程及目標超出上界的差值。以同一個目標站、日期和八站規模，將缺向陽與保留向陽但少另一個非關鍵站的七種網路逐一配對。這種替換同時更換了測站雨量與地理位置，結果供診斷站網效應。

在已評分開發期另探索受限 R1。模型沿用原本的 R0 距離權重與 R1 係數，只在計算倍率時把目標高程限制在當日有效的來源站高度範圍。已鎖定的 2015–2016 年逐日預測僅重新標記高程支援，維持原來模型和分數。

```bash
/tmp/tswrt-env/bin/python experiments/run_elevation_extrapolation.py experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-adaptive-distance-v1 experiments/runs/20261124-ridge-holdout-v1 experiments/runs/elevation-extrapolation-new
```

輸出在 `runs/20261124-elevation-extrapolation-v1/`。先看 `development_elevation_support.csv`、`development_matched_returns.csv` 和 `development_station_errors.csv`。可用 `locked_diagnostic_` 開頭的檔案核對歷史預測的站日。

## 晚期保留時段的受限倍率複核

`runs/20261124-late-bounded-holdout-v1/locked_protocol.json` 是評分前固定的規則。各站網只用 2017-01 至 2023-06 的保留來源站資料擬合。外部評分使用 2023-07 至 2024-12 的同日雨量。主站為摩天，紅石提供短期描述，南天池與利嘉林道為流域外對照。相同站日重算 R0、R1 與受限 R1，並保存配對年月區塊差值。

重現時先將 `locked_protocol.json` 複製到新結果目錄，再執行：

```bash
/tmp/tswrt-env/bin/python experiments/run_late_bounded_holdout.py experiments/runs/late-bounded-holdout-reproduction
```

主表為 `station_metrics.csv` 與 `paired_comparisons.csv`，逐日表與鎖定雜湊可供核對。

## 原高程倍率的逐日與來源站歸因

對既有 R0／R1 預測做事後診斷。保留原權重，逐日重算各來源站加權雨量及乘倍率後的改變。將各來源站對雨量的修正量乘以共同項（兩倍 R0 誤差加總修正量），逐站加總等於當日平方誤差的變化。這是算術歸因，適用於此處權重非負的自適應距離與 IDW。雨勢與原始誤差方向依驗證觀測分層，僅供結果解讀。

```bash
/tmp/tswrt-env/bin/python experiments/run_r1_attribution.py experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-elevation-extrapolation-v1 experiments/runs/20261124-late-bounded-holdout-v1 experiments/runs/r1-attribution-new
```

輸出在 `runs/20261124-r1-attribution-v1/`。先查 `error_by_intensity_and_sign.csv`、`source_contributions.csv` 與 `month_influence.csv`。未使用尚未評分的新資料。

## 條件式高程倍率與連續縮減

`run_conditional_multiplier.py` 對各外層測站整站排除，並將 2017–2019 年用於內層倍率擬合、2020–2021 年用於啟用規則選擇、2022 年至 2023 年中用於外層來源站評分。規則只用目標高程範圍及有效來源站的雨勢與一致性。取得來源站規則後，回算兩段已評分外部觀測，標示為回溯比較。

`check_r1_shrinkage.py` 在相同切分上補測全期與分層的連續縮減。分層為目標超出高程上界與最近來源站中位雨量是否達 20 mm。若一組少於三個訓練目標或 100 筆資料，沿用全期比例。

```bash
/tmp/tswrt-env/bin/python experiments/run_conditional_multiplier.py experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-late-bounded-holdout-v1 experiments/runs/20261124-ridge-holdout-v1 experiments/runs/conditional-r1-new
/tmp/tswrt-env/bin/python experiments/check_r1_shrinkage.py experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-late-bounded-holdout-v1 experiments/runs/conditional-r1-new
```

完成結果為 `runs/20261124-conditional-r1-v1/`。規則、逐日結果、逐站分數及連續縮減表可逐項核對。

## 高山實測與 TReAD 布點前導

用共享資料夾的氣象署逐日資料與 TReAD V1.0，評估向陽(2)和霧鹿同時缺席時，加一個高山實測、中低海拔實測，或在高山位置用最近格點代理的逐日差異。留站目標為摩天與紅石，使用既有開發期及模型設定。

```bash
python experiments/run_sensor_proxy_pilot.py ../../0小水力測站資料 experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-adaptive-distance-v1 experiments/runs/sensor-proxy-pilot-new
```

完成結果在 `runs/20261124-sensor-proxy-pilot-v1/`。主表為 `pilot_scores.csv`，`paired_daily.csv.gz` 可重算各測站的三法四組分數，另存站點匹配與最近格點座標。

## TReAD 背景下的高山實測增益

沿用加站前導的站日、站位與模型設定，另試 RGNS 固定的氣候背景 CAI 及 TReAD 日背景的加法殘差校正。結果為 `runs/20261124-sensor-background-v1/`，含全期及日雨量達 50 mm 的分層分數、逐日值與方法設定。

```bash
python experiments/run_sensor_background.py ../../0小水力測站資料 experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-adaptive-distance-v1 experiments/runs/20261124-sensor-proxy-pilot-v1 experiments/runs/sensor-background-new
```

## 紅葉山新站日的地形因子驗證

將 `runs/20261124-yehshan-factor-check-v1/protocol.json` 複製到新輸出目錄後，重現相同的固定因子對照：

```bash
python experiments/run_yehshan_factor_check.py experiments/runs/20261123-exploratory-v2 ../../0小水力測站資料/外部資料_氣象署CODiS_20261121/逐日_主要要素 experiments/runs/yehshan-factor-check-new
```

輸出包括 `paired_effects.csv`、`scores.csv` 與 `paired_daily.csv.gz`，另記錄輸入與設定雜湊、站日數及地形差異。

## 紅葉山高程倍率的大雨日歸因

固定第十九項已保存的逐日預測，回溯對照 2015–2016 年分雨勢的 RMSE 與累積偏差，並逐一排除月份。

```bash
python experiments/check_yehshan_heavy_rain.py experiments/runs/20261124-yehshan-factor-check-v1 experiments/runs/yehshan-heavy-rain-new
```

## 2014 年報外部回測

先將已保存的 `runs/20261124-yearbook-2014-holdout-v1/protocol.json` 複製至新輸出目錄。年報來源與 PDF 雜湊分別列在規則檔及解析對帳檔。可使用已解析的 2014 與 2015 日雨量 CSV，或以下方式從原 PDF 重建 CSV。解析使用帶有 pypdf 的 Python，評分使用本專案研究環境。

```bash
python experiments/extract_wra_yearbook.py /path/to/2014.pdf 2014 experiments/runs/20261123-exploratory-v2/source_station_inventory.csv experiments/runs/yearbook-2014-holdout-new
python experiments/extract_wra_yearbook.py /path/to/2015.pdf 2015 experiments/runs/20261123-exploratory-v2/source_station_inventory.csv experiments/runs/yearbook-2014-holdout-new
python experiments/run_yearbook_holdout.py experiments/runs/20261123-exploratory-v2 ../../0小水力測站資料/外部資料_氣象署CODiS_20261121/逐日_主要要素 experiments/runs/yearbook-2014-holdout-new
```

## 2012–2014 高程倍率的跨年重現

2012 與 2013 的規則、年報擷取值和評分存於 `runs/20261124-yearbook-cross-year-v1/` 各年度子目錄；兩年都用上一節的 `run_yearbook_holdout.py`，輸出參數指向各自年度目錄。合併三年配對表，並在九個來源站皆有紀錄日重算：

```bash
python experiments/check_yearbook_cross_year.py experiments/runs/20261124-yearbook-cross-year-v1 experiments/runs/20261124-yearbook-2014-holdout-v1
```

## 當日缺站、歷史站網與高程倍率啟用條件

使用 `runs/20261124-r1-history-and-transfer-v1/` 的 `protocol.json` 與 2010、2011 年報日值。2010 年提取需傳入 `--unlisted-station 2200P058`，利吉國小的逐日表未刊載，全年保留缺值。開發期重算會與原有 2012–2014 逐日預測對帳。

```bash
python experiments/run_r1_history_and_transfer.py experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-yearbook-cross-year-v1 experiments/runs/20261124-yearbook-2014-holdout-v1 experiments/runs/20261124-r1-history-and-transfer-v1
```

## 高程倍率的逐日、降雨事件與全年尺度

沿用既有逐日預測、不重估參數。將原 `runs/20261124-r1-event-scales-v1/protocol.json` 複製至新輸出目錄後，執行：

```bash
python experiments/check_r1_event_scales.py experiments/runs/20261124-r1-history-and-transfer-v1 experiments/runs/20261124-yearbook-cross-year-v1 experiments/runs/20261124-yearbook-2014-holdout-v1 experiments/runs/r1-event-scales-new
```

`matched_scale_scores.csv` 的逐日與事件評分使用一致日期，`annual_daily_scores.csv` 使用全年的配對日期。

## 局部高程倍率與全站網倍率

複製 `runs/20261124-local-r1-v1/protocol.json` 至新結果目錄，沿用現有年報日值與第 25 項事件窗：

```bash
python experiments/check_local_r1.py experiments/runs/20261123-exploratory-v2 experiments/runs/20261124-r1-history-and-transfer-v1 experiments/runs/20261124-yearbook-cross-year-v1 experiments/runs/20261124-yearbook-2014-holdout-v1 experiments/runs/20261124-r1-event-scales-v1 experiments/runs/local-r1-new
```

## 校準站高程涵蓋與倍率回退

和第 26 項共用 `check_local_r1.py`。將 `runs/20261124-coverage-r1-v1/protocol.json` 複製到新結果目錄，使用第 26 項指令並把最後一個參數改為新目錄。設定中的 `coverage_fallbacks` 會啟用高程涵蓋選站與無倍率／全站網倍率的回退對照。

## 高程涵蓋規則的 2008–2009 年回測

沿用第 27 項指令，最後一個參數指向 `runs/20261124-coverage-2008-2009-holdout-v1/`。設定 `new_yearbook_holdout` 會讀取該目錄擷取的年報資料，並從氣象署觀測與來源站雨量建立評分窗。兩年擷取均指定 `--unlisted-station 2200P058`，2008 另指定 `--suspect-all-zero-station 2200P057`，理由見 `input_quality.json`。

## 逐場排除與配對區塊重抽樣

以第 27 與 28 項的固定逐日預測及既有事件設定，比較 R1 與 R0，另對照高程涵蓋規則與原局部五站估計。重現時先複製 `runs/20261124-event-robustness-v1/protocol.json` 至新結果目錄。

```bash
python experiments/check_event_robustness.py experiments/runs/20261124-coverage-2008-2009-holdout-v1 experiments/runs/20261124-coverage-r1-v1 experiments/runs/20261124-r1-event-scales-v1 experiments/runs/event-robustness-new
```
