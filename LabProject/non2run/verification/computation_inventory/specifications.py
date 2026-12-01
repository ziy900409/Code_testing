"""Write prospective contracts once, before production modules exist."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
UNITS = {
 'filtering': ('butter_sos(fs, order, cutoff, btype); zero_phase(data, sos, padtype, padlen)',
  'data=(N,) 每次一通道；fs Hz、cutoff Hz；sos=(sections,6)，輸出 (N,) 與輸入同單位。',
  'fs>0；order 正整數；0<cutoff<fs/2 且雙截止遞增；padtype 明示 odd/even/constant/None，padlen 明示非負整數，None 只准 padlen=0；N>padlen。沿 sample axis=0，拒絕任何缺值／非有限及空資料，不自動減少 padding。',
  '二階低通的雙向 gain=1/(1+(tan(pi*f/fs)/tan(pi*fc/fs))**4)，合成 2/20/80 Hz、fs=400、fc=20；內區誤差<.002；BA filtfilt 同參數 atol=1e-8；中心脈衝 argmax 不移動。',
  'EMG_function 367–403；Kinematic_function 996–1000',
  '階數／cutoff／notch 順序與雙向邊界；替代單向或未補償截止，impact 合成量測；residual-analysis-cutoff judge=null'),
 'mvc_preprocess': ('rectify(data); moving_stats(data, fs, window_seconds, overlap); trial_maximum(data); across_trials(maxima)',
  '所有 data=(N,C)，maxima=(trials,C)，N/C/trials>0；同一 data 必須已具共用 fs，非同步通道須各自 (N,1) 呼叫；rectify／窗 mean／RMS 同輸入單位，maximum=(C,)。',
  'W=int(window_seconds*fs)，H=int(W*(1-overlap))，0<=overlap<1；W/H>0，N>=W；只取完整 [iH,iH+W)，明示捨棄不足尾窗並回傳 starts／W／H／discarded；不補零。max 是時間軸單點最大，再跨試次最大；全部有限，不 skipna。',
  '[-3,4,0,-12] 整流 [3,4,0,12]；W=2/H=1 的 mean=[3.5,2,6]，RMS=[sqrt(12.5),sqrt(8),sqrt(72)]；脈衝和平台區分單點／窗最大；合成正弦 RMS=1/sqrt(2)。',
  'EMG_function 130–226、454–483；non2run_emg_processing 110/167',
  '原 fs 帶通→notch→abs→低通→resample 的 MVC lowpass 路徑；moving/RMS 在 resample 後，沒有新重取樣；window/overlap/最大定義尚待 MVC provenance judge'),
 'calibration': ('cluster_basis(origin, first, plane); transform_point(point, origin, basis, direction); virtual_marker(local, origins, firsts, planes); zup_to_yup(points)',
  '單點 (3,)；basis=(3,3) 列為局部軸，global→local=basis@(point-origin)，逆向=basis.T@local+origin；virtual 輸入 (N,3) 同列原 frame，輸出 (N,3)；長度單位原樣。',
  'v1=first-origin；v2=cross(v1,plane-origin)；v3=cross(v1,v2)，各自正規化；有效右手旋轉；數值退化以兩向量正弦 <=1e-12 拒絕（數值門檻，非生理品質門檻）。不 dropna，不選第6列，不猜參考姿勢。Z-up→Y-up=(x,z,-y)。',
  'origin=(1,2,3)、first=origin+x、plane=origin+y 得 rows=(x,z,-y)；已知平移／90度旋轉往返、距離與共同旋轉不變；共線／非有限拒絕。',
  'Kinematic_function 555–634、862–946',
  '虛擬肘靜態 local 參考值／姿勢／列來源未決；候選第6列不成正式預設；rigid-body-cluster-tracking judge=null'),
 'segment_frames': ('arm_frame(shoulder, lateral, medial, arm_rule); forearm_frame(lateral, medial, ulnar, radial, side); hand_frame(ulnar, radial, finger)',
  '每個 landmark=(3,) 同座標／長度單位，輸出 dimensionless (3,3)，列為 local axes；側別明示 right/left。',
  'forearm／hand 沿候選 cross 規則；arm 只接受明示 cross_product_proposal（省去歷史最後一次 cross 的提案），不提供研究預設；missing、零軸、近共線及非 SO(3) 拒絕。歷史 arm 原樣只能於候選 oracle 執行，不供下游當有效旋轉。',
  '合成標記驗 SO(3)、det=+1、平移／共同旋轉共變；candidate arm 額外 cross 的兩列平行（det≈0）須可重現，提案仍待 judge；左右側手算軸。',
  'Kinematic_function 47–191',
  'arm 軸提案與側別／貼點／解剖軸含義待研究者判定；候選退化不自動授權選新軸；rigid-body-cluster-tracking judge=null'),
 'joint_rotation': ('relative_rotation(proximal, distal, offset_proximal, offset_distal)',
  'proximal/distal=(N,3,3) 列 local axes，offset 各為 (3,3) 或均 None；輸出 (N,3,3) 無單位。',
  '無 offset: P@D.T；只有 distal: Od.T@P@D.T；雙 offset: (Op@Od.T).T@P@D.T；只有 proximal 拒絕（候選回零，沒有方法定義）。全部 finite SO(3)，不投影壞矩陣；atol=1e-9 僅數值門檻。',
  'P=D 得 I；P=Op/D=Od 靜態抵消為 I；非交換 30/40 度旋轉與逐項矩陣 oracle；共同 global rotation 右乘時不變。',
  'Kinematic_function 193–232',
  'static offset 方向及使用姿勢尚待判定；euler-sequence-joint-angles judge=null'),
 'kinematic_angles': ('angle_between(a, b); euler_angles(rotations, sequence, convention)',
  'a/b=(N,3) 兩個有方向向量，回 (N,) degrees [0,180]；rotations=(N,3,3) 列慣例的相對旋轉數值，sequence 明示3個不同軸，convention intrinsic/extrinsic；回 (N,3) degrees。',
  '四點以 a=x1-x0、b=x3-x2 由呼叫者明列；三點以 a=x0-x1、b=x2-x1；不可忽略第四點。Euler 不對矩陣元素做 radians；SciPy warning 的 gimbal lock 轉明確拒絕；不 unwrap 或猜生理角度。',
  '正交=90、同向=0、反向=180；共同剛體旋轉／正尺度不變；SciPy XYZ/ZXY/ZYX 大小寫慣例 reconstruction atol=1e-9，已知混合角，singularity 拒絕。',
  'Kinematic_function 235–377、796–858、1019–1072',
  'source elbow zyx/wrist zxy：手寫公式與 SciPy 小寫含義不同，不擅選正式 convention；euler-sequence-joint-angles judge=null'),
 'normalization': ('diagnostic_percent(data, denominators, channels, denominator_channels)',
  'data=(N,C)、分母 (C,) 與兩份唯一精確通道 list；分子／分母必須同單位由呼叫端證據保證；輸出 dict values=(N,C) %、formal_usable=False、diagnostic_only=True。',
  '依精確名稱重排 denominator，abs(data)/d*100；分母 finite>0，名稱集合必須一致；缺值／重複／未對應拒絕，沒有猜配。純算術沒有核可正式 MVC 的能力，不呼叫真實資料。',
  'data=[[-2,5]] channels=a/b，denominator_channels=b/a、d=[10,4] 得 [50,50]；重排不變、零分母拒絕；超過100%不自動錯誤。',
  'non3run_LargeFlick 470、953；既有 mvc_reference/loading',
  '只驗合成算術；正式 denominator／肌群／公式策略仍未決；mvc-denominator-provenance judge未取得'),
 'peak_detection': ('local_peaks(data, search, polarity, height)',
  'data=(N,) 已明確的 scalar 訊號，search=(lo,hi) 原 index 半開區間，polarity positive/negative，height>=0 同訊號單位；輸出原絕對 indices，不壓縮。',
  '使用局部極大：positive 原訊號、negative 取負；閾值包含等值，多峰全部依 index 排序；平台取中央向下整數，search 兩端不當峰；無峰回空 array；NaN／非法窗拒絕。只提供固定 height 的暫定介面，不聲稱重現 historical adaptive15 selector。',
  '[0,3,0,3,3,0,-4,0] 正峰=[1,3]、負峰=[6]；同值峰均保留；端點峰排除；不同 search 不從任務外找峰。',
  'plotFig_function 411–462、465–527',
  '正式訊號／task search／adaptive15 的閾值、刪同值與缺峰規則仍未決；固定 height 不是正式預設；peak-selection-definition judge未取得'),
 'peak_windows': ('peak_windows(data, times, peak_times, before, after, fs, grid_tolerance)',
  '單通道 data/times=(N,) 原時間秒、peak_times=(K,) 同一已同步時間基準；before>=0/after>0 秒，fs Hz，grid_tolerance 以 samples 明示；輸出 indices=(K,2) 半開、mean/max=(K,) 與原訊號同單位。',
  '以原 times 布林 [peak-before,peak+after) 等價 searchsorted(left)，不把秒 round 成固定倍率；不補點。times 嚴格遞增且每一步誤差<=grid_tolerance/fs，0<=tol<.5。支撐 [times[0],times[-1]+1/fs]；不足／空窗／非有限／無峰明確拒絕；重複 peak_times 保留。',
  'times=arange(10)/10，data=arange(10)，peak=.5/before=.2/after=.2 得 indices [3,7]、mean=4.5/max=6；非零原點、不同 fs、不整點與恰好支撐邊界另驗。',
  'plotFig_function 335–363、577–610；既有 cortex_timing',
  '秒窗及 formal task search 待決；新 API 不做 motion/EMG 同步，peak_times 必須由既有定義取得；peak-window-definition judge未取得'),
 'spectral_metrics': ('spectral_median(data, fs, weighting, grid); linear_slope(x, y)',
  'data=(N,) 已完成明示前處理／完整窗，N>=4；fs Hz；回 median scalar Hz；x/y=(N,),N>=2，同值 x 拒絕，斜率單位 y單位/x單位，x 需呼叫者明示秒或列。',
  'grid=fft：rfft 全 bins 含 DC/Nyquist、rfftfreq；grid=candidate：FFT 原 N，取前 2**floor(log2(N))/2 bins，linspace(0,ceil(fs/2),bins)，保留已證明 grid 行為。weighting=amplitude/power 明示；累加首達半總量（>=）之 bin，無內插；零能量／非有限拒絕；不承接歷史未明尾窗。',
  '合成整週期 2/5 Hz 幅度3/2：amplitude median=2、power=2；另用三頻幅度3/2/2使 amplitude=第二頻、power=第一頻；非2冪 grid 差異須量測；y=2x+1 slope=2；與 scipy.stats.linregress 比較。',
  'EMG_function 806–900、922、992',
  '幅度 vs 功率、FFT bins vs 歷史 linspace、完整正式窗及斜率每列/秒仍未決，無正式預設；spectral-median-definition judge未取得'),
 'window_summary': ('describe(data); block_means(data, fs, seconds, tail); event_summary(means, maxima); group_means(values, keys)',
  'data/means/maxima=(N,C) 同指標單位；describe 每通道 mean/min/max/std；block 輸出 (blocks,C) 及 starts/discarded；event mean=事件窗mean之mean、max=事件窗max之max；keys 長度N，依首次出現順序等權群組 mean。',
  'N/C>0、全部有限；std ddof=0 沿 sample axis；block W=int(seconds*fs)>0 完整非重疊半開窗，tail 必填 reject/discard，discard 必回報尾點數；event summaries shape須相同、means<=maxima；group key 非空字串不猜身分／條件或納入。',
  'data=[[1,4],[3,8]] mean=[2,6]/max=[3,8]/std=[1,2]；事件 mean [2,6]，max [5,9] → mean=4/max=9；負峰 max 保留 signed 定義；不整尾拒絕或明示 discarded。',
  'non3run_LargeFlick 341、407、493、515；plotFig 361–407；Statistic_table 86、147',
  '逐事件／試次／受試者等權的層級需 explicit keys 與研究設計；負峰 signed max 非幅值 max；aggregation-levels judge未取得'),
 'ellipse_metrics': ('ellipse_metrics(points, area_factor, radius_factor, ratio_mode)',
  'points=(N,2) 明確平面座標，N>=3；area_factor/radius_factor>0 無單位；輸出 area 為長度²、ratio 無單位、center同長度、eigenvalues長度²。',
  'sample covariance ddof=1；area=area_factor*pi*sqrt(det(cov))；ratio_mode=axes 回 sqrt(lambda_max/lambda_min)，candidate 回歷史把 semiaxis 端點的兩個分量當點的距離比。秩不足明確拒絕。兩係數必填，不把5.99=2.45²。',
  'points=(±sqrt(6),0),(0,±sqrt(1.5)) sample cov=diag(4,1)，area=area_factor*pi*2、axes ratio=2；axes ratio／area平移旋轉不變，尺度×2則area×4；candidate ratio 可不具不變性。',
  'gen_function_001 253–303；同名 gen_function 定位見 inventory',
  '5.99／2.45來源及是否為研究所需橢圓未有 judge；candidate ratio 舊行為非正式軸比；ellipse-covariance-definition judge未取得'),
}


def main():
    freeze = {}
    for name, (api, shape, contract, answers, source, method) in UNITS.items():
        assert not (UNIT / 'tools' / (name + '.py')).exists(), 'Write specs before implementation.'
        folder = UNIT / 'verification' / name
        folder.mkdir(exist_ok=True)
        path = folder / 'SPEC.md'
        assert not path.exists()
        text = f'''# {name} · 事前規格

2026-12-01；基線 adc7dca；固定科學候選 2ec841e6373529f807b6a1c1b56a57ead5189eef。
來源為 ai-extracted 碼事實：{source}；blob hash 見 ../computation_inventory/SOURCES.json。
KB origin/main a5cb69ab9edaba5d951831fd12896ad221bfeb51；不代填研究者 status.judge。

## 介面、符號與軸

`{api}`
{shape}
原始時間與取樣率由呼叫者提供；純合成驗收不宣稱任何實際通道 fs 已通過本計算。不能以共同 fs 壓縮非同步通道。

## 順序、邊界與缺值

{contract}
輸入不原地修改；數值驗收一般 atol=1e-10/rtol=1e-9，特定濾波與重建容差依下列已知答案。
正式任務窗、EMG 重取樣與目標頻率不由本單元決定。

## 事前已知答案與合理範圍

{answers}
checks.py 的期待值來自手算／解析式／獨立函式庫，不從歷史 Excel 回推。
合理範圍只用數學域／有限值與上述單位，不新增生理上下限；濾波包絡可能有邊界負過衝，不能擅自clip。
後續先於暫存參考及其錯誤副本執行同一 checks，再對正式程式驗收；參考實作不保存於 repo。

## 方法項與學習需求

| 項 | 決策與替代／影響 | 依賴與 researcher status.judge | 判定 |
|---|---|---|---|
| M1 ⏰ | {method}；替代差異以 impact.py 的明示合成假設量測 | 概念未達 judge 或未建立 | 暫定 |
| M2 ⏰ | 嚴格拒絕缺值／短資料；替代為裁短／補零／skipna，沒有來源核可 | 指標輸入完整性／未取得 judge | 暫定；不實作資料修補 |

學習需求只留 ../kb-drafts/KB-WRITES.md；需要的事實為實際產出版本、此步的凍結參數／資料來源與研究者方法判定。
不更改研究計畫的正式方法；只依本次授權建立明確參數介面。無研究者簽核，不提升為正式研究預設。

## 驗收及交接

每單元 inputs/checks/impact、實際 line trace、M0 後暫存 mutation、repo tests 與 checks 的 assertion/errors/退出碼分欄；扣除 M0 reds，crash 不算 kill。
SPEC_CHECKS 與正式 CHECKS 分開；VERIFY 分列實作／方法；以執行產物產生數字，不敘述假 trace。
舊證據逐 bytes 保留，真實封存只讀；本輪不建立真實計算輸出。沒有真實 iMVC、歷史 driver、十二人或統計。
研究者判定：待填。
'''
        path.write_text(text, encoding='utf-8', newline='\n')
        freeze[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE / 'SPEC_FREEZE.json').write_text(json.dumps(freeze, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS prospective specs frozen for', len(freeze), 'units.')


if __name__ == '__main__':
    main()
