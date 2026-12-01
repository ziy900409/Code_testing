# MVC 歷史讀取／通道來源鏈 · 檢核

基線 e5ed1807872a3646436b3f1b133f33e598a034b9；事前判準 [SPEC](SPEC.md)。
函式：[load_reference](../../tools/mvc_reference_loading.py#L11)、[resolve_chain](../../tools/mvc_reference_loading.py#L79)。
KB origin/main a5cb69a；MVC 概念未建立／judge 未取得，學習需求沿用 [KB-WRITES](../kb-drafts/KB-WRITES.md)。

## 1. 結論

實作層由下列執行證據驗收；方法層保持暫定。候選、diagnostic_only 與正式 reference 分開；formal_usable 永遠 False。[執行驗證 CHECKS／REGRESSION／IMPACT]

## 2. 符號表

| 符號 | 變數 | shape／單位 | 意義 |
|---|---|---|---|
| H | actual | scalar／SHA-256 | 本次 immutable 檔案快照 |
| c | name | scalar／label | 明確唯一的轉換後名稱 |
| j | column | scalar／Excel 1-based | 精確 MVC 欄 |
| r | summary | scalar／0-based source row index | audit 定位的摘要 |

## 3. 合成 trace

輸入是虛構 u/v、a/b、置中摘要、重排、缺對應、未證明來源與公式拒絕；loader 另覆蓋明示 sheet／hash。
#### case `reordered`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 2 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>3</details> |
| 3 | [resolve_chain:119](../../tools/mvc_reference_loading.py#L119)<br>`summary = reference['summary_row_index']` | `summary` | <details><summary>先預測，再展開</summary>1</details> |
| 4 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 5 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>2</details> |
| 6 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 7 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 8 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `names` | [a, b] |
| 9 | [resolve_chain:128](../../tools/mvc_reference_loading.py#L128)<br>`blockers = [r for r in reasons if r != 'external_mapping_unresolved']` | `blockers` | [] |
| 10 | resolve_chain:139<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`code_status`: `proven`<br>`file_status`: `candidate`<br>`external_status`: `documents_supplied_not_judged`<br>`reasons`: []<br>`channels`: [0] `raw`: `u`<br>`renamed`: `a`<br>`processed_index`: 1<br>`mvc_column`: 3<br>`summary_cell`: `C3`<br>`external_status`: `document_supplied_not_judged`<br>[1] `raw`: `v`<br>`renamed`: `b`<br>`processed_index`: 0<br>`mvc_column`: 2<br>`summary_cell`: `B3`<br>`external_status`: `document_supplied_not_judged`<br>`evidence`: `naming`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`processing`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`selected_source_proven`: True<br>`external`: `u`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`v`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`formal_usable`: False<br>`method_status`: `provisional`<br>`alignment`: `passed`: True<br>`reason`: `exact_names_only`<br>`channels`: [a, b]<br>`denominators`: [4, 20]</details> |

#### case `missing_mapping`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 2 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>3</details> |
| 3 | [resolve_chain:119](../../tools/mvc_reference_loading.py#L119)<br>`summary = reference['summary_row_index']` | `summary` | <details><summary>先預測，再展開</summary>1</details> |
| 4 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`None`</details> |
| 5 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>`None`</details> |
| 6 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 7 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`None`</details> |
| 8 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `names` | [a] |
| 9 | [resolve_chain:128](../../tools/mvc_reference_loading.py#L128)<br>`blockers = [r for r in reasons if r != 'external_mapping_unresolved']` | `blockers` | [missing_naming] |
| 10 | resolve_chain:139<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`code_status`: `unresolved`<br>`file_status`: `candidate`<br>`external_status`: `documents_supplied_not_judged`<br>`reasons`: [missing_naming]<br>`channels`: [0] `raw`: `u`<br>`renamed`: `a`<br>`processed_index`: 1<br>`mvc_column`: 3<br>`summary_cell`: `C3`<br>`external_status`: `document_supplied_not_judged`<br>[1] `raw`: `v`<br>`renamed`: `None`<br>`processed_index`: `None`<br>`mvc_column`: `None`<br>`summary_cell`: `None`<br>`external_status`: `document_supplied_not_judged`<br>`evidence`: `naming`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`processing`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`selected_source_proven`: True<br>`external`: `u`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`v`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`formal_usable`: False<br>`method_status`: `provisional`<br>`alignment`: `passed`: False<br>`reason`: `mapping_unresolved`<br>`denominators`: []</details> |

#### case `conditional_source`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 2 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>3</details> |
| 3 | [resolve_chain:119](../../tools/mvc_reference_loading.py#L119)<br>`summary = reference['summary_row_index']` | `summary` | <details><summary>先預測，再展開</summary>1</details> |
| 4 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 5 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>2</details> |
| 6 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 7 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 8 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `names` | [a, b] |
| 9 | [resolve_chain:128](../../tools/mvc_reference_loading.py#L128)<br>`blockers = [r for r in reasons if r != 'external_mapping_unresolved']` | `blockers` | [processing_unresolved] |
| 10 | resolve_chain:139<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`code_status`: `unresolved`<br>`file_status`: `candidate`<br>`external_status`: `documents_supplied_not_judged`<br>`reasons`: [processing_unresolved]<br>`channels`: [0] `raw`: `u`<br>`renamed`: `a`<br>`processed_index`: 1<br>`mvc_column`: 3<br>`summary_cell`: `C3`<br>`external_status`: `document_supplied_not_judged`<br>[1] `raw`: `v`<br>`renamed`: `b`<br>`processed_index`: 0<br>`mvc_column`: 2<br>`summary_cell`: `B3`<br>`external_status`: `document_supplied_not_judged`<br>`evidence`: `naming`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`processing`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`selected_source_proven`: False<br>`external`: `u`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`v`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`formal_usable`: False<br>`method_status`: `provisional`<br>`alignment`: `passed`: False<br>`reason`: `mapping_unresolved`<br>`denominators`: []</details> |

#### case `formula_reference`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 2 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>3</details> |
| 3 | [resolve_chain:119](../../tools/mvc_reference_loading.py#L119)<br>`summary = reference['summary_row_index']` | `summary` | <details><summary>先預測，再展開</summary>1</details> |
| 4 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 5 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>2</details> |
| 6 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 7 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 8 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `names` | [a, b] |
| 9 | [resolve_chain:128](../../tools/mvc_reference_loading.py#L128)<br>`blockers = [r for r in reasons if r != 'external_mapping_unresolved']` | `blockers` | [] |
| 10 | resolve_chain:139<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`code_status`: `proven`<br>`file_status`: `invalid_reference`<br>`external_status`: `documents_supplied_not_judged`<br>`reasons`: [invalid_reference]<br>`channels`: [0] `raw`: `u`<br>`renamed`: `a`<br>`processed_index`: 1<br>`mvc_column`: 3<br>`summary_cell`: `C3`<br>`external_status`: `document_supplied_not_judged`<br>[1] `raw`: `v`<br>`renamed`: `b`<br>`processed_index`: 0<br>`mvc_column`: 2<br>`summary_cell`: `B3`<br>`external_status`: `document_supplied_not_judged`<br>`evidence`: `naming`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`processing`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`selected_source_proven`: True<br>`external`: `u`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`v`: `[{'path': 'invented-record', 'sha256': '3333333333333333333333333333333333333333333333333333333333333333', 'locator': 'page 1'}]`<br>`formal_usable`: False<br>`method_status`: `provisional`<br>`alignment`: `passed`: False<br>`reason`: `invalid_reference`<br>`denominators`: []</details> |

#### case `missing_external`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 2 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>3</details> |
| 3 | [resolve_chain:119](../../tools/mvc_reference_loading.py#L119)<br>`summary = reference['summary_row_index']` | `summary` | <details><summary>先預測，再展開</summary>1</details> |
| 4 | [resolve_chain:103](../../tools/mvc_reference_loading.py#L103)<br>`name = matches[0] if len(matches) == 1 else None` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 5 | [resolve_chain:117](../../tools/mvc_reference_loading.py#L117)<br>`column = headers.index(name) + 1 if name in reference['channels'] else None` | `column` | <details><summary>先預測，再展開</summary>2</details> |
| 6 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`a`</details> |
| 7 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `name` | <details><summary>先預測，再展開</summary>`b`</details> |
| 8 | [resolve_chain:125](../../tools/mvc_reference_loading.py#L125)<br>`names = [name for name in renamed if name is not None]` | `names` | [a, b] |
| 9 | [resolve_chain:128](../../tools/mvc_reference_loading.py#L128)<br>`blockers = [r for r in reasons if r != 'external_mapping_unresolved']` | `blockers` | [] |
| 10 | resolve_chain:139<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`code_status`: `proven`<br>`file_status`: `candidate`<br>`external_status`: `unresolved`<br>`reasons`: [external_mapping_unresolved]<br>`channels`: [0] `raw`: `u`<br>`renamed`: `a`<br>`processed_index`: 1<br>`mvc_column`: 3<br>`summary_cell`: `C3`<br>`external_status`: `unresolved`<br>[1] `raw`: `v`<br>`renamed`: `b`<br>`processed_index`: 0<br>`mvc_column`: 2<br>`summary_cell`: `B3`<br>`external_status`: `unresolved`<br>`evidence`: `naming`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`processing`: `commit`: `1111111111111111111111111111111111111111`<br>`path`: `synthetic.py`<br>`symbol`: `example`<br>`line`: 1<br>`end_line`: 2<br>`blob_hash`: `2222222222222222222222222222222222222222`<br>`selected_source_proven`: True<br>`external`: <br>`formal_usable`: False<br>`method_status`: `provisional`<br>`alignment`: `passed`: True<br>`reason`: `exact_names_only`<br>`channels`: [a, b]<br>`denominators`: [4, 20]</details> |

#### case `strict_loading`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [load_reference:26](../../tools/mvc_reference_loading.py#L26)<br>`actual = hashlib.sha256(payload).hexdigest()` | `actual` | `0b85d8d185768ef434919f50589549f955c0e8abc176d289c39a6c7639069add` |
| 2 | [load_reference:42](../../tools/mvc_reference_loading.py#L42)<br>`values = []` | `values` | [] |
| 3 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a]] |
| 4 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a], [one, 20, 4]] |
| 5 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a], [one, 20, 4], [Max value, 20, 4]] |
| 6 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a], [one, 20, 4], [Max value, 20, 4], [two, 10, 2]] |
| 7 | load_reference:58<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`status`: `candidate`<br>`reason`: `strict_candidate_only`<br>`source`: `path`: `C:\Users\HSINYH~1.YAN\AppData\Local\Temp\mvc_loading_trace_6pcagspd\invented.xlsx`<br>`sha256`: `0b85d8d185768ef434919f50589549f955c0e8abc176d289c39a6c7639069add`<br>`expected_sha256`: `0b85d8d185768ef434919f50589549f955c0e8abc176d289c39a6c7639069add`<br>`sheet`: `chosen`<br>`value_policy`: `strict_formula_rejection`<br>`snapshot_size`: 19376<br>`headers`: [FileName, b, a]<br>`rows`: [[one, 20, 4], [Max value, 20, 4], [two, 10, 2]]<br>`cells`: [0] `cell`: `A1`<br>`data_type`: `s`<br>`raw_value`: `FileName`<br>[1] `cell`: `B1`<br>`data_type`: `s`<br>`raw_value`: `b`<br>[2] `cell`: `C1`<br>`data_type`: `s`<br>`raw_value`: `a`<br>[3] `cell`: `A2`<br>`data_type`: `s`<br>`raw_value`: `one`<br>[4] `cell`: `B2`<br>`data_type`: `n`<br>`raw_value`: 20<br>[5] `cell`: `C2`<br>`data_type`: `n`<br>`raw_value`: 4<br>[6] `cell`: `A3`<br>`data_type`: `s`<br>`raw_value`: `Max value`<br>[7] `cell`: `B3`<br>`data_type`: `n`<br>`raw_value`: 20<br>[8] `cell`: `C3`<br>`data_type`: `n`<br>`raw_value`: 4<br>[9] `cell`: `A4`<br>`data_type`: `s`<br>`raw_value`: `two`<br>[10] `cell`: `B4`<br>`data_type`: `n`<br>`raw_value`: 10<br>[11] `cell`: `C4`<br>`data_type`: `n`<br>`raw_value`: 2<br>`reference`: `passed`: True<br>`errors`: []<br>`channels`: [b, a]<br>`denominators`: `b`: 20<br>`a`: 4<br>`maxima`: `b`: 20<br>`a`: 4<br>`summary_row_index`: 1<br>`denominator_candidate`: True<br>`formal_usable`: False</details> |

#### case `formula_loading`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [load_reference:26](../../tools/mvc_reference_loading.py#L26)<br>`actual = hashlib.sha256(payload).hexdigest()` | `actual` | `965246babcaa067fb7b9f415ab3c9fabb635df82c17aa5c6d6716c246489c655` |
| 2 | [load_reference:42](../../tools/mvc_reference_loading.py#L42)<br>`values = []` | `values` | [] |
| 3 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a]] |
| 4 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a], [one, 20, 4]] |
| 5 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a], [one, 20, 4], [two, 10, 2]] |
| 6 | [load_reference:44](../../tools/mvc_reference_loading.py#L44)<br>`values.append([c.value for c in row])` | `values` | [[FileName, b, a], [one, 20, 4], [two, 10, 2], [Max value, 20, =MAX(C2:C3)]] |
| 7 | load_reference:58<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`status`: `invalid_reference`<br>`reason`: `invalid_reference`<br>`source`: `path`: `C:\Users\HSINYH~1.YAN\AppData\Local\Temp\mvc_loading_trace_q3p24t31\invented.xlsx`<br>`sha256`: `965246babcaa067fb7b9f415ab3c9fabb635df82c17aa5c6d6716c246489c655`<br>`expected_sha256`: `965246babcaa067fb7b9f415ab3c9fabb635df82c17aa5c6d6716c246489c655`<br>`sheet`: `chosen`<br>`value_policy`: `strict_formula_rejection`<br>`snapshot_size`: 19561<br>`headers`: [FileName, b, a]<br>`rows`: [[one, 20, 4], [two, 10, 2], [Max value, 20, =MAX(C2:C3)]]<br>`cells`: [0] `cell`: `A1`<br>`data_type`: `s`<br>`raw_value`: `FileName`<br>[1] `cell`: `B1`<br>`data_type`: `s`<br>`raw_value`: `b`<br>[2] `cell`: `C1`<br>`data_type`: `s`<br>`raw_value`: `a`<br>[3] `cell`: `A2`<br>`data_type`: `s`<br>`raw_value`: `one`<br>[4] `cell`: `B2`<br>`data_type`: `n`<br>`raw_value`: 20<br>[5] `cell`: `C2`<br>`data_type`: `n`<br>`raw_value`: 4<br>[6] `cell`: `A3`<br>`data_type`: `s`<br>`raw_value`: `two`<br>[7] `cell`: `B3`<br>`data_type`: `n`<br>`raw_value`: 10<br>[8] `cell`: `C3`<br>`data_type`: `n`<br>`raw_value`: 2<br>[9] `cell`: `A4`<br>`data_type`: `s`<br>`raw_value`: `Max value`<br>[10] `cell`: `B4`<br>`data_type`: `n`<br>`raw_value`: 20<br>[11] `cell`: `C4`<br>`data_type`: `f`<br>`raw_value`: `=MAX(C2:C3)`<br>`reference`: `passed`: False<br>`errors`: [0] `{'channel': 'a', 'reason': 'invalid_denominator'}`<br>`channels`: [b, a]<br>`denominators`: `b`: 20<br>`maxima`: `b`: 20<br>`summary_row_index`: 2<br>`denominator_candidate`: False<br>`formal_usable`: False</details> |

#### case `hash_refusal`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [load_reference:26](../../tools/mvc_reference_loading.py#L26)<br>`actual = hashlib.sha256(payload).hexdigest()` | `actual` | `0b85d8d185768ef434919f50589549f955c0e8abc176d289c39a6c7639069add` |
| 2 | load_reference:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`status`: `unresolved`<br>`reason`: `source_hash_mismatch`<br>`source`: `path`: `C:\Users\HSINYH~1.YAN\AppData\Local\Temp\mvc_loading_trace_xf9gkdnn\invented.xlsx`<br>`sha256`: `0b85d8d185768ef434919f50589549f955c0e8abc176d289c39a6c7639069add`<br>`expected_sha256`: `0000000000000000000000000000000000000000000000000000000000000000`<br>`sheet`: `chosen`<br>`value_policy`: `strict_formula_rejection`<br>`snapshot_size`: 19376<br>`headers`: []<br>`rows`: []<br>`cells`: []<br>`reference`: `passed`: False<br>`errors`: [0] `{'reason': 'invalid_or_duplicate_headers'}`<br>`channels`: []<br>`denominators`: <br>`maxima`: <br>`summary_row_index`: `None`<br>`denominator_candidate`: False<br>`formal_usable`: False</details> |



## 4. 實作驗收（腳本產生）

實際回歸：82 項、通過 81、跳過 1、assertion 0、errors 0、退出碼 0。

| 執行 | repo 項數／assertion／errors／exit | checks 項數／assertion／errors／exit |
|---|---|---|
| M0 | 82 / 0 / 0 / 0 | 5 / 0 / 0 / 0 |
| ignore_hash | 82 / 1 / 0 / 1 | 5 / 1 / 0 / 1 |
| first_sheet | 82 / 2 / 0 / 1 | 5 / 7 / 0 / 1 |
| cache_promoted | 82 / 2 / 0 / 1 | 5 / 2 / 0 / 1 |
| positional_alignment | 82 / 1 / 0 / 1 | 5 / 1 / 0 / 1 |
| implicit_identity | 82 / 1 / 0 / 1 | 5 / 1 / 0 / 1 |
| collapse_duplicate_rules | 82 / 1 / 0 / 1 | 5 / 1 / 0 / 1 |
| collision_ignored | 82 / 1 / 0 / 1 | 5 / 1 / 0 / 1 |
| conditional_is_proven | 82 / 1 / 0 / 1 | 5 / 1 / 0 / 1 |
| skip_audit | 82 / 6 / 0 / 1 | 5 / 5 / 0 / 1 |
| auto_formal_approval | 82 / 1 / 0 / 1 | 5 / 1 / 0 / 1 |

全部由 assertion 揭露：True；來源穩定：True；M0 reds 已扣除：True。
repo 與 checks 使用不同數值 fixture；期待值由手列來源／座標／規則給定，不由正式 helper 產生。errors／crash 不算 kill。
舊 XML／cache 診斷原函式重用；正常／無／過期 cache、錯誤範圍、缺值覆蓋，不建立新的診斷算法。

## 5. 方法與影響

| 項 | 決策 | 替代方案 | 實測影響 | 依賴概念／status.judge | 判定 |
|---|---|---|---|---|---|
| M1 | 同一來源的處理順序需證據 | 把條件式分支當實際產出 | 下方 IMPACT | mvc-reference-channel-identity／未取得 | 暫定 |
| M2 | 精確命名與實際貼點分層 | 按位置或猜 identity | 下方 IMPACT | mvc-reference-channel-identity／未取得 | 暫定 |
| M3 | 公式嚴格拒絕、cache 只診斷 | cache 自動提升 | 下方 IMPACT | mvc-denominator-provenance／未取得 | 暫定 |
```json
{
  "assumptions": "Invented u/v, a/b, literal values and source assertions; no selected laboratory output.",
  "exact_order": [
    4.0,
    20.0
  ],
  "positional_order": [
    20.0,
    4.0
  ],
  "changed_denominators": 2,
  "conditional_strict_denominators": [],
  "assumed_proven_denominators": [
    4.0,
    20.0
  ],
  "conditional_status_changed": true,
  "formula_alignment_reason": "invalid_reference",
  "assumed_cache_replacement_audit_passed": true,
  "external_missing_status": "unresolved",
  "all_formal_usable_false": true,
  "real_normalizations_computed": 0
}
```

## 6. 檔案、因果與未決

研究目錄現行 mvc_reference_loading_20261201_03 保存完整歷史來源、原通道／cell、claims、來源前後 hash／size／mtime、獨立核對與 FINAL_HASHES；所有舊階段含 INCOMPLETE 與前版成功 _02 保留。
本輪 _01 因獨立 verifier 誤認有效檔案候選也應是 invalid_reference 而停止，原 assertion／INCOMPLETE 保留；修正為按原 audit 分別判斷 mapping_unresolved／invalid_reference。trace 首 target 路由錯誤亦留 PRECHECK，兩者不算 mutation kill。
新 guard 初始的舊程式 raw bytes／Git bytes 判準被 CRLF 換行轉換揭露；原 Git filter hash 相同，未重寫舊檔。舊證據與新增 index／commit bytes 仍分別逐 bytes 驗證，詳 PRECHECK。
固定候選讀取端的最後列／位置除法已定位；入口覆蓋路徑使同一 selection 的當年 processing_data 順序未決。這不證明真實錯配，也不證明候選是當年產出版本。
目前 pandas 的預設 sheet/cache 來源與當年 engine／版本／使用 bytes 分列；公式解釋 strict 拒絕，不把 invalid_reference 解讀成錯配。
同試次通道到電極紀錄、實際產出版本、MVC 試次／濾波／包絡／最大窗與公式更新／接受依據仍缺；外部文件提供不等於研究者 judge。
Delsys 官方轉換來源接受；舊五項 NOT_RUN、同步、正式窗、EMG 重取樣與頻率保持，沒有真實 iMVC、完整十二人或統計。

## 7. 分支導航

[讀取與對應拒絕測試](../../tests/test_mvc_reference_loading.py) · [獨立已知答案](checks.py) · [來源報告工具](probe.py) · [獨立檔案核對](independent.py) · [新 guards](guards.py)

## 8. 研究者判定

| 項目 | 判定與依據 |
|---|---|
| M1／M2／M3 方法核可 | 待研究者，未代填 |
