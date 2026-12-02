# M–R更正與內部簡報 · 驗收總覽

基線0b106ae；研究者更正M–R，舊I–M完整保留；SPEC先於本輪新實作/真實角度。KB judge維持null/未建立，不代填理解。

實作層：已知答案、M0/mutation與獨立函式庫通過。方法層：按研究者明示定義與原設定執行，生理解讀與小樣本適切性暫定。

研究者已看過舊I–M結果，本輪是同資料的定義更正再分析，不稱獨立重複驗證。真實資料/值/圖只在研究root。

[角度](VERIFY_angles.md) · [納入集合](VERIFY_membership.md) · [圖表CI帶](VERIFY_plot_band.md)

合成版型嘗試全部保留：_01為path組合括號錯誤，_02為字型缺Unicode minus，_03修正後通過；不把前版失敗算通過，不改統計。

完整數字見ACCEPTANCE/REGRESSION；舊證據hash、來源/新舊封存及UTF-8由GUARDS驗，index/commit bytes另以獨立index核對。
