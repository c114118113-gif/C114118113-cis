import numpy as np
import pandas as pd


def parse_mixed_signup_at(series: pd.Series) -> pd.Series:
    """
    處理三種混合時間格式並統一轉為台灣時間 (UTC+8)：
    1. 2024/01/02 18:00+08:00 (已含時區)
    2. 2024-01-02T10:00:00Z (UTC 時間 -> 轉為 +08:00 後同樣是 18:00)
    3. 01/02/2024 (純日期預設為台灣時間 00:00:00+08:00)
    4. not-a-date 等無效字串 -> NaT (NULL)
    """
    s = series.astype(str).str.strip()
    s = s.replace({"": np.nan, "nan": np.nan, "None": np.nan, "not-a-date": np.nan})

    # 先統一以 UTC 解析含時區或標準 ISO 格式的字串
    parsed = pd.to_datetime(s, format="mixed", utc=True, errors="coerce")

    # 針對純日期格式 (MM/DD/YYYY) 補解析，並設定為 Asia/Taipei
    mask_mdy = parsed.isna() & s.notna()
    if mask_mdy.any():
        mdy_parsed = pd.to_datetime(s[mask_mdy], format="%m/%d/%Y", errors="coerce")
        mdy_parsed = mdy_parsed.dt.tz_localize("Asia/Taipei").dt.tz_convert("UTC")
        parsed.loc[mask_mdy] = mdy_parsed

    # 全部轉為台灣時區 (UTC+8) 並格式化為標準 ISO 8601 字串
    taipei_dt = parsed.dt.tz_convert("Asia/Taipei")
    return taipei_dt.dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(
        r"(\+|\-)(\d{2})(\d{2})$", r"\1\2:\3", regex=True
    )


def clean_credit_dataset(
    input_path: str,
    clean_output_path: str = "credit_cleaned.csv",
    quarantine_output_path: str = "credit_quarantine_no_id.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1. 讀取資料：關閉預設 na_filter，保留原始空白與字串 'NULL'、'n/a' 的差異
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    df = df.apply(lambda col: col.str.strip())

    # ---------------------------------------------------------
    # 2. LEAK_FUTURE_DEFAULT：排除事後回填欄位，防止資料洩漏
    # ---------------------------------------------------------
    if "LEAK_FUTURE_DEFAULT" in df.columns:
        df = df.drop(columns=["LEAK_FUTURE_DEFAULT"])

    # ---------------------------------------------------------
    # 3. ID：移除完全重複列，並將無 ID 的資料移至隔離區
    # ---------------------------------------------------------
    # 先移除整列完全一模一樣的重複資料
    df = df.drop_duplicates().copy()

    # 分離無 ID 列（無法與還款紀錄對帳，不可自行編造 ID）
    missing_id_mask = df["ID"].isin(["", "NULL", "null", "NA", "n/a", "nan"])
    quarantine_df = df[missing_id_mask].copy()
    clean_df = df[~missing_id_mask].copy()

    # 若仍有相同 ID 但其他欄位不同的重複列，保留第一筆
    clean_df["ID"] = pd.to_numeric(clean_df["ID"], errors="coerce").astype("Int64")
    clean_df = clean_df.drop_duplicates(subset=["ID"], keep="first").copy()

    # ---------------------------------------------------------
    # 4. AGE：-1 與 unknown、空白皆代表未填 -> 轉 NULL、補中位數並加註旗標
    # ---------------------------------------------------------
    age_clean = clean_df["AGE"].replace(
        {"": np.nan, "unknown": np.nan, "UNKNOWN": np.nan, "-1": np.nan}
    )
    age_num = pd.to_numeric(age_clean, errors="coerce")
    # 過濾不合理年齡範圍（如 <= 0 或 > 120）
    age_num = age_num.where((age_num > 0) & (age_num <= 120), np.nan)

    clean_df["AGE_is_missing"] = age_num.isna().astype(int)
    age_median = int(age_num.median())
    clean_df["AGE"] = age_num.fillna(age_median).astype(int)

    # ---------------------------------------------------------
    # 5. MARITAL_STATUS：?? 與字串 NULL 統一轉換為 undisclosed
    # ---------------------------------------------------------
    marital_map = {
        "??": "undisclosed",
        "NULL": "undisclosed",
        "null": "undisclosed",
        "": "undisclosed",
    }
    clean_df["MARITAL_STATUS"] = (
        clean_df["MARITAL_STATUS"].str.lower().replace({"??": "undisclosed", "null": "undisclosed", "": "undisclosed"})
    )

    # ---------------------------------------------------------
    # 6. PAY_0：保留原始狀態並將文字 'late' 轉為數值編碼（逾期 >= 1 期）
    # ---------------------------------------------------------
    clean_df["PAY_0_is_unquantified_late"] = (clean_df["PAY_0"].str.lower() == "late").astype(int)
    pay_0_num = clean_df["PAY_0"].replace({"late": "1", "LATE": "1"})
    clean_df["PAY_0"] = pd.to_numeric(pay_0_num, errors="coerce").astype("Int64")

    # ---------------------------------------------------------
    # 7. BILL_AMT1：空白（尚未出帳）補 0；n/a（同步失敗）設為 NULL 並加註旗標
    # ---------------------------------------------------------
    bill_raw = clean_df["BILL_AMT1"]
    clean_df["BILL_AMT1_sync_failed"] = (bill_raw.str.lower() == "n/a").astype(int)

    # 空白代表尚未出帳 -> 補 0
    bill_processed = bill_raw.replace({"": "0"})
    # n/a 代表同步失敗 -> 轉為 NaN (NULL)
    bill_processed = bill_processed.replace({"n/a": np.nan, "N/A": np.nan, "NULL": np.nan})
    clean_df["BILL_AMT1"] = pd.to_numeric(bill_processed, errors="coerce")

    # ---------------------------------------------------------
    # 8. signup_at：統一三種時間格式為 ISO 8601 (UTC+8)，not-a-date 設為 NULL
    # ---------------------------------------------------------
    clean_df["signup_at"] = parse_mixed_signup_at(clean_df["signup_at"])

    # ---------------------------------------------------------
    # 9. default：目標欄位驗證與型別確保（僅允許 0 與 1）
    # ---------------------------------------------------------
    clean_df["default"] = pd.to_numeric(clean_df["default"], errors="raise").astype(int)
    assert set(clean_df["default"].unique()).issubset({0, 1}), "default 欄位包含非 0/1 異常值！"

    # 輸出檔案
    clean_df.to_csv(clean_output_path, index=False, encoding="utf-8-sig")
    quarantine_df.to_csv(quarantine_output_path, index=False, encoding="utf-8-sig")

    print(f"清洗完成！有效資料：{len(clean_df)} 筆 -> {clean_output_path}")
    print(f"隔離資料（無 ID）：{len(quarantine_df)} 筆 -> {quarantine_output_path}")
    return clean_df, quarantine_df


if __name__ == "__main__":
    clean_credit_dataset("credit-dirty_eFNOc3.csv")
