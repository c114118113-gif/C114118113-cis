import numpy as np
import pandas as pd

RANDOM_SEED = 42


def parse_mixed_signup_at(series: pd.Series) -> pd.Series:
    """
    處理三種混合時間格式並統一轉為標準 ISO-8601 UTC 格式 (YYYY-MM-DDTHH:MM:SSZ)：
    1. 2024/01/02 18:00+08:00 -> 2024-01-02T10:00:00Z
    2. 2024-01-02T10:00:00Z   -> 2024-01-02T10:00:00Z
    3. 01/02/2024 (純日期預設為台灣時間 00:00:00+08:00) -> 2024-01-01T16:00:00Z
    4. not-a-date 等無效字串 -> NaN (NULL)
    """
    s = series.astype(str).str.strip()
    s = s.replace({"": np.nan, "nan": np.nan, "None": np.nan, "not-a-date": np.nan})

    # 1. 先以 UTC 解析含時區或標準 ISO 格式的字串
    parsed = pd.to_datetime(s, format="mixed", utc=True, errors="coerce")

    # 2. 針對純日期格式 (MM/DD/YYYY) 補解析，先賦予 Asia/Taipei 再轉為 UTC
    mask_mdy = parsed.isna() & s.notna()
    if mask_mdy.any():
        mdy_parsed = pd.to_datetime(s[mask_mdy], format="%m/%d/%Y", errors="coerce")
        mdy_parsed = mdy_parsed.dt.tz_localize("Asia/Taipei").dt.tz_convert("UTC")
        parsed.loc[mask_mdy] = mdy_parsed

    # 3. 輸出標準 ISO-8601 UTC 格式 (包含 'T' 與結尾 'Z')
    return parsed.dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_credit_dataset(
    input_path: str,
    clean_output_path: str = "credit_cleaned.csv",
    quarantine_output_path: str = "credit_quarantine_no_id.csv",
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 固定隨機種子，確保重現性
    np.random.seed(random_state)

    # 1. 讀取資料
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    df = df.apply(lambda col: col.str.strip())
    initial_count = len(df)

    # ---------------------------------------------------------
    # 2. LEAK_FUTURE_DEFAULT：排除事後回填欄位
    # ---------------------------------------------------------
    if "LEAK_FUTURE_DEFAULT" in df.columns:
        df = df.drop(columns=["LEAK_FUTURE_DEFAULT"])

    # ---------------------------------------------------------
    # 3. ID：移除重複列並記錄刪除數量，無 ID 資料移至隔離區
    # ---------------------------------------------------------
    before_exact_dedup = len(df)
    df = df.drop_duplicates().copy()
    exact_dup_dropped = before_exact_dedup - len(df)

    missing_id_mask = df["ID"].isin(["", "NULL", "null", "NA", "n/a", "nan"])
    quarantine_df = df[missing_id_mask].copy()
    clean_df = df[~missing_id_mask].copy()

    clean_df["ID"] = pd.to_numeric(clean_df["ID"], errors="coerce").astype("Int64")

    # 檢查並移除無法轉為數字的異常 ID
    invalid_id_mask = clean_df["ID"].isna()
    invalid_id_dropped = int(invalid_id_mask.sum())
    if invalid_id_dropped > 0:
        quarantine_df = pd.concat([quarantine_df, clean_df[invalid_id_mask]], ignore_index=True)
        clean_df = clean_df[~invalid_id_mask].copy()

    before_id_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["ID"], keep="first").copy()
    id_dup_dropped = before_id_dedup - len(clean_df)

    # ---------------------------------------------------------
    # 4. AGE：-1、unknown、空白 -> NULL、補中位數並加註旗標
    # ---------------------------------------------------------
    age_clean = clean_df["AGE"].replace(
        {"": np.nan, "unknown": np.nan, "UNKNOWN": np.nan, "-1": np.nan}
    )
    age_num = pd.to_numeric(age_clean, errors="coerce")
    age_num = age_num.where((age_num > 0) & (age_num <= 120), np.nan)

    clean_df["AGE_is_missing"] = age_num.isna().astype(int)
    age_median = int(age_num.median())
    clean_df["AGE"] = age_num.fillna(age_median).astype(int)

    # ---------------------------------------------------------
    # 5. MARITAL_STATUS：?? 與字串 NULL 統一轉換為 undisclosed
    # ---------------------------------------------------------
    clean_df["MARITAL_STATUS"] = (
        clean_df["MARITAL_STATUS"]
        .str.lower()
        .replace({"??": "undisclosed", "null": "undisclosed", "": "undisclosed"})
    )

    # ---------------------------------------------------------
    # 6. PAY_0：保留原始狀態並將文字 'late' 轉為數值編碼
    # ---------------------------------------------------------
    clean_df["PAY_0_is_unquantified_late"] = (clean_df["PAY_0"].str.lower() == "late").astype(int)
    pay_0_num = clean_df["PAY_0"].replace({"late": "1", "LATE": "1"})
    clean_df["PAY_0"] = pd.to_numeric(pay_0_num, errors="coerce").astype("Int64")

    # ---------------------------------------------------------
    # 7. BILL_AMT1：空白補 0；n/a 設為 NULL 並加註旗標
    # ---------------------------------------------------------
    bill_raw = clean_df["BILL_AMT1"]
    clean_df["BILL_AMT1_sync_failed"] = (bill_raw.str.lower() == "n/a").astype(int)

    bill_processed = bill_raw.replace({"": "0"})
    bill_processed = bill_processed.replace({"n/a": np.nan, "N/A": np.nan, "NULL": np.nan})
    clean_df["BILL_AMT1"] = pd.to_numeric(bill_processed, errors="coerce")

    # ---------------------------------------------------------
    # 8. signup_at：統一為標準 ISO-8601 UTC 格式 (YYYY-MM-DDTHH:MM:SSZ)
    # ---------------------------------------------------------
    clean_df["signup_at"] = parse_mixed_signup_at(clean_df["signup_at"])

    # 格式驗證：非空值必須完全符合 ISO-8601 UTC 規範
    iso_utc_pattern = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"
    non_null_dates = clean_df["signup_at"].dropna()
    invalid_dates = non_null_dates[~non_null_dates.str.match(iso_utc_pattern)]
    assert len(invalid_dates) == 0, f"發現 {len(invalid_dates)} 筆不符合 ISO-8601 UTC 格式的資料！"

    # ---------------------------------------------------------
    # 9. default：目標欄位驗證與型別確保
    # ---------------------------------------------------------
    clean_df["default"] = pd.to_numeric(clean_df["default"], errors="raise").astype(int)
    assert set(clean_df["default"].unique()).issubset({0, 1}), "default 欄位包含非 0/1 異常值！"

    # 輸出檔案
    clean_df.to_csv(clean_output_path, index=False, encoding="utf-8-sig")
    quarantine_df.to_csv(quarantine_output_path, index=False, encoding="utf-8-sig")

    # 完整資料筆數異動報告
    print("=" * 45)
    print(f"原始讀取筆數：{initial_count} 筆")
    print(f"刪除完全重複列：{exact_dup_dropped} 筆")
    print(f"刪除同 ID 重複列：{id_dup_dropped} 筆")
    print(f"隔離資料（無 ID / 異常 ID）：{len(quarantine_df)} 筆 -> {quarantine_output_path}")
    print(f"最終有效資料：{len(clean_df)} 筆 -> {clean_output_path}")
    print("=" * 45)

    return clean_df, quarantine_df


if __name__ == "__main__":
    clean_credit_dataset("credit-dirty_eFNOc3.csv")
