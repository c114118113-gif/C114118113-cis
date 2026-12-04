import os
import random
import pandas as pd
import numpy as np

# ==========================================
# 步驟 0：固定隨機種子，確保重現性
# ==========================================
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, 'credit-dirty.csv')
OUTPUT_CLEAN_FILE = os.path.join(BASE_DIR, 'credit_cleaned.csv')
OUTPUT_QUARANTINE_FILE = os.path.join(BASE_DIR, 'credit_quarantine_missing_id.csv')

# 1. 讀取原始資料
df = pd.read_csv(INPUT_FILE, keep_default_na=False)
initial_rows = len(df)
print(f"[日誌] 原始資料總筆數：{initial_rows} 筆（Random Seed = {RANDOM_SEED}）")

# ==========================================
# 步驟 1：ID 處理（明確記錄刪除重複列與隔離缺值列數量）
# ==========================================
df_dedup = df.drop_duplicates().copy()
dropped_dup_count = initial_rows - len(df_dedup)
print(f"[日誌] 排除完全重複列：{dropped_dup_count} 筆（剩餘 {len(df_dedup)} 筆）")

missing_id_mask = (df_dedup['ID'].str.strip() == '')
df_quarantine = df_dedup[missing_id_mask].copy()
df_clean = df_dedup[~missing_id_mask].copy()
quarantined_id_count = len(df_quarantine)
print(f"[日誌] 隔離缺少 ID 資料：{quarantined_id_count} 筆（已另存至 {OUTPUT_QUARANTINE_FILE}）")
print(f"[日誌] 保留進入正式清洗之資料：{len(df_clean)} 筆（共排除/隔離 {dropped_dup_count + quarantined_id_count} 筆）")

df_clean['ID'] = df_clean['ID'].astype(int)

# ==========================================
# 步驟 2：排除資料洩漏欄位
# ==========================================
if 'LEAK_FUTURE_DEFAULT' in df_clean.columns:
    df_clean = df_clean.drop(columns=['LEAK_FUTURE_DEFAULT'])
    print("[日誌] 已整欄移除資料洩漏欄位：LEAK_FUTURE_DEFAULT")

# ==========================================
# 步驟 3：AGE 處理（統一轉 NULL、新增缺失旗標、中位數補值）
# ==========================================
df_clean['AGE'] = df_clean['AGE'].replace(['', 'unknown', '-1'], np.nan)
df_clean['AGE'] = pd.to_numeric(df_clean['AGE'], errors='coerce')
df_clean['AGE_is_missing'] = df_clean['AGE'].isna().astype(int)

age_median = df_clean['AGE'].median()
df_clean['AGE'] = df_clean['AGE'].fillna(age_median).astype(int)

# ==========================================
# 步驟 4：MARITAL_STATUS 處理（統一拒答類別）
# ==========================================
df_clean['MARITAL_STATUS'] = df_clean['MARITAL_STATUS'].replace(['NULL', '??'], 'unknown')

# ==========================================
# 步驟 5：PAY_0 處理（統一逾期代碼與型別）
# ==========================================
df_clean['PAY_0'] = df_clean['PAY_0'].replace('late', '1').astype(int)

# ==========================================
# 步驟 6：BILL_AMT1 處理（區分尚未出帳與同步失敗）
# ==========================================
df_clean['BILL_AMT1_sync_fail'] = (df_clean['BILL_AMT1'] == 'n/a').astype(int)
df_clean['BILL_AMT1'] = df_clean['BILL_AMT1'].replace({'': '0', 'n/a': np.nan})
df_clean['BILL_AMT1'] = pd.to_numeric(df_clean['BILL_AMT1'], errors='coerce')

# ==========================================
# 步驟 7：signup_at 處理（統一 ISO-8601 UTC 時間格式 YYYY-MM-DDTHH:MM:SSZ）
# ==========================================
def standardize_datetime_utc(val):
    val = str(val).strip()
    if val == 'not-a-date' or val == '':
        return ''
    # 處理無時區的純日期格式 (MM/DD/YYYY)，先視為台北時間 00:00:00+08:00 再轉為 UTC
    if len(val) == 10 and '/' in val:
        dt = pd.to_datetime(val, format='%m/%d/%Y', errors='coerce')
        if pd.notna(dt):
            dt_utc = dt.tz_localize('Asia/Taipei').tz_convert('UTC')
            return dt_utc.strftime('%Y-%m-%dT%H:%M:%SZ')
        return ''
    # 處理已有時區的格式（包含 Z 與 +08:00），統一轉換至 UTC 並輸出標準 ISO-8601 字串
    dt = pd.to_datetime(val, utc=True, errors='coerce')
    if pd.notna(dt):
        return dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    return ''

df_clean['signup_at'] = df_clean['signup_at'].apply(standardize_datetime_utc)

# ==========================================
# 步驟 8：驗證目標變數 default 並輸出結果
# ==========================================
df_clean['default'] = df_clean['default'].astype(int)
assert df_clean['default'].isin([0, 1]).all(), "警告：default 欄位包含非 0/1 的異常值！"

df_clean.to_csv(OUTPUT_CLEAN_FILE, index=False)
df_quarantine.to_csv(OUTPUT_QUARANTINE_FILE, index=False)
print(f"[日誌] 清洗完成！最終輸出筆數：{len(df_clean)} 筆。")

