import os
import pandas as pd
import numpy as np

# 自動取得目前這支 .py 檔案所在的資料夾路徑（Desktop）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 檔名修正為減號：credit-dirty.csv
INPUT_FILE = os.path.join(BASE_DIR, 'credit-dirty.csv')
OUTPUT_CLEAN_FILE = os.path.join(BASE_DIR, 'credit_cleaned.csv')
OUTPUT_QUARANTINE_FILE = os.path.join(BASE_DIR, 'credit_quarantine_missing_id.csv')

# 1. 讀取原始資料
df = pd.read_csv(INPUT_FILE, keep_default_na=False)

# ==========================================
# 步驟 1：ID 處理（排除重複列、隔離缺值列）
# ==========================================
df = df.drop_duplicates().copy()

missing_id_mask = (df['ID'].str.strip() == '')
df_quarantine = df[missing_id_mask].copy()
df_clean = df[~missing_id_mask].copy()

df_clean['ID'] = df_clean['ID'].astype(int)

# ==========================================
# 步驟 2：排除資料洩漏欄位
# ==========================================
if 'LEAK_FUTURE_DEFAULT' in df_clean.columns:
    df_clean = df_clean.drop(columns=['LEAK_FUTURE_DEFAULT'])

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
# 步驟 7：signup_at 處理（統一 ISO 8601 格式與 UTC+8 時區）
# ==========================================
def standardize_datetime(val):
    val = str(val).strip()
    if val == 'not-a-date' or val == '':
        return pd.NaT
    if len(val) == 10 and '/' in val:
        dt = pd.to_datetime(val, format='%m/%d/%Y', errors='coerce')
        return dt.tz_localize('Asia/Taipei') if pd.notna(dt) else pd.NaT
    dt = pd.to_datetime(val, utc=True, errors='coerce')
    return dt.tz_convert('Asia/Taipei') if pd.notna(dt) else pd.NaT

df_clean['signup_at'] = df_clean['signup_at'].apply(standardize_datetime)

# ==========================================
# 步驟 8：驗證目標變數 default 並輸出結果
# ==========================================
df_clean['default'] = df_clean['default'].astype(int)
assert df_clean['default'].isin([0, 1]).all(), "警告：default 欄位包含非 0/1 的異常值！"

df_clean.to_csv(OUTPUT_CLEAN_FILE, index=False)
df_quarantine.to_csv(OUTPUT_QUARANTINE_FILE, index=False)

print(f"清洗完成！檔案已儲存至：{BASE_DIR}")
print(f"正式資料集共 {len(df_clean)} 筆，隔離無 ID 資料共 {len(df_quarantine)} 筆。")

