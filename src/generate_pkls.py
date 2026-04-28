import os
import pickle
import numpy as np
from load_data import load_EOD_data

# ================= 配置路径 =================
# 1. 你的白名单文件绝对路径
TICKER_FILE_PATH = '/home/silverbullet/develop/project/RSR/Temporal_Relational_Stock_Ranking-master/data/NYSE_tickers_qualify_dr-0.98_min-5_smooth.csv'

# 2. 原始 CSV 数据所在的文件夹 (例如 NYSE_AAPL_1.csv 所在的位置)
DATASET_DIR = '/home/silverbullet/develop/project/RSR/Temporal_Relational_Stock_Ranking-master/data/2013-01-01'

# 3. 输出 .pkl 文件的文件夹
OUTPUT_DIR = '/home/silverbullet/develop/project/StockMixer-master/dataset/NYSE'

# 4. 市场名称 (用于拼接文件名 NYSE_XXX_1.csv)
MARKET_NAME = 'NYSE'
# ===========================================

def generate_data_from_list():
    # --- 步骤 1: 读取股票白名单 ---
    print(f"1. 正在读取白名单文件: {TICKER_FILE_PATH}")
    
    if not os.path.exists(TICKER_FILE_PATH):
        print(f"错误: 找不到文件 {TICKER_FILE_PATH}")
        print("请检查路径是否正确，或者手动修改脚本中的 TICKER_FILE_PATH 变量。")
        return

    tickers = []
    with open(TICKER_FILE_PATH, 'r') as f:
        for line in f:
            # 去除换行符和空格
            ticker = line.strip()
            # 排除空行（如果有的话）
            if ticker:
                tickers.append(ticker)
    
    # 简单的去重（虽然通常不需要，但以防万一），并保持原有顺序（如果python 3.7+）
    # 如果原始文件顺序很重要（通常用于对齐图关系矩阵），最好不要改变顺序
    print(f"成功加载 {len(tickers)} 个股票代码。")
    print(f"前 5 个代码示例: {tickers[:5]}")

    # --- 步骤 2: 加载数据 ---
    print("\n2. 根据白名单加载 CSV 数据...")
    
    # 检查是否有对应的数据文件存在
    # 这一步是为了防止白名单里有，但硬盘上没有csv导致的报错
    missing_files = []
    for t in tickers:
        csv_path = os.path.join(DATASET_DIR, f"{MARKET_NAME}_{t}_1.csv")
        if not os.path.exists(csv_path):
            missing_files.append(t)
    
    if missing_files:
        print(f"警告: 发现 {len(missing_files)} 个股票在 dataset 目录下缺少 CSV 文件！")
        print(f"缺失示例: {missing_files[:5]}")
        print("程序将尝试继续运行，但在 load_data 阶段可能会报错或产生全0数据。")

    # 调用 load_data.py
    # steps=1 对应论文中的隔日预测
    eod_data, mask_data, gt_data, price_data = load_EOD_data(
        DATASET_DIR, 
        MARKET_NAME, 
        tickers, 
        steps=1
    )

    # --- 步骤 3: 验证数据形状 ---
    print("\n3. 数据加载完成，检查形状...")
    print(f"EOD Data:   {eod_data.shape} (预期第一维应为 {len(tickers)})")
    print(f"Mask Data:  {mask_data.shape}")
    print(f"GT Data:    {gt_data.shape}")
    print(f"Price Data: {price_data.shape}")

    assert eod_data.shape[0] == len(tickers), "生成的数据量与白名单数量不一致！"

    # --- 步骤 4: 保存 .pkl 文件 ---
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print(f"\n4. 正在保存至 {OUTPUT_DIR} ...")

    with open(os.path.join(OUTPUT_DIR, "eod_data.pkl"), "wb") as f:
        pickle.dump(eod_data, f)
    
    with open(os.path.join(OUTPUT_DIR, "mask_data.pkl"), "wb") as f:
        pickle.dump(mask_data, f)
    
    with open(os.path.join(OUTPUT_DIR, "gt_data.pkl"), "wb") as f:
        pickle.dump(gt_data, f)
    
    with open(os.path.join(OUTPUT_DIR, "price_data.pkl"), "wb") as f:
        pickle.dump(price_data, f)

    print("\n全部完成！已根据指定列表重新生成数据集。")

if __name__ == '__main__':
    generate_data_from_list()