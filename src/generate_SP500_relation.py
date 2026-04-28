import numpy as np
import pandas as pd
import os

def generate_sp500_relation_tensor():
    data_path = "/home/silverbullet/develop/project/StockMixer-master/dataset/SP500/baseline_data_sp500.npy"
    csv_path = "/home/silverbullet/develop/project/StockMixer-master/dataset/SP500/sp500_ticker.csv"
    output_path = "/home/silverbullet/develop/project/StockMixer-master/dataset/SP500/SP500_relation.npy"

    # 1. 利用 baseline_data_sp500.npy 获取严格的 S&P500 股票顺序
    print("正在加载数据提取股票顺序...")
    data_baseline = np.load(data_path, allow_pickle=True).item()
    symbols_list = list(map(str, data_baseline.keys()))
    num_stocks = len(symbols_list)

    # 2. 读取 Sector 信息
    print(f"正在读取 {csv_path}...")
    stock_list = pd.read_csv(csv_path, index_col="Symbol")

    # 为了防止某些股票在 CSV 中缺失，我们按照 symbols_list 依次提取行业
    sectors = []
    for sym in symbols_list:
        if sym in stock_list.index:
            sectors.append(stock_list.loc[sym]["Sector"])
        else:
            sectors.append("Unknown") # 缺失值处理

    unique_sectors = list(set(sectors))
    if "Unknown" in unique_sectors:
        unique_sectors.remove("Unknown") # 剔除未知行业，不为其建立连边
        
    num_sectors = len(unique_sectors)
    print(f"提取完成：股票数量 N = {num_stocks}, 关系维度 K (Sector数量) = {num_sectors}")

    # 3. 构建 N * N * K 的三维关系张量
    # 采用 np.float32 契合 PyTorch 的默认浮点格式
    relation_tensor = np.zeros((num_stocks, num_stocks, num_sectors), dtype=np.float32)

    # 4. 填充张量：如果股票 i 和 股票 j 同属于行业 k，则建立一条 relation 边
    for k, sector in enumerate(unique_sectors):
        # 找到属于该 sector 的所有股票在 N 中的索引
        indices = [i for i, s in enumerate(sectors) if s == sector]
        
        # 在第 k 个关系切片上，将同行业的股票进行完全连接（无向图对角线及对称位置设为 1）
        for i in indices:
            for j in indices:
                relation_tensor[i, j, k] = 1.0

    # 5. 保存输出
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, relation_tensor)

    print("✅ 成功构建 Sector 三维关系张量！")
    print(f"最终张量形状 (N x N x K): {relation_tensor.shape}")
    print(f"张量已保存至: {output_path}")

if __name__ == '__main__':
    generate_sp500_relation_tensor()