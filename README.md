# StockMixer

Official code implementation and supplementary material of AAAI 2024 paper "**StockMixer: A Simple yet Strong MLP-based Architecture for Stock Price Forecasting**". This work proposes a lightweight and effective MLP-based architecture for stock price forecasting named StockMixer. It consists of indicator mixing, temporal mixing and stock mixing to capture complex correlations in the stock data. The end-to-end training flow of StockMixer is presented as follows:

## Environment

- Python 3.7
- torch~=1.10.1
- numpy~=1.21.5
- PyYAML, pandas, tqdm, matplotlib

## Dataset and Preprocessing

The original datasets(NASDAQ, NYSE and S&P500) are respectively available:

NASDAQ/NYSE: [Temporal Relational Ranking for Stock Prediction](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking)

S&P500: [Efficient Integration of Multi-Order Dynamics and Internal Dynamics in Stock Movement Prediction](https://github.com/thanhtrunghuynh93/estimate)

In order to improve file reading speed, we process the raw data to generate corresponding .pkl or .npy files. Datasets are provided in the `dataset` folder. Because StockMixer does not require prior knowledge similar to graphs or hypergraphs, our preprocessed dataset did not provide either. You can find them from the original datasets.

## Running the Code

```
# edit hyperparameters in configs/train.yaml
python src/train.py
```

The training entrypoint is now split into dedicated modules under `src/`:

- `configuration.py`: market constants, YAML config loading, and experiment resolution
- `data_pipeline.py`: training tensor loading, relation loading, and local price loading
- `model_factory.py`: model construction and forward dispatch
- `engine.py`: training, evaluation, checkpointing, and per-model backtests
- `backtest.py`: benchmark generation and plotting

`configs/train.yaml` supports different hyperparameters for different markets and models. The merge order is:

1. `defaults`
2. `markets.<market>`
3. `models.<model>`
4. `experiments.<market>.<model>`
5. explicit CLI overrides such as `--epochs` or `--learning-rate`

Examples:

```bash
python src/train.py --markets NASDAQ --models StockMixer
python src/train.py --markets NYSE --models RSR --learning-rate 5e-4 --epochs 50
```

The backtest pipeline now uses only local data sources bundled with the project or pointed to by the raw dataset paths. External `yfinance` price supplementation has been removed.

If you already have `daily_backtest.csv` and benchmark CSV outputs and only want to regenerate the charts with sparse date ticks, run:

```bash
python src/plot_backtests.py --markets NASDAQ NYSE SP500 --models Linear LSTM RSR STHAN_SR StockMixer
```
