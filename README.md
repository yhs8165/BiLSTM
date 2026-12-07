# BiLSTM

#### Automatic stock trading with reinforcement learning, where a Bi-LSTM high-price forecast is applied to the reward function.

<p align="center"><img src="assets/framework.png" width="800"/></p>

> [**Design and Implementation of an Automatic Stock Trading Model based on High Price Forecasting using Bi-LSTM and Reinforcement Learning**](https://doi.org/10.9717/kmms.2022.25.12.1814)
> (Bi-LSTM과 강화학습을 이용한 고가 예측 기반의 자동 주식 매매 모델 설계 및 구현)
>
> Hyun Sung Yang, Sung Wook Park, Jun Park, Jun Yeong Kim, Se Hoon Jung, Chun Bo Sim
>
> *[Journal of Korea Multimedia Society 25(12), 1814–1825 (2022)](https://doi.org/10.9717/kmms.2022.25.12.1814)*

## Abstract
Quant Investment research has become more active with the development of deep learning technology. In this paper, we propose an auto-selling model based on reinforcement learning with higher returns using Bidirectional Long Short-Term Memory (Bi-LSTM) high-priced predictive models. The proposed model adjusts the immediate compensation and delay compensation values by applying the predicted high price to the compensation function. In addition, we compared the automatic trading model of the closing price with the automatic trading model applied with the auxiliary index value. As a result of the experiment, the maximum return of the proposed model was higher, and based on this, it was concluded that the expensive automatic trading model generates higher profits than the existing automatic trading model.

## Results
### High-price prediction
Samsung Electronics (005930), 5-minute data from 2019-09-11 to 2020-06-15, 70% train / 30% test.

| RMSE | MAE | R-squared |
|------|-----|-----------|
| 0.0121 | 0.0084 | 0.9967 |

<p align="center"><img src="assets/prediction.png" width="420"/></p>

### Automatic trading: maximum return (%) per year
Samsung Electronics, trained on 2017 daily data and tested on each year from 2011 to 2019.
Vanilla sells at the closing price, High Price is the proposed model, and RSI uses the RSI indicator in the reward.

| Year | Vanilla | High Price | RSI |
|------|---------|------------|-----|
| 2011 | 0.17 | 20.89 | 5.07 |
| 2012 | 1.85 | 25.71 | 6.82 |
| 2013 | 0.30 | 1.50 | 2.15 |
| 2014 | 0.25 | 6.93 | 1.73 |
| 2015 | 0.47 | 3.12 | 2.86 |
| 2016 | 0.44 | 40.32 | 11.06 |
| 2018 | 0.88 | 6.55 | 1.83 |
| 2019 | 0.79 | 25.58 | 17.91 |

<p align="center"><img src="assets/returns.png" width="500"/></p>

Values are those reported in the paper (Tables 2 and 4).

## Installation
```shell
git clone https://github.com/yhs8165/BiLSTM.git
cd BiLSTM
pip3 install -r requirements.txt
```
The code was run with Python 3.6, TensorFlow-GPU 1.14.0 and Keras 2.2.4.

TensorFlow 1.14 is built for CUDA 10.0 and does not run on RTX 30-series GPUs. On such machines, hide the GPU and run on the CPU:
```shell
CUDA_VISIBLE_DEVICES=-1 python main.py          # Linux / Git Bash
$env:CUDA_VISIBLE_DEVICES="-1"; python main.py  # Windows PowerShell
```

## Data
```
data
   └——————chart_data      daily OHLCV of 20 large-cap Korean stocks (005930.csv = Samsung Electronics, 2011–2021)
   |                      samsung_copy.csv = Samsung Electronics, 2011-01-03 to 2019-12-30 (2,215 days)
   └——————강화학습         daily OHLCV with moving-average and ratio features
   └——————지수             GDP, Buffett indicator, KOSPI/KOSDAQ market capitalization
   └——————Stock.db        daily OHLCV in SQLite
   └——————RLStock.db      daily OHLCV with 5/10/20-day moving averages in SQLite
```
The 5-minute data used to train the high-price prediction model is not included.

## Model zoo
| File | Description |
|------|-------------|
| models/samsung_copy/model_20220408024535_500_epoch.h5 | Policy network of the proposed High Price model (500 epochs), loaded by `main.py` |
| models/005930/BiLSTM.h5 | Bi-LSTM high-price prediction model, loaded by `predict.py` |
| models/005930/bidirectional_batch14_epoch20.h5 | Another Bi-LSTM high-price prediction model |
| models/005930/202110062116recently_pred_stock.h5 | LSTM model loaded by `predict_stock.py` |
| models/005930/model_*.h5 | Earlier policy networks (July 2021) |

## Usage
* **High-price prediction**

```shell
python predict.py
```
The training code (stacked Bi-LSTM with softsign, Adam and MSE) is kept in `predict.py` as comments; the default run loads `models/005930/BiLSTM.h5` and predicts the next-day high price.

* **Automatic trading (High Price model)**

```shell
python main.py
```
`main.py` trades Samsung Electronics over 2019 with the pretrained policy network, using the predicted high price as an input feature and in the reward.
The log ends with `Max PV: \12,558,020`, a maximum return of 25.58%, which is the 2019 High Price value in the results table. It takes 10–20 minutes on a CPU.

To train instead, uncomment `policy_learner.fit(...)` in `main.py`. Settings in `main.py`:

| Setting | Value |
|---------|-------|
| Stock | samsung_copy (Samsung Electronics) |
| Test period | 2019-01-01 to 2019-12-31 |
| Initial balance | 10,000,000 |
| Learning rate | 0.001 |
| Start epsilon | 0.5 |
| Delayed reward threshold | 0.05 |
| Training epochs | 500 |
| Trading unit | 1–5 |

Logs are written to `logs/`.

## Code structure
| File | Role |
|------|------|
| main.py | Entry point of the High Price model (training and trading) |
| data_manager2.py | Data loading and features for `main.py`, including the predicted high price |
| predict.py | Bi-LSTM high-price prediction |
| policy_learner.py | Reinforcement learning loop (policy gradient) |
| policy_network.py | Bi-LSTM policy network |
| agent.py | Agent: buy / sell / hold, immediate and delayed rewards |
| environment.py | Trading environment |
| visualizer.py | Training and trading plots |
| settings.py | Base directory and locale |
| predict_stock.py | LSTM next-day high-price prediction (not used by `main.py`) |
| RSI.py | RSI indicator |
| main_copy.py, data_manager.py | Earlier version of the entry point and features |

## Citation

```
@article{yang2022bilstm,
  title={Design and Implementation of an Automatic Stock Trading Model based on High Price Forecasting using Bi-LSTM and Reinforcement Learning},
  author={Yang, Hyun Sung and Park, Sung Wook and Park, Jun and Kim, Jun Yeong and Jung, Se Hoon and Sim, Chun Bo},
  journal={Journal of Korea Multimedia Society},
  volume={25},
  number={12},
  pages={1814--1825},
  year={2022},
  doi={10.9717/kmms.2022.25.12.1814}
}
```

## Acknowledgement

The reinforcement learning part is based on [RLTrader](https://github.com/quantylab/rltrader). Many thanks for their wonderful work.
