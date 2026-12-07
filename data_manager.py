import pandas as pd
import numpy as np


def pred_load_data(fpath):
    chart_data = pd.read_csv(fpath, thousands=',', header=None,low_memory=False, encoding='CP949')
    #chart_data.columns = ['date', 'time','open', 'high', 'low', 'close', 'volume']
    chart_data.columns = ['date', 'open', 'high', 'low', 'close', 'volume']

    return chart_data
def load_data(fpath):
    chart_data = pd.read_csv(fpath, thousands=',', header=None,low_memory=False)
    chart_data.columns = ['date', 'open', 'high', 'low', 'close', 'volume']

    return chart_data
def load_data1(fpath):
    chart_data = pd.read_csv(fpath, thousands=',', header=None,low_memory=False)
    chart_data.columns = ['date', 'time','open', 'high', 'low', 'close', 'volume']

    return chart_data
def preprocess(chart_data):
    prep_data = chart_data
    windows = [5, 10, 20, 60, 120]
    for window in windows:
        prep_data['close_ma{}'.format(window)] = prep_data['close'].rolling(window).mean()
        prep_data['volume_ma{}'.format(window)] = prep_data['volume'].rolling(window).mean()

    return prep_data

def build_training_data(prep_data):
    training_data = prep_data

    training_data['open_lastclose_ratio'] = np.zeros(len(training_data))
    training_data['open_lastclose_ratio'].iloc[1:] = (training_data['open'][1:].values - training_data['close'][:-1].values) / training_data['close'][:-1].values
    training_data['high_close_ratio'] = (training_data['high'].values - training_data['close'].values) / training_data['close'].values
    training_data['low_close_ratio'] = (training_data['low'].values - training_data['close'].values) / training_data['close'].values
    training_data['close_lastclose_ratio'] = np.zeros(len(training_data))
    training_data['close_lastclose_ratio'].iloc[1:] = (training_data['close'][1:].values - training_data['close'][:-1].values) / training_data['close'][:-1].values
    training_data['volume_lastvolume_ratio'] = np.zeros(len(training_data))
    training_data['volume_lastvolume_ratio'].iloc[1:] = (training_data['volume'][1:].values - training_data['volume'][:-1].values) / training_data['volume'][:-1] \
            .replace(to_replace=0, method='ffill') \
            .replace(to_replace=0, method='bfill').values
    windows = [5,10,20,60,120]
    for window in windows:
        training_data['close_ma%d_ratio' % window]= (training_data['close'] - training_data['close_ma%d' % window]) / training_data['close_ma%d' % window]
        training_data['volume_ma%d_ratio' % window] = (training_data['volume'] - training_data['volume_ma%d' % window]) / \
                                                     training_data['volume_ma%d' % window]
    return training_data

