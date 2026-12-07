import os
import logging
import settings
import data_manager
from policy_learner import *
from predict_stock import Pred_stock_KOSPI
import numpy as np
import tensorflow as tf

if __name__ == '__main__':
    stock_code = '005930'

    model_ver = '20220408024535_500_epoch'

    log_dir = os.path.join(settings.BASE_DIR,'logs/\%s' % stock_code)
    timestr = settings.timestr()
    file_handler = logging.FileHandler(log_dir+"%s_%s.log" % (stock_code,timestr), encoding='utf-8')
    stream_handler = logging.StreamHandler()
    file_handler.setLevel(logging.DEBUG)
    stream_handler.setLevel(logging.INFO)
    logging.basicConfig(format="%(message)s", level=logging.DEBUG, handlers=[file_handler, stream_handler] )

    chart_data = data_manager.load_data(
        os.path.join(settings.BASE_DIR, 'data\chart_data\{}.csv'.format(stock_code)))

    chart_data = chart_data.drop(index=0, axis=0)
    chart_data = chart_data.loc[::-1].reset_index(drop=True)
    prep_data = data_manager.preprocess(chart_data)

    prep_data = prep_data.astype(float)
    training_data = data_manager.build_training_data(prep_data)
    training_data = training_data[(training_data['date'] >= 20110101) &
                                    (training_data['date'] <= 20111231)]
    training_data = training_data.dropna()
    features_chart_data = ['date', 'open', 'high', 'low', 'close', 'volume']
    chart_data = training_data[features_chart_data]
    features_training_data = [
        'open_lastclose_ratio', 'high_close_ratio', 'low_close_ratio',
        'close_lastclose_ratio', 'volume_lastvolume_ratio',
        'close_ma5_ratio', 'volume_ma5_ratio',
        'close_ma10_ratio', 'volume_ma10_ratio',
        'close_ma20_ratio', 'volume_ma20_ratio',
        'close_ma60_ratio', 'volume_ma60_ratio',
        'close_ma120_ratio', 'volume_ma120_ratio'
    ]
    training_data= training_data[features_training_data]
    policy_learner = PolicyLearner(stock_code=stock_code, chart_data=chart_data, training_data=training_data,
                                     min_trading_unit=1, max_trading_unit=5, delayed_reward_threshold=.05, lr=.001)

    #policy_learner.fit(balance=10000000, num_epoches=500, discount_factor=0, start_epsilon=.5)
    policy_learner.trade(balance=10000000, model_path=os.path.join(settings.BASE_DIR,
                                                                   'models/{}/model_{}.h5'.format(stock_code,
                                                                                                  model_ver)))



