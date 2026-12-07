import numpy as np
import tensorflow as tf
import data_manager
import settings
import os
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

class Pred_stock_KOSPI():

    pred_stock_code = '005930'
    pred_chart_data = data_manager.pred_load_data(
        os.path.join(settings.BASE_DIR, 'data', 'chart_data', '{}.csv'.format(pred_stock_code)))
    pred_chart_data = pred_chart_data.drop(index=0, axis=0)
    pred_chart_data = pred_chart_data.loc[::-1].reset_index(drop=True)
    pred_chart_data = pred_chart_data.astype(float)

    def stock_predict(self, itr_cnt):

        window_size = itr_cnt
        if window_size <= 14:
            return 0

        if window_size > 14:
            window_size = 14
        data_size = 5

        def MinMaxScaler(data):
            """최솟값과 최댓값을 이용하여 0 ~ 1 값으로 변환"""
            numerator = data - np.min(data, 0)
            denominator = np.max(data, 0) - np.min(data, 0)
            """0으로 나누기 에러가 발생하지 않도록 매우 작은 값(1e-7)을 더해서 나눔"""
            return numerator / (denominator + 1e-7)

        dfx = self.pred_chart_data[['open', 'high', 'low', 'volume', 'close']]


        dfx1 = MinMaxScaler(dfx)



        date = self.pred_chart_data[['date']]
        date = date.astype(int)
        date = date.to_numpy()

        dfy = dfx[['high']]
        x = dfx1.values.tolist()
        y = dfy.values.tolist()
        data_x = []
        data_y = []

        for i in range(len(y) - window_size):
            _x = x[i: i + window_size]  # 다음 날 종가(i+windows_size)는 포함되지 않음
            _y = y[i + window_size]  # 다음 날 종가
            data_x.append(_x)
            data_y.append(_y)

        train_size = int(len(data_y) * 0.7)
        train_x = np.array(data_x[0: train_size])
        train_y = np.array(data_y[0: train_size])

        test_size = len(data_y) - train_size
        test_x = np.array(data_x[train_size: len(data_x)])

        test_y = np.array(data_y[train_size: len(data_y)])
        test_a = MinMaxScaler(test_y)
        # 모델 생성
        # model = Sequential()
        # model.add(LSTM(units=10, activation='relu', return_sequences=True, input_shape=(window_size, data_size)))
        # model.add(Dropout(0.1))
        # model.add(LSTM(units=10, activation='relu'))
        # model.add(Dropout(0.1))
        # model.add(Dense(units=1))
        # model.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])
        # model.fit(train_x, train_y, epochs=2, batch_size=100)

        # 훈련된 모델 사용
        # yhs = tf.keras.models.load_model('C:/Users/user/DOCUME~1/카카오~1/Untitled/recently_pred_stock.h5')
        # yhs = tf.keras.models.load_model('C:/Users/user/DOCUME~1/카카오~1/Untitled/202110071545recently_pred_stock.h5')
        yhs = tf.keras.models.load_model(os.path.join(settings.BASE_DIR, 'models', '005930', '202110062116recently_pred_stock.h5'))
        #print(test_x)
        #print(test_x.shape)
        yhs = yhs.predict(test_x)

        # pred_y = model.predict(test_x)


        # from sklearn.metrics import mean_squared_log_error
        # aa = mean_squared_log_error(test_a, yhs)
        # print(aa)
        #
        # from sklearn.metrics import mean_squared_error
        # bb = mean_squared_error(test_a, yhs)


        #
        # from sklearn.metrics import mean_squared_error
        # MSE = mean_squared_error(test_a, yhs)
        # dd = np.sqrt(MSE)
        # print(dd)




        def reverse_min_max_scaling(org_x, x):
            org_x_np = np.asarray(org_x)
            x_np = np.asarray(x)
            return (x_np * (org_x_np.max() - org_x_np.min() + 1e-7)) + org_x_np.min()


        from sklearn.metrics import mean_absolute_error

        # yhs = reverse_min_max_scaling(dfy, yhs)
        # test_a = reverse_min_max_scaling(dfy, test_a)
        # cc = mean_absolute_error(test_a, yhs)
        # cc = mean_absolute_error(test_a,yhs)
        # aa = reverse_min_max_scaling(dfy,cc)
        # print(aa)
        #순전파 : 정규화 -> 딥러닝 -> 손실 -> 끝
        #역전파 : 손실 -> 딥러닝 -> 정규화 -> 끝

        yhs = reverse_min_max_scaling(dfy, yhs)

        # from sklearn.metrics import mean_squared_error
        # MSE = mean_squared_error(test_y, yhs)
        # a = np.sqrt(MSE)
        # print(a)

        # print(' R2 : ', r2_score(test_y, yhs))
        labess = ['2011', '2012', '2013', '2014', '2015', '2016', '2017', '2018', '2019', '2020', '2021']

        # raw_df.close[-1] : dfy.close[-1] = x : pred_y[-1]
        # print("Tomorrow's SEC price :", self.chart_data.high.iloc[-1] * pred_y[-1] / dfy.high.iloc[-1], 'KRW')
        # model.save_weights('pycharm_pred_stock.h5')
        # model.compile(optimizer='adam', loss='mean_squared_error')
        # print(score)




        #Visualising the results
        #plt.figure()
        #plt.plot(test_y, color='crimson',linestyle='--', label='real stock price')
        #plt.plot(yhs, color='dodgerblue', label='predicted stock price')
        #plt.xticks(range(0,666, 66),labess)
        #plt.title('stock price prediction')
        #plt.xlabel('Year')
        #plt.ylabel('Stock price')
        #plt.legend()
        #plt.show()

        re_st_price = self.pred_chart_data.high.iloc[-1] * yhs[-1] / dfy.high.iloc[-1]
        #print("내일의 실제 고가 : ", self.pred_chart_data.high.iloc[-1])
        #print("내일의 예측 고가 : ", re_st_price, 'KRW')

        My_R2Score = r2_score(test_y,yhs)
        # print(My_R2Score)

        return re_st_price

