import os
import settings
from keras import Sequential
import tensorflow as tf
from keras.layers import Dense, LSTM, Dropout, Bidirectional
import numpy as np
# import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from keras import backend as K
import keras.backend as K
class Predict:
    def __init__(self, stock_code):
        self.stock_code = stock_code
        self.window_size = 79
        self.data_size = 5
        self.raw_df = pd.read_csv(os.path.join(settings.BASE_DIR, 'data', 'chart_data', '%s.csv' % (self.stock_code)))
        self.raw_df = self.raw_df.loc[::-1].reset_index(drop=True)

    def MinMaxScaler(self, data):
        """최솟값과 최댓값을 이용하여 0 ~ 1 값으로 변환"""
        numerator = data - np.min(data, 0)
        denominator = np.max(data, 0) - np.min(data, 0)
        # 0으로 나누기 에러가 발생하지 않도록 매우 작은 값(1e-7)을 더해서 나눔
        return numerator / (denominator + 1e-7)

    def reverse_min_max_scaling(self, org_x, x): #실제 종가 데이터 price , x 다음날 예측 종가 데이터
        org_x_np = np.asarray(org_x)
        x_np = np.asarray(x)
        return (x_np * (org_x_np.max() - org_x_np.min() + 1e-7)) + org_x_np.min()

    def stock_predict(self):
        # raw_df0 = self.raw_df[self.raw_df['time'] == 901]
        # raw_df1 = self.raw_df[self.raw_df['time'] == 905]
        # raw_df2 = self.raw_df[self.raw_df['time'] == 910]
        # raw_df3 = self.raw_df[self.raw_df['time'] == 915]
        # raw_df4 = self.raw_df[self.raw_df['time'] == 920]
        # raw_df5 = self.raw_df[self.raw_df['time'] == 925]
        # raw_df6 = self.raw_df[self.raw_df['time'] == 930]
        # raw_df7 = self.raw_df[self.raw_df['time'] == 935]
        # raw_df8 = self.raw_df[self.raw_df['time'] == 940]
        # raw_df9 = self.raw_df[self.raw_df['time'] == 945]
        # raw_df10 = self.raw_df[self.raw_df['time'] == 950]
        # raw_df11 = self.raw_df[self.raw_df['time'] == 955]
        # raw_df12 = self.raw_df[self.raw_df['time'] == 1000]
        # raw_df13 = self.raw_df[self.raw_df['time'] == 1005]
        # raw_df14 = self.raw_df[self.raw_df['time'] == 1010]
        # raw_df15 = self.raw_df[self.raw_df['time'] == 1015]
        # raw_df16 = self.raw_df[self.raw_df['time'] == 1020]
        # raw_df17 = self.raw_df[self.raw_df['time'] == 1025]
        # raw_df18 = self.raw_df[self.raw_df['time'] == 1030]
        # raw_df19 = self.raw_df[self.raw_df['time'] == 1035]
        # raw_df20 = self.raw_df[self.raw_df['time'] == 1040]
        # raw_df21 = self.raw_df[self.raw_df['time'] == 1045]
        # raw_df22 = self.raw_df[self.raw_df['time'] == 1050]
        # raw_df23 = self.raw_df[self.raw_df['time'] == 1055]
        # raw_df24 = self.raw_df[self.raw_df['time'] == 1100]
        # raw_df25 = self.raw_df[self.raw_df['time'] == 1105]
        # raw_df26 = self.raw_df[self.raw_df['time'] == 1110]
        # raw_df27 = self.raw_df[self.raw_df['time'] == 1115]
        # raw_df28 = self.raw_df[self.raw_df['time'] == 1120]
        # raw_df29 = self.raw_df[self.raw_df['time'] == 1125]
        # raw_df30 = self.raw_df[self.raw_df['time'] == 1130]
        # raw_df31 = self.raw_df[self.raw_df['time'] == 1135]
        # raw_df32 = self.raw_df[self.raw_df['time'] == 1140]
        # raw_df33 = self.raw_df[self.raw_df['time'] == 1145]
        # raw_df34 = self.raw_df[self.raw_df['time'] == 1150]
        # raw_df35 = self.raw_df[self.raw_df['time'] == 1155]
        # raw_df36 = self.raw_df[self.raw_df['time'] == 1200]
        # raw_df37 = self.raw_df[self.raw_df['time'] == 1205]
        # raw_df38 = self.raw_df[self.raw_df['time'] == 1210]
        # raw_df39 = self.raw_df[self.raw_df['time'] == 1215]
        # raw_df40 = self.raw_df[self.raw_df['time'] == 1220]
        # raw_df41 = self.raw_df[self.raw_df['time'] == 1225]
        # raw_df42 = self.raw_df[self.raw_df['time'] == 1230]
        # raw_df43 = self.raw_df[self.raw_df['time'] == 1235]
        # raw_df44 = self.raw_df[self.raw_df['time'] == 1240]
        # raw_df45 = self.raw_df[self.raw_df['time'] == 1245]
        # raw_df46 = self.raw_df[self.raw_df['time'] == 1250]
        # raw_df47 = self.raw_df[self.raw_df['time'] == 1255]
        # raw_df48 = self.raw_df[self.raw_df['time'] == 1300]
        # raw_df49 = self.raw_df[self.raw_df['time'] == 1305]
        # raw_df50 = self.raw_df[self.raw_df['time'] == 1310]
        # raw_df51 = self.raw_df[self.raw_df['time'] == 1315]
        # raw_df52 = self.raw_df[self.raw_df['time'] == 1320]
        # raw_df53 = self.raw_df[self.raw_df['time'] == 1325]
        # raw_df54 = self.raw_df[self.raw_df['time'] == 1330]
        # raw_df55 = self.raw_df[self.raw_df['time'] == 1335]
        # raw_df56 = self.raw_df[self.raw_df['time'] == 1340]
        # raw_df57 = self.raw_df[self.raw_df['time'] == 1345]
        # raw_df58 = self.raw_df[self.raw_df['time'] == 1350]
        # raw_df59 = self.raw_df[self.raw_df['time'] == 1355]
        # raw_df60 = self.raw_df[self.raw_df['time'] == 1400]
        # raw_df61 = self.raw_df[self.raw_df['time'] == 1405]
        # raw_df62 = self.raw_df[self.raw_df['time'] == 1410]
        # raw_df63 = self.raw_df[self.raw_df['time'] == 1415]
        # raw_df64 = self.raw_df[self.raw_df['time'] == 1420]
        # raw_df65 = self.raw_df[self.raw_df['time'] == 1425]
        # raw_df66 = self.raw_df[self.raw_df['time'] == 1430]
        # raw_df67 = self.raw_df[self.raw_df['time'] == 1435]
        # raw_df68 = self.raw_df[self.raw_df['time'] == 1440]
        # raw_df69 = self.raw_df[self.raw_df['time'] == 1445]
        # raw_df70 = self.raw_df[self.raw_df['time'] == 1450]
        # raw_df71 = self.raw_df[self.raw_df['time'] == 1455]
        # raw_df72 = self.raw_df[self.raw_df['time'] == 1500]
        # raw_df73 = self.raw_df[self.raw_df['time'] == 1505]
        # raw_df74 = self.raw_df[self.raw_df['time'] == 1510]
        # raw_df75 = self.raw_df[self.raw_df['time'] == 1515]
        # raw_df76 = self.raw_df[self.raw_df['time'] == 1520]
        # raw_df77 = self.raw_df[self.raw_df['time'] == 1525]
        # raw_df78 = self.raw_df[self.raw_df['time'] == 1530]

        # raw_df_1 = pd.concat([raw_df0,raw_df1,raw_df2,raw_df3,raw_df4,raw_df5,raw_df6,raw_df7,raw_df8,raw_df9,raw_df10,
        #                       raw_df11,raw_df12,raw_df13,raw_df14,raw_df15,raw_df16,raw_df17,raw_df18,raw_df19,raw_df20,
        #                       raw_df21,raw_df22,raw_df23,raw_df24,raw_df25,raw_df26,raw_df27,raw_df28,raw_df29,raw_df30,
        #                       raw_df31,raw_df32,raw_df33,raw_df34,raw_df35,raw_df36,raw_df37,raw_df38,raw_df39,raw_df40,
        #                       raw_df41,raw_df42,raw_df43,raw_df44,raw_df45,raw_df46,raw_df47,raw_df48,raw_df49,raw_df50,
        #                       raw_df51,raw_df52,raw_df53,raw_df54,raw_df55,raw_df56,raw_df57,raw_df58,raw_df59,raw_df60,
        #                       raw_df61,raw_df62,raw_df63,raw_df64,raw_df65,raw_df66,raw_df67,raw_df68,raw_df69,raw_df70,
        #                       raw_df71,raw_df72,raw_df73,raw_df74,raw_df75,raw_df76,raw_df77,raw_df78])
        #
        # use_df = raw_df_1.sort_index(ascending=True)
        # use_df = use_df.reset_index(drop=True)

        #훈련 모델
        #dfx = use_df[['open', 'high', 'low', 'volume', 'close']]

        #모델 적용

        dfx = self.raw_df[['open', 'high', 'low', 'volume','close']]
        dfx = self.MinMaxScaler(dfx)
        dfy = dfx[['high']]

        x = dfx.values.tolist()
        y = dfy.values.tolist()

        data_x = []
        data_y = []
        for i in range(len(y) - self.window_size):
            _x = x[i: i + self.window_size]  # 다음 날 종가(i+windows_size)는 포함되지 않음
            _y = y[i + self.window_size]  # 다음 날 종가
            data_x.append(_x)
            data_y.append(_y)

        train_size = int(len(data_y) * 0.7)
        train_x = np.array(data_x[0: train_size])
        train_y = np.array(data_y[0: train_size])

        test_size = len(data_y) - train_size
        test_x = np.array(data_x[train_size: len(data_x)])
        test_y = np.array(data_y[train_size: len(data_y)])

        set_A = np.concatenate([train_x, test_x])

        set_B = np.concatenate([train_y, test_y])

        # 지표
        def RMSE_F(y_true, y_pred):
            return K.sqrt(K.mean(K.square(y_pred - y_true)))

        def R2squre(y_true, y_pred):

            SS_res = K.sum(K.square(y_true - y_pred))
            SS_tot = K.sum(K.square(y_true - K.mean(y_true)))
            return (1 - SS_res / (SS_tot + K.epsilon()))

        # # 모델 생성 및 훈련
        # model = Sequential()
        # model.add(Bidirectional(LSTM(256, return_sequences=True, activation='softsign'),
        #                         input_shape=(self.window_size, self.data_size)))
        # model.add(Dropout(0.2))
        # model.add(Bidirectional(LSTM(256, return_sequences=True, activation='softsign')))
        # model.add(Dropout(0.2))
        # model.add(Bidirectional(LSTM(128, activation='softsign')))
        # model.add(Dropout(0.2))
        # model.add(Dense(1))
        # model.compile(loss='mse', optimizer='adam', metrics=['mse', 'mape', R2squre, RMSE_F])
        # model_hisotry = model.fit(train_x, train_y, epochs=10, batch_size=32)

        #model.save('BiLSTM.h5')
        new_model = tf.keras.models.load_model(os.path.join(settings.BASE_DIR, 'models', '005930', 'BiLSTM.h5'), custom_objects={'R2squre' : R2squre, 'RMSE_F' : RMSE_F})
        # model = tf.keras.models.load_model('D:/pythonProject/models/005930/bidirectional_batch14_epoch20.h5')





        #훈련 테스트
        #pred_y = model.predict(test_x)
        pred_y = new_model.predict(set_A)

        # #그래프 그리기
        # plt.figure()
        # plt.plot(set_B, color='crimson',linestyle='--', label='real stock price')
        # plt.plot(pred_y, color='dodgerblue', label='predicted stock price')
        # plt.title('SEC stock price prediction')
        # plt.xlabel('time')
        # plt.ylabel('stock price')
        # plt.legend()
        # plt.show()

        #훈련 모델
        # use_df = use_df['high'].to_numpy()
        # dfy = dfy['high'].to_numpy()

        #모델 적용
        use_df = self.raw_df['high'].to_numpy()
        dfy = dfy['high'].to_numpy()


        predic_stock_list = []
        for i in range(len(pred_y)):
            predict_highstock = use_df[-i] * pred_y[-i] / (dfy[-i]+ 1e-7)
            predic_stock_list.append(predict_highstock)

        predic_stock_list = predic_stock_list[1:]
        predic_stock_list = predic_stock_list[::-1]

        for i in range(80):
            predic_stock_list.insert(0,0)
        return predic_stock_list

Predict_sam = Predict('samsung_copy')
Predict_sam.stock_predict()



