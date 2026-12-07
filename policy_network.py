import tensorflow as tf
from keras.models import Sequential
from keras.layers import Activation, LSTM, Dense, BatchNormalization, Bidirectional
from keras.optimizers import adam
import numpy as np


class PolicyNetwork:
    def __init__(self, input_dim=0, output_dim=0, lr=0.001):
        self.input_dim = input_dim
        self.lr = lr
        self.model = Sequential()
        self.model.add(Bidirectional(
            LSTM(512, input_shape=(512, 1, input_dim), return_sequences=True, stateful=False, activation='softsign', dropout=0.5),input_shape=(1,input_dim)))
        self.model.add(BatchNormalization())
        self.model.add(Bidirectional(
            LSTM(512, input_shape=(512, 1, input_dim), return_sequences=True, stateful=False, activation='softsign',
                 dropout=0.5),input_shape=(1,input_dim)))
        self.model.add(BatchNormalization())
        self.model.add(Bidirectional(
            LSTM(512, input_shape=(512, 1, input_dim), return_sequences=False, stateful=False, activation='softsign',
                 dropout=0.5),input_shape=(1,input_dim)))
        self.model.add(BatchNormalization())

        self.model.add(Dense(output_dim))
        self.model.add(Activation('softsign'))

        self.model.compile(optimizer=adam(lr=lr), loss='mse')
        self.prob = None

    def reset(self):
        self.prob = None

    def predict(self, sample):
        sample.append(0)
        self.prob = self.model.predict(np.array(sample).reshape((1, -1, self.input_dim)))[0]
        return self.prob

    def train_on_batch(self, x, y):
        return self.model.train_on_batch(x, y)

    def save_model(self, model_path):
        if model_path is not None and self.model is not None:
            self.model.save_weights(model_path, overwrite=True)

    def load_model(self, model_path):
        if model_path is not None:
            print("에러 전")
            self.model.load_weights(model_path)

            print("에러 후")
