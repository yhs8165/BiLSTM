import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def fnRSI(m_Df, m_N):

    U = np.where(m_Df.diff(1) > 0, m_Df.diff(1), 0)
    D = np.where(m_Df.diff(1) < 0, m_Df.diff(1) *(-1), 0)

    AU = pd.DataFrame(U).rolling( window=m_N, min_periods=m_N).mean()
    AD = pd.DataFrame(D).rolling( window=m_N, min_periods=m_N).mean()
    RSI = AU.div(AD+AU) *100
    return RSI

# abcd = fnRSI(use_df['high'], 14)
#
# plt.figure()
# plt.plot(abcd, color='crimson',linestyle='--', label='real stock price')
# plt.show()