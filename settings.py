import locale
import os
import platform
import time

# 경로 설정

#BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# C:\Users\user\PycharmProjects\pythonProject
os.chdir('D:/pythonProject')
BASE_DIR = os.path.dirname(os.path.abspath('D:/pythonProject/settings.py'))


# 로케일 설정
if 'Linux' in platform.system() or 'Darwin' in platform.system():
    locale.setlocale(locale.LC_ALL, 'ko_KR.UTF-8')
elif 'Windows' in platform.system():
    locale.setlocale(locale.LC_ALL, '')


def timestr():
    now = time.localtime()
    s = "%04d%02d%02d%02d%02d%02d" % (now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec)
    return s

