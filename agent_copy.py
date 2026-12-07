import numpy as np


class Agent:
    STATE_DIM = 2  # 주식 보유 비율, 포트폴리오 가치 비율

    # 매매 수수료 및 세금
    TRADING_CHARGE = 0.00015  # 거래 수수료 0.015%
    TRADING_TAX = 0.003  # 거래세 0.25%

    # 행동
    ACTION_BUY = 0
    ACTION_SELL = 1
    ACTION_HOLD = 2
    # 신경망에서 확률을 구할 행동
    ACTIONS = [ACTION_BUY, ACTION_SELL,ACTION_HOLD]
    NUM_ACTIONS = len(ACTIONS)  # 인공 신경망에서 고려할 출력값의 개수

    def __init__(self, environment,pred_stock, min_trading_unit=1, max_trading_unit=2,
            delayed_reward_threshold=.05):
        self.environment = environment
        self.pred_stock = pred_stock
        self.min_trading_unit = min_trading_unit  # 최소 단일 거래 단위
        self.max_trading_unit = max_trading_unit  # 최대 단일 거래 단위
        self.delayed_reward_threshold = delayed_reward_threshold  # 지연보상 임계치

        # Agent 클래스의 속성
        self.initial_balance = 0  # 초기 자본금
        self.balance = 0  # 현재 현금 잔고
        self.num_stocks = 0  # 보유 주식 수

        self.portfolio_value = 0
        self.base_portfolio_value = 0  # 직전 학습 시점의 PV

        self.num_buy = 0
        self.num_sell = 0  # 행동 횟수
        self.num_hold = 0
        self.immediate_reward = 0  # 즉시 보상

        self.ratio_hold = 0  # 주식 보유 비율
        self.ratio_portfolio_value = 0  # 포트폴리오 가치 비율



    def reset(self):
        self.balance = self.initial_balance
        self.num_stocks=0
        self.portfolio_value = self.initial_balance
        self.base_portfolio_value = self.initial_balance
        self.num_buy = 0
        self.num_sell = 0
        self.num_hold = 0
        self.immediate_reward = 0
        self.ratio_hold=0
        self.ratio_portfolio_value=0

    def set_balance(self, balance):
        self.initial_balance = balance

    def get_states(self):
        self.ratio_hold = self.num_stocks / int(
            self.portfolio_value / self.environment.get_price())
        self.ratio_portfolio_value = (
                self.portfolio_value / self.base_portfolio_value
        )
        return (
            self.ratio_hold,
            self.ratio_portfolio_value
        )

    def decide_action(self, policy_network, sample, epsilon):
        confidence = 0
        if np.random.rand() < epsilon:
            exploration = True
            action = np.random.randint(self.NUM_ACTIONS)
        else:
            exploration = False
            probs = policy_network.predict(sample)
            action = np.argmax(probs) if np.max(probs) >= 0.1 else Agent.ACTION_HOLD
            confidence = probs[action]
        return action, confidence, exploration

    def validate_action(self, action):
        if action == Agent.ACTION_BUY:
            if self.balance < self.environment.get_price() * (
                    1 + self.TRADING_CHARGE) * self.min_trading_unit:
                return False
        elif action == Agent.ACTION_SELL:
            if self.num_stocks <= 0:
                return False
        return True

    def decide_trading_unit(self, confidence):
        if np.isnan(confidence):
            return self.min_trading_unit
        added_traiding = max(min(
            int(confidence * (self.max_trading_unit -
                              self.min_trading_unit)),
            self.max_trading_unit - self.min_trading_unit
        ), 0)
        return self.min_trading_unit + added_traiding

    def act(self, action, confidence):
        plus = 0
        pred_stock = self.pred_stock
        if not self.validate_action(action):
            action = Agent.ACTION_HOLD
        curr_price = self.environment.get_price()
        self.immediate_reward = 0

        if action == Agent.ACTION_BUY:
            trading_unit = self.decide_trading_unit(confidence)
            balance = (
                    self.balance - curr_price * (1 + self.TRADING_CHARGE) \
                    * trading_unit
            )
            if balance < 0:
                trading_unit = max(min(
                    int(self.balance / (
                            curr_price * (1 + self.TRADING_CHARGE))), self.max_trading_unit),
                    self.min_trading_unit
                )
            invest_amount = curr_price * (1 + self.TRADING_CHARGE) \
                            * trading_unit
            self.balance -= invest_amount
            self.num_stocks += trading_unit
            self.num_buy += 1

        elif action == Agent.ACTION_SELL:
            plus = 0
            trading_unit = self.decide_trading_unit(confidence)
            trading_unit = min(trading_unit, self.num_stocks)

            if pred_stock - 500 < curr_price < pred_stock + 500:
                plus = 0.5

            invest_amount = curr_price * trading_unit * (1 - (self.TRADING_TAX + self.TRADING_CHARGE))
            if invest_amount > 0:
                self.num_stocks -= trading_unit
                self.balance += invest_amount
                self.num_sell += 1


        elif action == Agent.ACTION_HOLD:
            self.num_hold += 1
        self.portfolio_value = self.balance + curr_price \
                               * self.num_stocks
        profitloss = (
                (self.portfolio_value - self.base_portfolio_value) \
                / self.base_portfolio_value
        )

        self.immediate_reward = 1 if profitloss >=0 else -1

        if profitloss > self.delayed_reward_threshold:
            delayed_reward = 1 + plus
            self.base_portfolio_value =self.portfolio_value
        elif profitloss < -self.delayed_reward_threshold:
            delayed_reward = -1
            self.base_portfolio_value = self.portfolio_value
        else:
            delayed_reward = 0

        return self.immediate_reward, delayed_reward
