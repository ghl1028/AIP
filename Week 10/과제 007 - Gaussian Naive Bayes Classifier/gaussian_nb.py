import math

import numpy as np

# ---------- 제공 함수: 고치지 않고 그대로 씁니다 ----------


def normal_logpdf(x, mean, std):
    """정규분포 N(mean, std²) 밀도의 자연로그. 셋째 인자는 표준편차이며, 세 인자는 브로드캐스팅됩니다.
    실습 2 노트북의 normal_logpdf와 같은 값을 NumPy만으로 계산합니다."""
    z = (np.asarray(x, dtype=float) - mean) / std
    return -0.5 * z ** 2 - np.log(std) - 0.5 * math.log(2 * math.pi)


def log_softmax(scores):
    """(N, C) 점수를 샘플마다 클래스 축(axis=1)으로 정규화한 로그 확률. 클래스 축의 최댓값을 먼저 빼는 안정적인 계산입니다."""
    m = scores.max(axis=1, keepdims=True)
    return scores - (m + np.log(np.exp(scores - m).sum(axis=1, keepdims=True)))


def check_fit_inputs(X, y):
    """X를 실수 배열, y를 배열로 바꾸고 형식이 맞지 않으면 ValueError를 일으킵니다. 입력은 바꾸지 않습니다."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array")
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    if len(X) == 0:
        raise ValueError("no training data")
    return X, y


def variance_epsilon(X, var_smoothing):
    """모든 분산에 더할 작은 값: 학습 데이터 전체의 특성별 분산 중 최댓값 × var_smoothing."""
    return var_smoothing * X.var(axis=0).max()


# ---------- 10주차 실습 함수: 실습 노트북에서 작성한 함수 정의만 그대로 옮겨 오세요 ----------
# 실습 1의 prior_probabilities·class_summary, 실습 2의 joint_log_scores


def prior_probabilities(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """라벨 배열 y의 (정렬된 라벨, 라벨별 비율)."""
    # np.unique로 라벨과 개수를 구하고 비율로 바꾸세요.
    labels, counts = np.unique(y, return_counts = True)
    return labels, counts/np.sum(counts)
    


def class_summary(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """품종별 (classes, means, variances, stds). means·variances·stds는 (C, D)."""
    # (C, N) mask로 (C, N, D) 배열을 만들고, axis=1을 nan 집계 함수로 줄이세요.
    classes = np.unique(y)
    masks = y[None, :] == classes[:, None]

    class_X = np.where(masks[:, :, None], X[None, :, :], np.nan)

    # np.mean(data, axis = 1, where = )
    means = np.nanmean(class_X, axis = 1)
    variances = np.nanvar(class_X, axis = 1)
    stds = np.nanstd(class_X, axis = 1)
    
    return classes, means, variances, stds
    


def joint_log_scores(X: np.ndarray, priors: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """(N, D) 샘플의 품종별 점수 log P(c) + Σ_j log p(x_ij | c)를 (N, C)로 구한다."""
    log_densities = normal_logpdf(X[:, None, :], means[None, :, :], stds[None, :, :])
    return np.sum(log_densities, axis=2) + np.log(priors)[None, :]


class GaussianNB:
    """클래스마다 특성별 정규분포를 추정하고, Bayes 정리로 사후확률을 계산하는 분류기입니다."""

    def __init__(self, var_smoothing: float = 1e-9):
        # 제공 코드: classes_가 None이면 아직 학습하지 않았다는 뜻입니다.
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.class_count_ = None
        self.class_prior_ = None
        self.theta_ = None
        self.var_ = None
        self.epsilon_ = None

    def _check_predict_input(self, X) -> np.ndarray:
        # 제공 코드: 학습 전이거나 특성 수가 다르면 ValueError, 아니면 X를 실수 배열로 바꿔 반환합니다.
        if self.classes_ is None:
            raise ValueError("model is not fitted")
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.theta_.shape[1]:
            raise ValueError(f"X has {X.shape[1]} features, but GaussianNB was fitted with {self.theta_.shape[1]}")
        return X

    # ---------- 아래 네 메서드를 완성하세요 ----------
    def fit(self, X, y) -> "GaussianNB":
        """클래스 라벨·개수·사전확률·평균·분산을 저장하고 self를 반환합니다."""
        # TODO: check_fit_inputs로 X, y를 검사·변환하세요.
        X, y = check_fit_inputs(X, y)
        # TODO: np.unique(y, return_counts=True)로 classes_와 class_count_를, prior_probabilities로 class_prior_를,
        #       class_summary로 theta_(평균)와 분산을 구하세요.
        self.classes_, self.class_count_ = np.unique(y, return_counts=True)
        lable, self.class_prior_ = prior_probabilities(y)
        classes, means, variances, stds = class_summary(X, y)
        self.theta_ = means
        # TODO: epsilon_ = variance_epsilon(X, self.var_smoothing), var_ = 분산 + epsilon_을 저장하고 self를 반환하세요.
        self.epsilon_ = variance_epsilon(X, self.var_smoothing)
        self.var_ = variances + self.epsilon_

        return self

    def predict_log_proba(self, X) -> np.ndarray:
        """(N, C) 로그 사후확률을 반환합니다. 열 순서는 classes_와 같습니다."""
        # TODO: self._check_predict_input(X)로 검사·변환하세요.
        X = self._check_predict_input(X)
        # TODO: joint_log_scores로 점수를 구해 log_softmax로 정규화하세요. 넷째 인자는 분산이 아니라 표준편차입니다.
        scores = joint_log_scores(X, self.class_prior_, self.theta_, np.sqrt(self.var_))

        return log_softmax(scores)

    def predict_proba(self, X) -> np.ndarray:
        """(N, C) 사후확률을 반환합니다. 샘플마다 클래스 축의 합이 1입니다."""
        # TODO: predict_log_proba의 결과에 np.exp를 적용하세요.
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        """샘플마다 사후확률이 가장 큰 클래스의 실제 라벨을 반환합니다."""
        # TODO: 샘플마다 클래스 축(axis=1)에서 가장 큰 번호(np.argmax)를 구해 classes_의 라벨로 바꾸세요.
        log_proba = self.predict_log_proba(X)
        class_indices = np.argmax(log_proba, axis=1)

        return self.classes_[class_indices]

    def score(self, X, y) -> float:
        # 제공 코드: 예측이 정답과 같은 비율(정확도)입니다.
        return float(np.mean(self.predict(X) == np.asarray(y)))
    
