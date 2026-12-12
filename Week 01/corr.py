def mean(data: list[float]) -> float:
    mean_data = sum(data) / len(data)
    return mean_data

def variance(data: list[float]) -> float:
    mean_data = mean(data)
    var_data = sum((x - mean_data) ** 2 for x in data) / len(data)
    return var_data

def covariance(x: list[float], y: list[float]) -> float:
    mean_x = mean(x)
    mean_y = mean(y)

    cov_data = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(len(x))) / len(x)   
    return cov_data

def sqrt_iterative(S: float, guess: float = 1.0, tol: float = 1e-9) -> float:
    while True:
        guess = (guess + S/guess) / 2
        if(abs(guess**2 - S) < tol):
            break

    return guess

def correlation(x: list[float], y: list[float]) -> float:
    cov = covariance(x, y)
    std_x = sqrt_iterative(variance(x))
    std_y = sqrt_iterative(variance(y))

    corr = cov / (std_x * std_y)
    return corr

def parse_input(input_str: str) -> list[float]:
    data = list(map(float, input_str.split(',')))
    return data