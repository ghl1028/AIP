import numpy as np

from gaussian_nb import GaussianNB


def parse_label(token: str) -> int | str:
    """정수 모양('10', '-3')이면 int, 아니면 문자열 그대로 라벨로 쓴다."""
    try:
        return int(token)
    except ValueError:
        return token


def read_rows(tag: str) -> tuple[list[list[float]], list]:
    """'tag N' 줄 다음의 N줄('라벨 특성 특성 ...')을 읽어 (특성 리스트, 라벨 리스트)로 반환한다."""
    name, count = input().split()
    if name != tag:
        raise SystemExit(f"입력 형식 오류: '{tag} N' 줄이 와야 합니다.")
    rows, labels = [], []
    for _ in range(int(count)):
        values = input().split()
        labels.append(parse_label(values[0]))
        rows.append([float(value) for value in values[1:]])
    return rows, labels


def read_csv(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """Iris CSV(헤더 + '특성 4개,품종')를 읽어 (N, 4) 특성 배열과 품종 이름 배열을 반환한다."""
    rows, labels = [], []
    with open(filepath, encoding="utf-8") as infile:
        next(infile)
        for line in infile:
            *values, label = line.strip().split(",")
            rows.append([float(value) for value in values])
            labels.append(label)
    return np.array(rows), np.array(labels)


def number(value, digits: int = 4) -> str:
    """소수 digits자리 문자열. '-0.0000'은 '0.0000'으로 쓴다."""
    text = f"{float(value):.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def numbers(values) -> str:
    return ", ".join(number(value) for value in values)


def labels_text(labels) -> str:
    return ", ".join(str(label) for label in labels)


def print_matrix(title: str, matrix) -> None:
    print(f"{title}:")
    for row in matrix:
        print(numbers(row))


def print_probability_checks(model: GaussianNB, X) -> None:
    """로그 확률과 확률이 모두 유한한지, 확률 행 합이 1인지 출력한다."""
    log_proba = np.asarray(model.predict_log_proba(X))
    proba = np.asarray(model.predict_proba(X))
    print("All finite:", bool(np.isfinite(log_proba).all() and np.isfinite(proba).all()))
    print("Rows sum to 1:", bool(np.allclose(proba.sum(axis=1), 1.0)))


def attempt(title: str, action) -> None:
    """action()을 실행하고, ValueError가 나면 그 메시지를 출력한다."""
    try:
        action()
        print(f"{title}: no error")
    except ValueError as error:
        print(f"{title}: Error: {error}")


def main():
    command = input().split()
    model = GaussianNB()
    if command[0] == "fit":
        X, y = read_rows("train")
        model.fit(np.array(X), np.array(y))
        print("Classes:", labels_text(model.classes_))
        print("Class count:", ", ".join(str(round(float(count))) for count in model.class_count_))
        print("Class prior:", numbers(model.class_prior_))
        print("Theta:")
        for label, row in zip(model.classes_, model.theta_):
            print(f"{label}: {numbers(row)}")
        print("Var:")
        for label, row in zip(model.classes_, model.var_):
            print(f"{label}: {numbers(row)}")
        print(f"Epsilon: {float(model.epsilon_):.4e}")
    elif command[0] == "predict":
        X, y = read_rows("train")
        X_test, y_test = read_rows("test")
        model.fit(np.array(X), np.array(y))
        print("Classes:", labels_text(model.classes_))
        print("Predictions:", labels_text(model.predict(np.array(X_test))))
        print_matrix("Probabilities", model.predict_proba(np.array(X_test)))
        print(f"Accuracy: {model.score(np.array(X_test), np.array(y_test)):.3f}")
    elif command[0] == "log_proba":
        X, y = read_rows("train")
        X_test, y_test = read_rows("test")
        model.fit(np.array(X), np.array(y))
        print("Classes:", labels_text(model.classes_))
        print_matrix("Log probabilities", model.predict_log_proba(np.array(X_test)))
        print("Predictions:", labels_text(model.predict(np.array(X_test))))
        print_probability_checks(model, np.array(X_test))
    elif command[0] == "inputs_unchanged":
        X, y = read_rows("train")
        X_test, y_test = read_rows("test")
        lists_before = ([row[:] for row in X], y[:], [row[:] for row in X_test])
        print("fit returns self:", model.fit(X, y) is model)
        print("Predictions:", labels_text(model.predict(X_test)))
        model.predict_proba(X_test)
        print(f"Accuracy: {model.score(X_test, y_test):.3f}")
        print("Lists unchanged:", (X, y, X_test) == lists_before)
        arrays = (np.array(X), np.array(y), np.array(X_test))
        arrays_before = tuple(array.copy() for array in arrays)
        other = GaussianNB().fit(arrays[0], arrays[1])
        other.predict_proba(arrays[2])
        other.predict(arrays[2])
        print("Arrays unchanged:", all(np.array_equal(a, b) for a, b in zip(arrays, arrays_before)))
    elif command[0] == "refit":
        X_first, y_first = read_rows("train")
        X_second, y_second = read_rows("train")
        X_test, y_test = read_rows("test")
        model.fit(np.array(X_first), np.array(y_first))
        print("First classes:", labels_text(model.classes_))
        print("First theta shape:", tuple(model.theta_.shape))
        model.fit(np.array(X_second), np.array(y_second))
        print("Second classes:", labels_text(model.classes_))
        print("Second theta shape:", tuple(model.theta_.shape))
        print("Second class prior:", numbers(model.class_prior_))
        print("Predictions:", labels_text(model.predict(np.array(X_test))))
        attempt("predict with first data", lambda: model.predict(np.array(X_first)))
    elif command[0] == "not_fitted":
        X = np.array([[0.0, 1.0]])
        attempt("predict before fit", lambda: model.predict(X))
        attempt("predict_proba before fit", lambda: model.predict_proba(X))
        attempt("predict_log_proba before fit", lambda: model.predict_log_proba(X))
    elif command[0] == "bad_inputs":
        attempt("fit with 1-D X", lambda: model.fit(np.array([1.0, 2.0]), np.array([0, 1])))
        attempt("fit with different lengths", lambda: model.fit(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0])))
        attempt("fit with no data", lambda: model.fit(np.empty((0, 2)), np.array([], dtype=int)))
    elif command[0] == "feature_mismatch":
        X = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0], [6.0, 5.0, 4.0, 3.0]])
        model.fit(X, np.array([0, 0, 1, 1]))
        X_short = X[:, :3]
        attempt("predict with 3 features", lambda: model.predict(X_short))
        attempt("predict_proba with 3 features", lambda: model.predict_proba(X_short))
        attempt("predict_log_proba with 3 features", lambda: model.predict_log_proba(X_short))
        print("Predictions with 4 features:", labels_text(model.predict(X)))
    elif command[0] == "iris":
        threshold = float(command[1])
        X, y = read_csv("iris_train.csv")
        X_test, y_test = read_csv("iris_test.csv")
        model.fit(X, y)
        print("Classes:", labels_text(model.classes_))
        print("Class count:", ", ".join(str(round(float(count))) for count in model.class_count_))
        print("Test samples:", len(X_test))
        print(f"Accuracy at least {threshold:.2f}:", model.score(X_test, y_test) >= threshold)
        print_probability_checks(model, X_test)
    else:
        print("알 수 없는 명령:", command[0])


if __name__ == "__main__":
    main()
