import csv

def read_data(filename: str) -> list[dict[str, str | float | int | None]]:
    """
    CSV 파일에서 국가 데이터를 읽어 정제된 리스트로 반환합니다.

    Args:
        filename (str): CSV 파일 경로

    Returns:
        list[dict[str, str | float | int | None]]: 국가 데이터를 담은 딕셔너리 리스트
    """
    data = []

    with open(filename, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            density = row.get("Density (P/Km2)")
            if density is None:
                density = row.get("Density\n(P/Km2)")

            values = [
                row.get("GDP"),
                row.get("Life expectancy"),
                density,
                row.get("Population"),
            ]
            numbers = []

            for value in values:
                cleaned = "".join(
                    character
                    for character in (value or "").strip()
                    if character.isdigit() or character in ".-"
                )
                try:
                    numbers.append(float(cleaned) if cleaned else None)
                except ValueError:
                    numbers.append(None)

            data.append(
                {
                    "Country": (row.get("Country") or "").strip(),
                    "GDP": numbers[0],
                    "Life expectancy": numbers[1],
                    "Density (P/Km2)": (
                        int(numbers[2]) if numbers[2] is not None else None
                    ),
                    "Population": (
                        int(numbers[3]) if numbers[3] is not None else None
                    ),
                }
            )

    return data

def top_gdp(data: list[dict[str, float | None]]) -> tuple[list[tuple[str, str]], int]:
    """
    GDP 기준 상위 5개 국가를 구합니다.

    Args:
        data (list[dict[str, float | None]]): 국가 데이터 리스트

    Returns:
        tuple[list[tuple[str, str]], int]: (국가 이름과 GDP 문자열 튜플 리스트, 유효 국가 수)
    """
    valid_data = [
        (str(row.get("Country", "")), row["GDP"])
        for row in data
        if isinstance(row.get("GDP"), (int, float))
    ]
    valid_data.sort(key=lambda item: item[1], reverse=True)

    return [
        (country, f"{gdp:,.0f}")
        for country, gdp in valid_data[:5]
    ], len(valid_data)

def top_life(data: list[dict[str, float | None]]) -> tuple[list[tuple[str, float]], int]:
    """
    기대수명 기준 상위 5개 국가를 구합니다.

    Args:
        data (list[dict[str, float | None]]): 국가 데이터 리스트

    Returns:
        tuple[list[tuple[str, float]], int]: (국가 이름과 기대수명 튜플 리스트, 유효 국가 수)
    """
    valid_data = [
        (str(row.get("Country", "")), row["Life expectancy"])
        for row in data
        if isinstance(row.get("Life expectancy"), (int, float))
    ]
    valid_data.sort(key=lambda item: item[1], reverse=True)

    return valid_data[:5], len(valid_data)

def top_density(data: list[dict[str, float | None]]) -> tuple[list[tuple[str, int]], int]:
    """
    인구 밀도 기준 상위 5개 국가를 구합니다.

    Args:
        data (list[dict[str, float | None]]): 국가 데이터 리스트

    Returns:
        tuple[list[tuple[str, int]], int]: (국가 이름과 인구 밀도 튜플 리스트, 유효 국가 수)
    """
    valid_data = [
        (str(row.get("Country", "")), row["Density (P/Km2)"])
        for row in data
        if isinstance(row.get("Density (P/Km2)"), (int, float))
    ]
    valid_data.sort(key=lambda item: item[1], reverse=True)

    return valid_data[:5], len(valid_data)

def avg_pop(data: list[dict[str, float | None]]) -> tuple[str, int, int, int]:
    """
    평균 인구 수를 계산합니다.

    Args:
        data (list[dict[str, float | None]]): 국가 데이터 리스트

    Returns:
        tuple[str, int, int, int]: (평균 인구 문자열, 총합, 국가 수, 평균값 정수)
    """
    populations = [
        row["Population"]
        for row in data
        if isinstance(row.get("Population"), (int, float))
    ]

    total = int(sum(populations))
    count = len(populations)
    average = total // count if count else 0

    return f"{average:,}", total, count, average

def summary(data: list[dict[str, float | None]]) -> str:
    """
    각 주요 컬럼의 유효값(Non-Null)과 결측값(Null) 개수를 출력합니다.

    Args:
        data (list[dict[str, float | None]]): 국가 데이터 리스트

    Returns:
        str: 요약 문자열
    """
    columns = [
        ("Country", "Country"),
        ("GDP", "GDP"),
        ("Life", "Life expectancy"),
        ("Density", "Density (P/Km2)"),
        ("Population", "Population"),
    ]
    lines = [
        "Column       Non-Null Count  Null Count  ",
        "-----------------------------------",
    ]

    for label, key in columns:
        valid_count = sum(
            row.get(key) is not None and row.get(key) != ""
            for row in data
        )
        null_count = len(data) - valid_count
        lines.append(f"{label:<12} {valid_count:<15} {null_count:<12}")

    return "\n".join(lines)