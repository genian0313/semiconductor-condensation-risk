"""반도체 클린룸 냉각 표면의 결로 위험 예측 프로그램

입력 변수
- 공기 온도(℃)
- 상대습도(%)
- 표면 온도(℃)

주요 결과
- 포화 수증기압과 실제 수증기압
- 이슬점
- 결로 여유도
- 위험 단계
- 최대 허용 상대습도
- 최소 권장 표면 온도
- 3,042개 조건 데이터셋
- 가상 시나리오 분석
- 변화 그래프와 결로 위험 지도

주의:
이 프로그램은 교육용 기초 시뮬레이션이며 실제 반도체 공정의
안전 기준이나 정밀 제어값으로 직접 사용할 수 없습니다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import math

import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------------------------------------------------
# 1. Magnus 근사식에 사용할 상수
# ---------------------------------------------------------------------
A = 17.62
B = 243.12       # ℃
E0 = 6.112       # hPa
SAFETY_MARGIN = 3.0  # 권장 결로 여유도(탐구에서 설정한 자체 기준)


# ---------------------------------------------------------------------
# 2. 분석 결과 저장 형식
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class AnalysisResult:
    air_temperature_c: float
    relative_humidity_pct: float
    surface_temperature_c: float
    saturation_vapor_pressure_hpa: float
    actual_vapor_pressure_hpa: float
    dew_point_c: float
    condensation_margin_c: float
    risk_level: str
    theoretical_max_rh_pct: float
    recommended_max_rh_pct_for_3c_margin: float
    minimum_surface_temperature_c: float
    recommended_min_surface_temperature_c_for_3c_margin: float
    recommendation: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


# ---------------------------------------------------------------------
# 3. 입력값 검증
# ---------------------------------------------------------------------
def validate_temperature(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name}은 유한한 숫자여야 합니다.")


def validate_relative_humidity(relative_humidity_pct: float) -> None:
    if not math.isfinite(relative_humidity_pct):
        raise ValueError("상대습도는 유한한 숫자여야 합니다.")
    if not 0 < relative_humidity_pct <= 100:
        raise ValueError("상대습도는 0보다 크고 100 이하여야 합니다.")


# ---------------------------------------------------------------------
# 4. 핵심 열역학 계산 함수
# ---------------------------------------------------------------------
def saturation_vapor_pressure_hpa(temperature_c: float) -> float:
    """Magnus 근사식으로 포화 수증기압(hPa)을 계산한다."""
    validate_temperature(temperature_c, "온도")
    return E0 * math.exp((A * temperature_c) / (B + temperature_c))


def actual_vapor_pressure_hpa(
    air_temperature_c: float,
    relative_humidity_pct: float,
) -> float:
    """공기 온도와 상대습도로 실제 수증기압(hPa)을 계산한다."""
    validate_temperature(air_temperature_c, "공기 온도")
    validate_relative_humidity(relative_humidity_pct)

    return (
        relative_humidity_pct
        / 100.0
        * saturation_vapor_pressure_hpa(air_temperature_c)
    )


def dew_point_c(
    air_temperature_c: float,
    relative_humidity_pct: float,
) -> float:
    """Magnus 근사식으로 이슬점(℃)을 계산한다."""
    validate_temperature(air_temperature_c, "공기 온도")
    validate_relative_humidity(relative_humidity_pct)

    gamma = (
        math.log(relative_humidity_pct / 100.0)
        + (A * air_temperature_c) / (B + air_temperature_c)
    )
    return (B * gamma) / (A - gamma)


def condensation_margin_c(
    surface_temperature_c: float,
    dew_point_temperature_c: float,
) -> float:
    """결로 여유도 = 표면 온도 - 이슬점"""
    validate_temperature(surface_temperature_c, "표면 온도")
    validate_temperature(dew_point_temperature_c, "이슬점")
    return surface_temperature_c - dew_point_temperature_c


def classify_risk(margin_c: float) -> str:
    """탐구에서 설정한 자체 기준으로 위험 단계를 분류한다."""
    if not math.isfinite(margin_c):
        raise ValueError("결로 여유도는 유한한 숫자여야 합니다.")

    if margin_c > 3.0:
        return "안전"
    if margin_c > 1.0:
        return "주의"
    if margin_c > 0.0:
        return "경고"
    return "위험"


# ---------------------------------------------------------------------
# 5. 관리 조건 역산 함수
# ---------------------------------------------------------------------
def max_allowed_relative_humidity_pct(
    air_temperature_c: float,
    surface_temperature_c: float,
    safety_margin_c: float = 0.0,
) -> float:
    """주어진 공기·표면 온도에서 허용 가능한 최대 상대습도를 계산한다.

    safety_margin_c=0이면 이론적 결로 경계,
    safety_margin_c=3이면 3℃ 여유를 확보하는 기준이다.
    """
    validate_temperature(air_temperature_c, "공기 온도")
    validate_temperature(surface_temperature_c, "표면 온도")

    if not math.isfinite(safety_margin_c) or safety_margin_c < 0:
        raise ValueError("안전 여유도는 0 이상의 유한한 숫자여야 합니다.")

    target_dew_point_c = surface_temperature_c - safety_margin_c
    ratio = (
        saturation_vapor_pressure_hpa(target_dew_point_c)
        / saturation_vapor_pressure_hpa(air_temperature_c)
    )
    return min(100.0, max(0.0, 100.0 * ratio))


def minimum_surface_temperature_c(
    air_temperature_c: float,
    relative_humidity_pct: float,
    safety_margin_c: float = 0.0,
) -> float:
    """주어진 온습도에서 필요한 최소 표면 온도를 계산한다."""
    if not math.isfinite(safety_margin_c) or safety_margin_c < 0:
        raise ValueError("안전 여유도는 0 이상의 유한한 숫자여야 합니다.")

    return (
        dew_point_c(air_temperature_c, relative_humidity_pct)
        + safety_margin_c
    )


def build_recommendation(
    risk_level: str,
    current_rh_pct: float,
    recommended_max_rh_pct: float,
    current_surface_temperature_c: float,
    recommended_min_surface_temperature_c: float,
) -> str:
    """현재 조건에 맞는 간단한 관리 제안을 만든다."""
    if risk_level == "안전":
        return "현재 계산 조건에서는 3℃ 초과의 결로 여유가 있습니다."

    rh_reduction = max(0.0, current_rh_pct - recommended_max_rh_pct)
    surface_increase = max(
        0.0,
        recommended_min_surface_temperature_c - current_surface_temperature_c,
    )

    return (
        f"3℃의 여유를 확보하려면 상대습도를 약 {rh_reduction:.1f}%p 낮추거나 "
        f"표면 온도를 약 {surface_increase:.1f}℃ 높이는 방안을 검토할 수 있습니다."
    )


# ---------------------------------------------------------------------
# 6. 단일 조건 종합 분석
# ---------------------------------------------------------------------
def analyze_condition(
    air_temperature_c: float,
    relative_humidity_pct: float,
    surface_temperature_c: float,
) -> AnalysisResult:
    """하나의 온도·습도·표면 온도 조건을 종합 분석한다."""
    es = saturation_vapor_pressure_hpa(air_temperature_c)
    e = actual_vapor_pressure_hpa(
        air_temperature_c,
        relative_humidity_pct,
    )
    td = dew_point_c(
        air_temperature_c,
        relative_humidity_pct,
    )
    margin = condensation_margin_c(
        surface_temperature_c,
        td,
    )
    risk = classify_risk(margin)

    theoretical_max_rh = max_allowed_relative_humidity_pct(
        air_temperature_c,
        surface_temperature_c,
        safety_margin_c=0.0,
    )
    recommended_max_rh = max_allowed_relative_humidity_pct(
        air_temperature_c,
        surface_temperature_c,
        safety_margin_c=SAFETY_MARGIN,
    )
    minimum_surface = minimum_surface_temperature_c(
        air_temperature_c,
        relative_humidity_pct,
        safety_margin_c=0.0,
    )
    recommended_min_surface = minimum_surface_temperature_c(
        air_temperature_c,
        relative_humidity_pct,
        safety_margin_c=SAFETY_MARGIN,
    )

    recommendation = build_recommendation(
        risk,
        relative_humidity_pct,
        recommended_max_rh,
        surface_temperature_c,
        recommended_min_surface,
    )

    return AnalysisResult(
        air_temperature_c=air_temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        surface_temperature_c=surface_temperature_c,
        saturation_vapor_pressure_hpa=es,
        actual_vapor_pressure_hpa=e,
        dew_point_c=td,
        condensation_margin_c=margin,
        risk_level=risk,
        theoretical_max_rh_pct=theoretical_max_rh,
        recommended_max_rh_pct_for_3c_margin=recommended_max_rh,
        minimum_surface_temperature_c=minimum_surface,
        recommended_min_surface_temperature_c_for_3c_margin=recommended_min_surface,
        recommendation=recommendation,
    )


# ---------------------------------------------------------------------
# 7. 3,042개 조건 데이터셋 생성
# ---------------------------------------------------------------------
def generate_dataset() -> pd.DataFrame:
    """18~30℃, 20~80%, 8~25℃ 조합의 데이터셋을 생성한다."""
    rows: list[dict[str, float | str]] = []

    for air_temperature in range(18, 31):          # 13개
        for relative_humidity in range(20, 81, 5): # 13개
            for surface_temperature in range(8, 26):  # 18개
                result = analyze_condition(
                    air_temperature,
                    relative_humidity,
                    surface_temperature,
                )
                rows.append(result.to_dict())

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 8. 반도체 클린룸 가상 시나리오 분석
# ---------------------------------------------------------------------
def analyze_scenarios() -> pd.DataFrame:
    scenarios = [
        {
            "scenario": "정상 운전",
            "air_temperature_c": 23.0,
            "relative_humidity_pct": 40.0,
            "surface_temperature_c": 16.0,
        },
        {
            "scenario": "공조 이상",
            "air_temperature_c": 23.0,
            "relative_humidity_pct": 65.0,
            "surface_temperature_c": 16.0,
        },
        {
            "scenario": "저온 부품 반입",
            "air_temperature_c": 23.0,
            "relative_humidity_pct": 50.0,
            "surface_temperature_c": 8.0,
        },
        {
            "scenario": "복합 이상",
            "air_temperature_c": 25.0,
            "relative_humidity_pct": 70.0,
            "surface_temperature_c": 10.0,
        },
    ]

    rows: list[dict[str, float | str]] = []

    for scenario in scenarios:
        result = analyze_condition(
            scenario["air_temperature_c"],
            scenario["relative_humidity_pct"],
            scenario["surface_temperature_c"],
        )
        row = {"scenario": scenario["scenario"], **result.to_dict()}
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 9. 그래프 제작
# ---------------------------------------------------------------------
def save_dew_point_graph(output_dir: Path) -> None:
    """상대습도에 따른 이슬점 변화를 저장한다."""
    relative_humidities = range(20, 81)

    plt.figure(figsize=(8, 5))
    for air_temperature in [18, 24, 30]:
        dew_points = [
            dew_point_c(air_temperature, rh)
            for rh in relative_humidities
        ]
        plt.plot(
            relative_humidities,
            dew_points,
            label=f"Air {air_temperature}℃",
        )

    plt.xlabel("Relative humidity (%)")
    plt.ylabel("Dew point (℃)")
    plt.title("Dew point vs. relative humidity")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "dew_point_vs_humidity.png", dpi=200)
    plt.close()


def save_condensation_boundary_graph(output_dir: Path) -> None:
    """표면 온도별 결로 경계 상대습도를 저장한다."""
    air_temperatures = range(18, 31)

    plt.figure(figsize=(8, 5))
    for surface_temperature in [10, 15, 20]:
        max_rhs = [
            max_allowed_relative_humidity_pct(
                air_temperature,
                surface_temperature,
            )
            for air_temperature in air_temperatures
        ]
        plt.plot(
            air_temperatures,
            max_rhs,
            marker="o",
            label=f"Surface {surface_temperature}℃",
        )

    plt.xlabel("Air temperature (℃)")
    plt.ylabel("Maximum relative humidity (%)")
    plt.title("Condensation boundary")
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "condensation_boundary.png", dpi=200)
    plt.close()


def save_risk_map(
    dataframe: pd.DataFrame,
    output_dir: Path,
    surface_temperature_c: int,
) -> None:
    """특정 표면 온도에서 온도·상대습도별 위험 지도를 저장한다."""
    risk_score = {
        "안전": 0,
        "주의": 1,
        "경고": 2,
        "위험": 3,
    }

    selected = dataframe[
        dataframe["surface_temperature_c"] == surface_temperature_c
    ].copy()
    selected["risk_score"] = selected["risk_level"].map(risk_score)

    pivot = selected.pivot(
        index="relative_humidity_pct",
        columns="air_temperature_c",
        values="risk_score",
    )

    plt.figure(figsize=(8, 5))
    image = plt.imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        extent=[
            pivot.columns.min(),
            pivot.columns.max(),
            pivot.index.min(),
            pivot.index.max(),
        ],
    )
    plt.xlabel("Air temperature (℃)")
    plt.ylabel("Relative humidity (%)")
    plt.title(f"Condensation risk map: surface {surface_temperature_c}℃")
    plt.colorbar(image, label="Risk score (0=safe, 3=risk)")
    plt.tight_layout()
    plt.savefig(
        output_dir / f"risk_map_surface_{surface_temperature_c}c.png",
        dpi=200,
    )
    plt.close()


# ---------------------------------------------------------------------
# 10. 결과 출력
# ---------------------------------------------------------------------
def print_result(result: AnalysisResult) -> None:
    print("\n=== 단일 조건 분석 결과 ===")
    print(f"공기 온도: {result.air_temperature_c:.1f}℃")
    print(f"상대습도: {result.relative_humidity_pct:.1f}%")
    print(f"표면 온도: {result.surface_temperature_c:.1f}℃")
    print(f"포화 수증기압: {result.saturation_vapor_pressure_hpa:.2f} hPa")
    print(f"실제 수증기압: {result.actual_vapor_pressure_hpa:.2f} hPa")
    print(f"이슬점: {result.dew_point_c:.2f}℃")
    print(f"결로 여유도: {result.condensation_margin_c:.2f}℃")
    print(f"위험 단계: {result.risk_level}")
    print(f"이론적 최대 상대습도: {result.theoretical_max_rh_pct:.2f}%")
    print(
        "3℃ 여유 권장 최대 상대습도: "
        f"{result.recommended_max_rh_pct_for_3c_margin:.2f}%"
    )
    print(
        "3℃ 여유 권장 최소 표면 온도: "
        f"{result.recommended_min_surface_temperature_c_for_3c_margin:.2f}℃"
    )
    print(f"권장 사항: {result.recommendation}")


# ---------------------------------------------------------------------
# 11. 기본 검증
# ---------------------------------------------------------------------
def run_basic_tests() -> None:
    """이론적 관계가 코드에서 올바르게 구현되었는지 확인한다."""
    assert abs(dew_point_c(20.0, 100.0) - 20.0) < 1e-9
    assert dew_point_c(24.0, 70.0) > dew_point_c(24.0, 40.0)
    assert classify_risk(4.0) == "안전"
    assert classify_risk(2.0) == "주의"
    assert classify_risk(0.5) == "경고"
    assert classify_risk(0.0) == "위험"

    air_temperature = 24.0
    surface_temperature = 15.0
    max_rh = max_allowed_relative_humidity_pct(
        air_temperature,
        surface_temperature,
    )
    assert (
        abs(
            dew_point_c(air_temperature, max_rh)
            - surface_temperature
        )
        < 1e-9
    )

    print("기본 검증을 모두 통과했습니다.")


# ---------------------------------------------------------------------
# 12. 전체 프로그램 실행
# ---------------------------------------------------------------------
def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    figure_dir = root / "figures"

    data_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)

    # 1) 계산식 검증
    run_basic_tests()

    # 2) 대표 조건 분석
    representative_result = analyze_condition(
        air_temperature_c=24.0,
        relative_humidity_pct=60.0,
        surface_temperature_c=14.0,
    )
    print_result(representative_result)

    # 3) 전체 데이터셋 생성 및 저장
    dataset = generate_dataset()
    dataset.to_csv(
        data_dir / "condensation_dataset.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 4) 위험 단계별 조건 수 출력
    order = ["안전", "주의", "경고", "위험"]
    risk_summary = (
        dataset["risk_level"]
        .value_counts()
        .reindex(order, fill_value=0)
    )
    print("\n=== 전체 3,042개 조건 위험 단계 ===")
    print(risk_summary)

    # 5) 가상 시나리오 분석 및 저장
    scenario_results = analyze_scenarios()
    scenario_results.to_csv(
        data_dir / "scenario_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("\n=== 가상 시나리오 결과 ===")
    print(
        scenario_results[
            [
                "scenario",
                "dew_point_c",
                "condensation_margin_c",
                "risk_level",
            ]
        ].to_string(index=False)
    )

    # 6) 그래프 저장
    save_dew_point_graph(figure_dir)
    save_condensation_boundary_graph(figure_dir)
    for surface_temperature in [10, 15, 20]:
        save_risk_map(
            dataset,
            figure_dir,
            surface_temperature,
        )

    print("\n완료:")
    print(f"- 데이터 폴더: {data_dir}")
    print(f"- 그래프 폴더: {figure_dir}")


if __name__ == "__main__":
    main()
