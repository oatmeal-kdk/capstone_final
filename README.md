# 기술적 지표 + GA + ESN 주가 매매 신호 (캡스톤)

일봉 주가로 기술적 지표 20개(기간은 GA로 최적화)와 캔들 패턴 5개를 만들어 직접 구현한 Echo State Network(ESN)에 넣고, walk-forward로 매수 / 보유 / 매도 신호를 만들어 단순 보유(buy & hold)와 비교한 1인 캡스톤 프로젝트입니다. 실험은 동결된 상태입니다.

```
가격(yfinance) → GA로 지표 기간 탐색(폴드별, 학습 구간만) → 입력(ta 지표 20 + 캔들 5)
  → 폴드마다: 라벨(cpm_causal) → ESN 학습 → threshold → 테스트 연도 신호
  → 백테스트(다음 날 시가 체결, 비용 포함) → 보유와 비교
```

## 결과

2016-03 ~ 각 종목 데이터 끝, SPY·QQQ·AAPL·GLD 4종목 평균, 비용 0.05% + 슬리피지 0.05%.

| 입력 (ESN 기본값) | Sharpe | 연수익률 | MDD |
|---|---|---|---|
| ta (기본 기간) | 0.695 | 11.5% | −28.0% |
| ta + 캔들 | 0.735 | 12.6% | −28.0% |
| **ta_ga + 캔들 (최종)** | **0.760** | **13.1%** | **−28.9%** |
| 보유 | 0.890 | 18.6% | −33.7% |

- GA 기간과 캔들 입력은 Sharpe를 조금 올렸지만(0.695 → 0.760), **보유를 이기지는 못했습니다.** 낙폭만 보유보다 작습니다.
- ESN 하이퍼파라미터 탐색(후보 243개)은 과거 성과와 다음 해 성과의 순위 상관이 약 0이라, 최종 설정은 고정값을 씁니다.

ESN 탐색·앙상블·규칙 v2를 포함한 전체 표는 `report_tables combos`로 만듭니다.

## 방법

| 단계 | 내용 |
|---|---|
| ESN | reservoir 100, spectral radius 0.9, leak 0.3, ridge readout. numpy로 직접 구현 ([esn.py](legacy_v1/model/esn.py)) |
| GA | 논문(Lin, Yang & Song 2011)의 매매 규칙 19개 파라미터를 학습 구간 CPM 전환점 기준으로 탐색 ([ga/](legacy_v1/ga/)) |
| 라벨 | `cpm_causal`: 학습 구간 가격만으로 찾은 전환점 사이를 −1~+1로 이은 값 (미래 정보 없음) |
| Walk-forward | 학습 5년(rolling) / 검증 1년 / 테스트 1년, 1년씩 이동 |
| 평가 | Sharpe, 연수익률, MDD + 월 블록 부트스트랩 95% 구간 ([judge.py](legacy_v1/experiments/judge.py)) |

단계별 세부 사항, 실험 목록, 규칙 v2 부록은 **[docs/METHODS.md](docs/METHODS.md)** 에 있습니다.

## 실행

Python 3.10 이상. 모든 명령은 저장소 루트에서 실행합니다.

```bash
git clone https://github.com/oatmeal-kdk/capstone_final.git
cd capstone_final
pip install -r requirements.txt        # 테스트까지: requirements-dev.txt

# 1. 가격 받기 (GA 파라미터는 data/params/에 들어 있음)
python -m legacy_v1.data.fetch_prices --tickers SPY QQQ AAPL GLD
# 2. 최종 설정 백테스트 → results/legacy_v1/esn_backtest_ga_ta_candle_s0/
python -m legacy_v1.experiments.select_esn_backtest --tickers SPY QQQ AAPL GLD --inputs ga_ta_candle --seeds 0 --tag s0
# 3. 테스트 (미래 정보 누수·체결 시점 확인)
python -m pytest
```

원래 가격 파일은 저장소에 없고 라이브러리 버전도 고정하지 않아서, 수치가 소수점 단위로 다를 수 있습니다.

## 한계

- 보유 대비 Sharpe·수익률이 낮습니다.
- 최종 비교 종목이 4개뿐입니다.
- reservoir 시드에 따라 신호가 달라집니다.
- 비용·체결 모델이 단순합니다(고정 비용, 전량 매매, 세금 없음).
- 이 저장소는 2026-11-16 시점의 코드입니다. 2026-11-23 발표에서 쓴 이후 실험의 코드는 들어 있지 않습니다.

## 구조

| 경로 | 내용 |
|---|---|
| `legacy_v1/` | GA·ESN·라벨·지표·백테스트 구현, 파이프라인, 실험 스크립트 (이전 저장소의 v1 파이프라인에서 시작해 이 이름) |
| `data/params/` | 저장된 GA 파라미터 |
| `tests/` | 최소 회귀 테스트 |
| `docs/` | 방법 상세, 그림 |
