# PaperClarify 결과 분석 (담당자 A, A-6)

- **데이터:** 개발 20개(Dev), 독립 테스트 30개(Test). 50개 모두 AI가 초안을 쓰고 A가 전수 검수해 확정했습니다.
- **실행 횟수:** 모든 조건은 1회 실행입니다.
- **코드 확정:** 테스트 전에 코드를 확정했습니다(ACTION_ITEMS.md 확정본 sha256). 테스트 결과를 보고 코드, 프롬프트, 데이터, 정답을 바꾸지 않았습니다.
- **수치 출처:** `results/test/*/metrics_summary.csv`, `metrics_by_type.csv`, `results/test/compare_*/`. 그래프와 `results/final_summary.csv`는 `make_figures.py`가 이 파일들에서 값을 그대로 옮겨 만듭니다.
- **A-5 검증:** 4개 조건의 평가 결과와 비교표 3쌍을 공통 `evaluate.py`·`compare_results.py`로 다시 만들었습니다. 결과 21개 파일이 저장된 파일과 바이트 단위로 같았습니다.

## 1. 비교 조건

| 조건 | 실행기 `--agent` | 내용 |
|---|---|---|
| Baseline (주 비교) | `baseline` | `gpt-6-luna`가 후보 질문 중 하나 또는 STOP을 고름 (프롬프트 `baseline_v1`) |
| Baseline 로컬 (보조) | `baseline_local` | 같은 프롬프트, 로컬 Qwen3-4B |
| Improved `ig_base_v1` | `improved` | IG 최대 질문 선택. 동점이면 ID 순서, 후보 1개·유효 질문 없음·모든 IG 0이면 STOP (AI-1 포함) |
| Improved 하이브리드 `ig_filter_llm_v1` | `improved_hybrid` | IG 0 질문을 제외하고, IG>0 질문이 2개 이상이면 Baseline LLM이 그중에서 고름 (AI-1 + AI-2) |

## 2. 전체 결과

**Dev 20** (확정 코드, `results/development/integration_01/` 및 `baseline/`)

| 조건 | Accuracy | UQR |
|---|---|---|
| Baseline | 1.000 (20/20) | 0.000 |
| Baseline 로컬 | 0.900 (18/20) | 0.100 |
| `ig_base_v1` | 0.950 (19/20) | 0.000 |
| 하이브리드 | 1.000 (20/20) | 0.000 |

**Test 30** (실패 0건, `results/final_summary.csv`, `results/figures/accuracy.png`, `uqr.png`)

| 조건 | Accuracy | Baseline 대비 (%p) | UQR | Average IG (분모) |
|---|---|---|---|---|
| Baseline | 0.900 (27/30) | 기준 | 0.000 (0/30) | 1.450 (30) |
| Baseline 로컬 (보조) | 0.767 (23/30) | −13.3 | 0.067 (2/30) | 1.346 (30) |
| `ig_base_v1` | 0.867 (26/30) | −3.3 | 0.000 (0/30) | 1.555 (30) |
| 하이브리드 | **0.933 (28/30)** | +3.3 | 0.000 (0/30) | 1.466 (30) |

**사례별 비교** (Baseline 대비, `results/test/compare_*/model_comparison.csv`)

| 비교 조건 | Both Correct | 비교 조건만 정답 | Baseline만 정답 | Both Incorrect |
|---|---|---|---|---|
| Baseline 로컬 | 22 | 1 | 5 | 2 |
| `ig_base_v1` | 24 | 2 | 3 | 1 |
| 하이브리드 | 27 | 1 | 0 | 2 |

## 3. 유형별 결과

`results/figures/accuracy_by_type.png`. 표의 값은 정답 수 / 사례 수입니다.

| 유형 (n) | Baseline | Baseline 로컬 | `ig_base_v1` | 하이브리드 |
|---|---|---|---|---|
| domain (5) | 5 | 3 | 4 | 5 |
| task (5) | 5 | 4 | 5 | 5 |
| method (5) | 5 | 4 | 4 | 5 |
| constraint (5) | 3 | 4 | 4 | 3 |
| multiple (7) | 6 | 5 | 6 | 7 |
| unambiguous (3) | 3 | 3 | 3 | 3 |

- 유형마다 사례가 3~7개라 유형별 차이는 경향으로만 봅니다.
- unambiguous(STOP 정답)는 4개 조건이 모두 맞혔습니다.

## 4. 해석

- **주 비교:** 하이브리드가 Baseline보다 1건 많이 맞혔습니다. 다만 그 1건(EVAL_035)은 필터로 빠진 질문이 없어 LLM 입력이 Baseline과 같았던 사례입니다. 정책 효과가 아니라 응답 변동으로 봅니다(C-5). 따라서 **하이브리드가 Baseline보다 낫다고 결론 내릴 근거는 없습니다.** 확인된 것은 "Baseline보다 나빠지지 않았다(Baseline만 정답 0건)"까지입니다.
- **순수 IG(`ig_base_v1`):** Baseline보다 1건 적게 맞혔습니다(개선 2, 악화 3).
  - 악화 3건 중 2건(EVAL_006, EVAL_024)은 값 종류가 많은 부가 slot의 IG가 핵심 slot보다 높았던 사례입니다. 1건(EVAL_039)은 IG 동점에서 ID 순서로 고른 사례입니다.
  - 이는 Dev에서 AI-2를 도출한 근거(EVAL_012)와 같은 패턴입니다. 하이브리드는 이 3건을 모두 맞혔습니다.
- **UQR:** 주 Baseline과 두 Improved 조건 모두 0입니다. 불필요 질문은 로컬 4B에서만 나왔고(2건, IG 0 질문 선택), 이는 AI-1이 막는 유형입니다. 다만 로컬 4B에 하이브리드를 적용한 조건은 실행하지 않았습니다.
- **Average IG:** `ig_base_v1`이 가장 높지만, IG Agent가 직접 최대화하는 값이므로 독립적인 성능 근거가 아닙니다.

## 5. 대표 사례

자세한 내용은 `results/qualitative_analysis.csv`, `results/test/c5_review.csv`에 있습니다.

**성공**

| id | 내용 |
|---|---|
| EVAL_028 (constraint) | 정답 publication_type이 IG 최대. `ig_base_v1`과 로컬 4B는 맞혔고, `gpt-6-luna`와 하이브리드는 stakeholder를 고름 |
| EVAL_006 (domain) | `ig_base_v1`은 부가 slot period(IG 2.0)를 골라 틀림. 하이브리드는 IG>0 질문 중 LLM이 정답 domain을 골라 맞힘 (AI-2 패턴) |
| EVAL_035 (multiple) | IG 최대인 정답 risk를 `ig_base_v1`과 하이브리드가 고름. 하이브리드 정답은 응답 변동으로 해석 |

**실패**

| id | 내용 |
|---|---|
| EVAL_031 (constraint) | 4개 조건 모두 period(IG 2.0)를 골랐고, 정답은 language(IG 1.0). A는 정답을 유지함. 임상 텍스트 NLP에서는 언어에 따라 공개 데이터셋과 연구 흐름이 갈리기 때문. 다만 period도 합리적일 여지가 있어 정답 모호성 사례로 기록 |
| EVAL_039 (multiple) | IG 동점(1.5)에서 `ig_base_v1`이 ID 순서 규칙으로 Q1을 골라 틀림 |
| EVAL_002 (domain) | 로컬 4B가 IG 0이며 unnecessary인 질문을 고름. EVAL_023도 같은 유형 |

## 6. 제한점

- **표본:** Test 30개, 유형별 3~7개입니다. 조건 간 차이가 1~4건이라 통계적 유의성을 주장할 수 없습니다.
- **실행 횟수:** 각 조건 1회 실행입니다. `gpt-6-luna`는 temperature를 낮출 수 없어(1로 고정) 반복 실행 시 결과가 달라질 수 있습니다.
- **수동 후보:** 후보 의도와 후보 질문은 사람이 미리 작성했습니다. 실제 시스템처럼 후보를 생성하는 단계는 평가하지 않았습니다.
- **데이터:** AI 초안을 사람이 검수했습니다. 정답은 사람 판단이며, EVAL_031처럼 하나로 갈리지 않을 수 있는 사례가 있습니다.
- **IG 가정:** 후보 확률은 균등하고 응답은 결정론적이라고 가정했습니다. slot의 중요도(핵심/부가)는 반영하지 않습니다.
- **범위:** single-turn 첫 질문 선택만 다룹니다. 실제 논문 검색, multi-turn, 사용자 시뮬레이터는 없습니다.
- **Dev 근거:** Action Item의 근거 사례는 유형별 1~2건이라 과적합 위험이 있습니다.

## 7. 재현

```
python make_figures.py
```

- 기존 결과 파일이 있으면 덮어쓰지 않고 중단합니다. 다시 만들려면 `--out-fig`, `--out-summary`로 새 경로를 지정합니다.
- 필요한 패키지는 `matplotlib`입니다.
