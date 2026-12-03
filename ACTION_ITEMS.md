# ACTION_ITEMS (담당자 C, C-3)

근거 자료는 Dev 20개만 사용했습니다(`results/development/error_analysis.csv`, `error_summary.csv`). 테스트 데이터는 쓰지 않았습니다.

## 초기 결과 요약 (Dev 20, 각 1회 실행)

| 조건 | Accuracy | 실패 | 주 오류 |
|---|---|---|---|
| Baseline `gpt-6-luna` (주 비교) | 1.00 | 0 | - |
| Baseline 로컬 Qwen3-4B (보조, Report_B 0.6 합의 전) | 0.90 | 2 | 2_unnecessary ×2 (EVAL_027, EVAL_047) |
| Improved `ig_base_v1` (명세 §5 기본 정책) | 0.95 | 1 | 5a_priority_higher (EVAL_012) |

- **관찰:** 주 Baseline은 Dev에서 실패하지 않았습니다. 따라서 이 조건만으로는 개선 근거가 없습니다.
- **관찰:** 실패는 두 유형뿐입니다. (1) LLM이 IG 0인 질문을 고르거나 STOP을 놓친 경우, (2) IG가 핵심이 아닌 부가 slot을 고른 경우입니다.
- **추정:** 1회 실행 결과라 반복해도 같은 결과가 나올지는 알 수 없습니다. 근거 사례도 유형별로 1~2건이라 과적합 위험이 있습니다.

## AI-1. IG 0 질문 제외와 STOP 규칙

- **문제:** LLM이 정보가 없는 질문을 고르거나, 명확한 사례에서 STOP 대신 질문을 고릅니다.
- **근거 사례:**
  - 로컬 4B EVAL_027: IG 0인 Q1을 골랐습니다(정답 Q2, IG 1.585).
  - 로컬 4B EVAL_047: 후보가 1개인데 Q1을 골랐습니다(정답 STOP).
- **개선:**
  - 후보가 1개이거나, 질문이 없거나, 모든 IG가 0이면 STOP합니다.
  - IG가 0인 질문은 선택 대상에서 뺍니다.
- **검증 지표:** UQR, unambiguous 유형의 Accuracy

## AI-2. 정보가 있는 질문 중 무엇을 물을지 의미로 판단

- **문제:** 균등 확률을 가정한 IG는 slot이 핵심인지 부가인지를 반영하지 못합니다.
- **근거 사례:** `ig_base_v1` EVAL_012에서 programming_language(IG 2.0)를 골랐습니다. 정답은 task(Q3, IG 1.0)이고, 두 LLM은 모두 Q3를 골랐습니다.
- **개선:** IG가 0보다 큰 질문이 2개 이상이면 Baseline LLM이 그중에서 고릅니다.
  - Baseline LLM 설정(`baseline.py`의 모델, 프롬프트 `baseline_v1`, 응답 규칙)은 바꾸지 않습니다.
  - LLM이 STOP이라고 답하면 `ig_base_v1`의 선택으로 대체합니다.
- **검증 지표:** Accuracy, 유형별 Accuracy(task, multiple)
- **주의:** 근거가 1건입니다. 프롬프트, 모델, 응답 규칙은 Baseline과 같게 두고 조정하지 않습니다.

## 최종 비교 조건 (팀 결정: 두 정책 모두 비교)

| 조건 | 파일 | `--agent` | 정책 | Action Item |
|---|---|---|---|---|
| Improved (순수 IG) | `improved_agent.py` | `improved` | `ig_base_v1` | AI-1 (IG 최대 선택에 포함) |
| Improved (하이브리드) | `improved_hybrid.py` | `improved_hybrid` | `ig_filter_llm_v1` | AI-1 + AI-2 |

- **외부 전송:** 하이브리드는 IG가 0보다 큰 질문이 2개 이상인 사례에서만 API를 호출합니다(Dev 9건). 보내는 필드는 Baseline과 같은 3개뿐이고, 질문 목록만 필터링된 상태입니다.
- **확정:** 12/02 B-4 코드 확정 체크포인트에서 A·B·C가 확정했습니다. 확정본 sha256은 `improved_agent.py` `710a0a66…`, `improved_hybrid.py` `332a9ace…`, `information_gain.py` `d1c783a2…`입니다. 테스트 결과를 본 뒤에 바꾸지 않았습니다.
- **해석 원칙:** Accuracy와 UQR을 중심으로 해석합니다. Average IG는 보조 지표입니다(명세 §5).
