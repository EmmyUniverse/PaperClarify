# PaperClarify

**Information Gain-based Clarification Question Selection for Academic Paper Search**

모호한 논문 검색 요청을 받았을 때 가장 먼저 물어야 할 확인 질문 하나, 또는 STOP(되묻지 않음)을 고르는 과제입니다. LLM이 직접 고르는 Baseline과 정보 이득(Information Gain, IG) 기반 Agent 2종을 같은 데이터에서 비교했습니다.

- **범위:** single-turn(첫 질문 하나만 선택). 후보 의도와 후보 질문은 사람이 작성해 제공합니다.
- **제외한 것:** 실제 논문 검색, multi-turn, 사용자 시뮬레이터, 모델 학습

## 데이터

| 유형 | 무엇이 모호한가 | 전체 | Dev | Test |
|---|---|---|---|---|
| domain | 적용 분야·데이터 도메인 | 8 | 3 | 5 |
| task | 연구 과제 | 8 | 3 | 5 |
| method | 방법·모델 | 8 | 3 | 5 |
| constraint | 언어·시기 등 조건 | 8 | 3 | 5 |
| multiple | 두 가지 이상 | 12 | 5 | 7 |
| unambiguous | 모호하지 않음 (정답 STOP) | 6 | 3 | 3 |
| 합계 | | 50 | 20 | 30 |

- **작성:** 평가 데이터 50개(`data/evaluation_50.json`)는 **AI가 초안을 작성하고 사람(담당자 A)이 50개 전부 검수·수정해 확정**했습니다.
  - 정답(`best_questions`, `unnecessary_questions`, STOP)은 사람이 판단했습니다. IG 결과로 정하지 않았습니다.
- **구성:**
  - 사례마다 `query`, `candidate_intents`(후보 의도 1~5개), `candidate_questions`(각 질문이 묻는 slot)가 있습니다.
  - 복수 정답을 허용합니다.
- **분할:** seed 42, 유형별 층화로 Dev 20개(`data/development_20.json`)와 Test 30개(`data/test_30.json`)로 나눴습니다.
  - Dev는 분석과 개선에만, Test는 코드 확정 뒤 최종 비교에만 썼습니다.
  - 분할 ID와 검증 결과는 `data/validation_report.txt`에 있습니다(오류 0, 경고 0).
- **형식 예시:** `data/sample.json`, `data/dataset_template.json`. 이 예시는 평가에 포함하지 않습니다.

## 방법

### 공통 인터페이스

```python
select_question(case: dict) -> str   # 질문 ID(예: "Q1") 또는 "STOP"
```

실행기(`run_experiment.py`)는 Agent에 `query`, `candidate_intents`, `candidate_questions`만 넘깁니다. 정답, 실제 의도, 불필요 질문 목록은 Agent에 전달하지 않습니다.

### Information Gain (`information_gain.py`)

질문 q는 slot 하나(예: task, domain)를 묻습니다.

```
IG(q) = H(I) − E_a[ H(I | answer = a) ]
```

- 두 가지를 가정합니다.
  - 후보 의도의 확률이 모두 같습니다(균등 분포).
  - 사용자는 자기 의도의 slot 값을 그대로 답합니다(결정론적 응답).
- 이 가정에서 IG(q)는 후보들 사이의 slot 값 분포의 엔트로피(bit)와 같습니다.
- 예시(후보 4개): 값이 2/1/1로 나뉘면 1.5 bit, 2/2면 1 bit, 모두 같으면 0 bit

### 비교 조건

| 조건 | `--agent` | 구분 | 내용 |
|---|---|---|---|
| Baseline | `baseline` | 주 비교 | `gpt-6-luna` + 프롬프트 `baseline_v1` (`prompts/baseline_prompt.txt`). temperature 1 고정 |
| Improved `ig_base_v1` | `improved` | 주 비교 | IG 최대 질문 선택. 동점이면 질문 ID 순서. 후보 1개·질문 없음·모든 IG 0이면 STOP. LLM 없음 |
| Improved 하이브리드 `ig_filter_llm_v1` | `improved_hybrid` | 주 비교 | 아래 설명 참고 |
| Baseline 로컬 | `baseline_local` | 보조 | Qwen3-4B-Instruct-2507 Q4_K_M(Ollama) + `baseline_v1`. temperature 0, seed 42 |

`ig_filter_llm_v1`의 동작:
1. STOP 규칙은 `ig_base_v1`과 같습니다.
2. IG가 0인 질문을 후보에서 뺍니다.
3. 남은 질문이 1개면 그 질문을 고릅니다.
4. 2개 이상이면 Baseline LLM이 그중에서 고릅니다. Baseline의 모델, 프롬프트, 응답 규칙을 그대로 씁니다.
5. LLM이 STOP이라고 답하면 `ig_base_v1`의 선택으로 대신합니다.

### 평가 지표 (`evaluate.py`)

- **Accuracy:** 정상 예측 중 `best_questions`에 포함된 수 / 전체 사례 수. 실패는 오답으로 셉니다.
- **UQR:** (`unnecessary_questions`를 고른 수 + 명확한 사례에서 질문한 수) / 전체 사례 수. 낮을수록 좋습니다. 실패 수는 따로 보고합니다.
- **Average IG:** 고른 질문의 IG 평균(STOP은 0). **IG Agent가 직접 최대화하는 값이라 독립적인 성능 근거가 아니며, 보조 지표로만 봅니다.**

## Action Item

모든 판단은 Dev 20개로만 했습니다. 자세한 내용은 `ACTION_ITEMS.md`, `results/development/error_analysis.csv`에 있습니다.

1. **초기 결과 (Dev):** Baseline 20/20, 로컬 4B 18/20, `ig_base_v1` 19/20
2. **실패 유형:**
   - 로컬 4B 2건: IG 0인 불필요 질문을 고르거나 STOP을 놓침
   - `ig_base_v1` 1건: 정답보다 IG가 높은 부가 slot을 고름
3. **AI-1:** IG 0 질문을 빼고 STOP 규칙을 적용합니다.
4. **AI-2:** 정보가 있는 질문 중 무엇을 물을지는 LLM이 의미로 판단하게 합니다. → `ig_filter_llm_v1`
5. 주 Baseline은 Dev에서 실패가 없어, 두 정책을 모두 최종 비교에 넣었습니다.
6. 코드를 확정한 뒤(sha256 기록) Test를 실행했고, 테스트 결과를 보고 코드·프롬프트·데이터·정답을 바꾸지 않았습니다.

## 결과 (Test 30, 각 1회 실행, 실패 0건)

| 조건 | Accuracy | Baseline 대비 | UQR | Average IG |
|---|---|---|---|---|
| Baseline `gpt-6-luna` | 0.900 (27/30) | 기준 | 0.000 | 1.450 |
| Improved `ig_base_v1` | 0.867 (26/30) | −3.3%p | 0.000 | 1.555 |
| Improved 하이브리드 | 0.933 (28/30) | +3.3%p | 0.000 | 1.466 |
| Baseline 로컬 4B (보조) | 0.767 (23/30) | −13.3%p | 0.067 | 1.346 |

| Baseline과 비교 | Both Correct | 비교 조건만 정답 | Baseline만 정답 | Both Incorrect |
|---|---|---|---|---|
| `ig_base_v1` | 24 | 2 | 3 | 1 |
| 하이브리드 | 27 | 1 | 0 | 2 |
| 로컬 4B | 22 | 1 | 5 | 2 |

![Accuracy](results/figures/accuracy.png)
![Accuracy by type](results/figures/accuracy_by_type.png)
![UQR](results/figures/uqr.png)

**해석**
- **하이브리드 +1건은 개선 근거가 아닙니다.** 그 1건(EVAL_035)은 필터로 빠진 질문이 없어 LLM 입력이 Baseline과 같았던 사례입니다. 따라서 정책 효과가 아니라 응답 변동으로 봅니다. 확인된 것은 "Baseline보다 나빠지지 않았다(Baseline만 정답 0건)"까지입니다.
- **`ig_base_v1`은 Baseline보다 1건 낮습니다.**
  - 악화 3건 중 2건은 값 종류가 많은 부가 slot의 IG가 핵심 slot보다 높았던 경우이고, 1건은 IG 동점 처리의 한계입니다.
  - 반대로 LLM이 정보량이 낮은 질문을 고른 2건은 바로잡았습니다.
- **결론:** IG는 "정보 없는 질문 걸러내기"에는 맞지만, "무엇이 핵심 질문인가"는 의미 판단이 필요합니다. 이번 실험에서 IG 기반 방법이 강한 LLM Baseline보다 낫다는 근거는 얻지 못했습니다.

전체·유형별 결과, 대표 사례, 해석은 `RESULT_ANALYSIS.md`에 있습니다.

## 제한점

- Test 30개(유형별 3~7개), 각 조건 1회 실행입니다. 조건 간 차이가 1~4건이라 통계적 유의성을 주장할 수 없습니다.
- `gpt-6-luna`는 temperature를 낮출 수 없어 같은 입력에도 답이 달라질 수 있습니다. 날짜가 붙은 스냅샷이 없어 실행 기간 중 내부 모델이 바뀌어도 알 수 없습니다(Dev 11/30, Test 12/02 실행).
- IG는 균등 확률·결정론적 응답을 가정하며, slot의 중요도를 반영하지 않습니다.
- 후보 의도와 질문은 사람이 미리 제공했고, single-turn으로 제한했습니다.
- 평가 데이터는 AI 초안을 사람이 검수한 것입니다. 정답이 하나로 갈리지 않을 수 있는 사례가 있습니다(예: EVAL_031).
- Action Item의 근거는 Dev 실패 1~2건입니다.
- 로컬 4B 조건은 Dev Baseline 결과를 본 뒤 추가한 보조 조건입니다. 로컬 4B에 하이브리드를 적용한 조건은 실행하지 않았습니다.

## 설치

- Python 3.10 이상
- `pip install -r requirements.txt`
- 상용 모델 조건(`baseline`, `improved_hybrid`)에는 환경변수 `OPENAI_API_KEY`가 필요합니다. 키는 코드나 파일에 저장하지 않습니다.
- 로컬 모델 조건(`baseline_local`)에는 [Ollama](https://ollama.com)와 `ollama pull qwen3:4b-instruct-2507-q4_K_M`이 필요합니다. 실험에는 Ollama 0.40.19를 썼습니다.
- `improved`는 외부 호출 없이 실행됩니다.

## 실행

```
python validate_dataset.py --data data/evaluation_50.json --expect-counts
python split_dataset.py --data data/evaluation_50.json --seed 42 --dev-size 20 --out-dir <새 경로> --report <새 경로>/validation_report.txt
python run_experiment.py --agent baseline|baseline_local|improved|improved_hybrid --data data/test_30.json --out results/test/<agent>
python evaluate.py --data data/test_30.json --predictions results/test/<agent>/predictions.csv --out-dir results/test/<agent>
python compare_results.py --a Baseline=results/test/baseline --b Improved=results/test/improved --out results/test/compare_improved
python make_figures.py
python -m unittest discover -s tests -v
```

- 출력 경로에 결과 파일이 있으면 덮어쓰지 않고 멈춥니다. 다시 실행할 때는 새 경로를 지정합니다.
- 상용 모델 조건을 다시 실행하면 API 비용이 들고, temperature 때문에 결과가 저장된 것과 다를 수 있습니다. 저장된 예측(`predictions.csv`)으로 평가·비교·그래프는 그대로 재현할 수 있습니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `data/` | 평가 데이터 50개, Dev/Test 분할, 예시, 검증 보고서 |
| `prompts/` | Baseline 프롬프트 |
| `information_gain.py`, `improved_agent.py`, `improved_hybrid.py` | IG 모듈과 Improved Agent 2종 |
| `baseline.py`, `baseline_local.py`, `llm_client.py`, `run_experiment.py` | Baseline과 공통 실행기 |
| `evaluate.py`, `compare_results.py`, `make_figures.py` | 평가, 비교표, 그래프 |
| `validate_dataset.py`, `split_dataset.py` | 데이터 검증과 분할 |
| `tests/` | 단위 테스트 |
| `results/development/` | Dev 결과, 실패 분석(`error_analysis.csv`, `error_summary.csv`) |
| `results/test/` | Test 조건별 예측·평가·설정, 비교표(`compare_*`), 개선 효과 검토(`c5_review.csv`) |
| `results/figures/`, `results/final_summary.csv`, `results/qualitative_analysis.csv` | 최종 그래프와 요약 |
| `ACTION_ITEMS.md`, `RESULT_ANALYSIS.md` | Action Item, 결과 분석 |

각 실행의 `experiment_config.json`에는 모델, 프롬프트 버전, 데이터와 코드의 sha256, 실행 시각, 토큰 사용량이 기록되어 있습니다.

## 팀 기여

- **A: 이은하 (Dataset & Evaluation):**
  - 데이터 템플릿과 예시를 만들고, AI 초안 50개를 전수 검수·수정해 확정하고 정답을 판단했습니다.
  - 검증·분할 코드와 공통 평가 모듈(`evaluate.py`)을 구현했습니다.
  - 초기 결과의 오류를 분류했고, 최종 결과를 검증해 표·그래프·결과 분석 문서를 작성했습니다.
- **B: 강태우 (Baseline & Experiment):**
  - 실험 환경, LLM 클라이언트, Baseline(상용·로컬)과 공통 실행기를 구현했습니다.
  - Dev와 Test의 모든 실험을 실행하고 비교표를 만들었습니다.
  - GitHub 공개를 준비했습니다.
- **C: 이아윤 (Agent & Improvement):**
  - IG 계산 모듈과 IG 기반 Improved Agent 2종(`ig_base_v1`, `ig_filter_llm_v1`)을 설계·구현했습니다.
  - Dev 실패 분석으로 Action Item을 도출했고, 개선 효과 검토와 발표 자료 통합을 맡았습니다.

## 라이선스

MIT License (`LICENSE`). 코드, 데이터, 결과 파일 모두에 적용됩니다.
