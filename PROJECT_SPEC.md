# PaperClarify --- 공통 프로젝트 명세

## 1. 목적 및 범위

-   연구 제목: Information Gain-based Clarification Question Selection for Academic Paper Search.
-   모호한 논문 검색 요청에서 가장 적절한 첫 질문 또는 STOP을 선택한다.
-   Single-turn, 수동 작성 후보 기반 비교: LLM Baseline vs. IG 기반 Improved Agent.
-   평가 데이터 50개는 AI가 초안을 작성하고 A가 전수 검수·수정하여 확정한다. 정답(best_questions, unnecessary_questions, STOP)은 A가 최종 판단한다. 개발 20개, 독립 테스트 30개로 분리한다.
-   3일 분량의 작업 시간으로 진행하며 연속 날짜일 필요는 없다.
-   실제 논문 검색, multi-turn, 사용자 시뮬레이터, 학습, ablation은 제외한다.

## 2. 공통 실행 규칙

AI Coding Agent는 기존 보안 규칙과 이 명세 및 자신의 TASK 파일을 먼저 읽는다. 단계별 실행 계획, 명령, 입력, 산출물을 설명하고 승인 후 실행한다. 한 단계 완료 후 변경 파일, 테스트 결과, 오류, 전달 파일을 보고하고 다음 단계 승인을 기다린다. 기존 파일 수정·덮어쓰기·삭제는 승인 없이 금지한다. 다른 담당자의 산출물이 없으면 해당 단계에서 대기하며 가짜 결과로 대체하지 않는다. 독립적인 준비 작업은 승인 후 진행 가능하다. API 키는 환경변수로만 관리하고 민감정보를 외부로 전송하지 않는다. 공개 전 별도 승인을 받는다. 공통 인터페이스 변경은 팀 합의가 필요하다.

## 3. 데이터 계약

JSON 파일은 사례 객체의 배열이다. 아래는 형식 설명용 예시이며 평가 50개에 포함하지 않는다.

``` json
[
  {
    "id": "SAMPLE_001",
    "query": "병리 이미지 분석에 활용할 VLM 논문을 찾아줘.",
    "ambiguity_type": "multiple",
    "ground_truth_intent": {"task": "report_generation", "image": "WSI"},
    "candidate_intents": [
      {"task": "report_generation", "image": "WSI"},
      {"task": "classification", "image": "WSI"},
      {"task": "vqa", "image": "patch"},
      {"task": "report_generation", "image": "patch"}
    ],
    "candidate_questions": [
      {"id": "Q1", "slot": "task", "text": "어떤 연구 Task인가요?"},
      {"id": "Q2", "slot": "image", "text": "WSI와 Patch 중 무엇인가요?"}
    ],
    "best_questions": ["Q1"],
    "unnecessary_questions": [],
    "split": "sample"
  }
]
```

유형별 수: domain 8, task 8, method 8, constraint 8, multiple 12, unambiguous 6. 모호한 사례는 서로 다른 후보 의도 3\~5개, 질문 2\~4개를 권장한다. 명확한 사례는 후보 의도 1개를 허용하고 STOP을 정답으로 지정한다. 질문 slot은 모든 후보에 존재하고 값은 비교 가능한 문자열이어야 한다. 이미 알려진 정보는 후보 간 동일하게 유지한다. 복수 정답 허용. best_questions와 unnecessary_questions는 서로 겹치지 않도록 한다. STOP은 예약 ID이며 질문 목록에 넣지 않는다. 정답은 사람이 판단하며 IG 결과로 정하지 않는다. 고정 seed 42로 유형별 비율을 최대한 유지해 20/30 분리하고 ID 목록을 고정한다. A는 모델 확정 전 테스트 파일과 정답을 B/C에 전달하지 않는다.

## 4. 코드 계약

Python 3.10 이상, 최소 의존성 사용. Agent 공통 함수 `select_question(case: dict) -> str`은 query, candidate_intents, candidate_questions만 포함한 새 객체를 받아 질문 ID 또는 STOP을 반환한다. ID, split, 정답, 실제 의도, 불필요 질문 목록은 Agent에 전달하지 않는다. 실행기는 `run_experiment.py --agent baseline|improved --data PATH --out PATH` 형식을 사용한다. 예측 CSV 필수 컬럼: id, selected_question, status, latency_ms, error. status는 ok 또는 error; 실패 시 선택값은 빈 문자열. 설정 JSON에 모델명, 프롬프트 버전, seed, 실행 시각, 코드 버전 등을 기록한다. IG 상세 점수는 별도 로그에 저장 가능하다. `information_gain.py`는 `information_gain(intents, slot) -> float`를 제공한다. `evaluate.py --data PATH --predictions PATH --out-dir PATH`는 공통 평가를 수행한다. 결과 경로는 실행별로 구분하여 덮어쓰지 않는다.

## 5. 평가 및 개선

-   Accuracy: best_questions에 포함된 정상 예측 수 / 전체 사례 수. 실패는 오답.
-   Average IG: 균등 후보 확률과 결정론적 slot 응답 가정에서 선택 질문의 IG 평균. STOP은 0. 실패는 IG 미정의로 별도 집계하고 정상 예측 분모를 보고한다.
-   UQR: unnecessary_questions 선택 또는 명확한 사례에서 질문한 수 / 전체 사례 수. 실패 수를 별도로 보고하여 낮은 UQR을 성공으로 오인하지 않는다.
-   IG = H(I) - E\[H(I\|answer)\]. 균등 후보와 결정론적 응답에서는 slot 값 분포의 entropy와 동일하다. IG 동점은 질문 ID 순서로 해결하는 기본 정책을 사용한다. 후보가 하나이거나 유효 질문이 없거나 모든 IG가 0이면 기본 STOP 정책을 적용한다. 누락 slot은 검증 오류로 처리한다.
-   개발 데이터에서 Baseline 실패 분석 후 Action Item을 결정한다. IG가 실제 문제에 적합한지 확인하고 필요 시 개발 데이터에서만 추가 개선한다. 개선이 없으면 그대로 보고한다.
-   최종 테스트 전에 코드와 설정을 확정한다. 테스트 결과를 보고 재조정하지 않는다. Average IG는 직접 최적화 지표이므로 독립적인 성능 근거가 아니다. 수동 후보 제공, AI 초안 기반 데이터(사람 검수), 균등 확률, 작은 테스트 규모 및 single-turn 제한을 명시한다.

## 6. 협업 및 산출물

  단계           전달      산출물
  -------------- --------- -----------------------------------------
  준비           A → B,C   data/sample.json
  준비           C → A,B   information_gain.py
  초기 실험      A → B     development_20.json, evaluate.py
  초기 분석      B → A,C   results/development/baseline/
  개선           A → C     초기 평가 및 오류 분석
  최종 준비      C → B     improved_agent.py, ACTION_ITEMS.md
  코드 확정 후   A → B     test_30.json
  최종 분석      B → A,C   results/test/
  발표           A,B → C   RESULT_ANALYSIS.md, 그래프, GitHub 링크

A는 데이터·평가·분석, B는 Baseline·실행기·실험·GitHub, C는 IG·개선·발표 통합을 소유한다. 공통 체크포인트는 초기 실험 준비, Action Item 확정, 최종 테스트 전 코드 확정이다. 공개 대상은 승인된 데이터 50개, 코드, README, 실제 결과이며 비밀정보는 제외한다. 발표는 10장으로 구성한다.
