# 담당자 A --- Dataset & Evaluation

## 시작 지시

기존 보안 규칙과 PROJECT_SPEC.md를 읽고 담당자 A의 업무만 수행하라. 아래 단계별 계획을 제시하고 승인 후 한 단계씩 실행하라. 다른 담당자의 파일이 필요한 경우 대기하고, 완료 시 산출물과 검증 결과를 보고하라.

## A-1. 데이터 작성 준비

공통 JSON 계약에 맞는 data/dataset_template.json과 형식 검증용 data/sample.json 3개를 준비하라. 예시는 평가 데이터에 포함하지 않는다. B/C에 예시를 전달한다. 평가 50개는 AI가 초안(data/evaluation_50_draft.json)을 작성하고, A가 전수 검수·수정하여 data/evaluation_50.json으로 확정한다. AI 초안 사용 사실을 README와 발표에 명시한다. 유형별 할당, 후보 의도 및 질문 작성 기준, 복수 정답과 STOP 기준을 안내하라.

## A-2. 데이터 검증 및 분리

입력: A가 검수·확정한 data/evaluation_50.json. validate_dataset.py와 split_dataset.py를 작성하라. 필수 필드, ID 중복, 유형별 수, 정답 ID 유효성, 정답과 불필요 질문의 중복, 후보 중 실제 의도 포함 여부, slot 누락, 후보 중복을 검사하라. 오류는 ID와 원인을 보고하고 원본은 수정하지 않는다. seed 42로 유형별 비율을 유지하여 development_20.json과 test_30.json을 생성하고 분리 ID 및 분포를 기록하라. 검증 보고서는 data/validation_report.txt에 저장한다. 개발 데이터만 B/C에 전달하고 테스트는 코드 확정까지 보관한다.

## A-3. 평가 모듈 구현

입력: PROJECT_SPEC.md, sample.json, C의 information_gain.py. 공통 evaluate.py를 구현하라. Accuracy, Average IG, UQR을 명세대로 계산하고 전체·유형별·사례별 결과 및 실패 건수를 출력하라. 누락 예측은 실패로 처리하고 중복/미등록 ID는 오류로 보고한다. 정답, STOP, 복수 정답, API 실패를 포함한 예시로 단위 테스트하라. 산출물: evaluate.py, metrics_summary.csv, metrics_by_type.csv, case_level_results.csv. B에 평가 코드와 개발 데이터를 전달한다.

## A-4. 초기 결과 평가

입력: B의 개발 Baseline 예측 및 설정. 실제 결과를 평가하고 오류 사례를 정리한다. 오류 유형은 낮은 정보 가치, 중복 질문, 불필요 질문, 잘못된 우선순위, 유효하지 않은 응답, 기타로 구분한다. 중복 분류 시 주 오류 기준을 명시한다. C에 초기 평가 결과와 오류 목록을 전달한다. 팀의 Action Item 결정에 참여한다.

## A-5. 최종 평가 및 분석

B/C의 코드·설정 확정 확인 후 test_30.json을 B에 전달한다. B의 최종 예측을 공통 평가 코드로 검증한다. 전체 및 유형별 지표, 정확도 차이(%p), 개선/악화 사례 수, Both Correct / Improved Only Correct / Baseline Only Correct / Both Incorrect를 정리한다. 테스트 결과로 모델을 수정하지 않는다.

## A-6. 표·그래프 및 발표 자료

실제 결과만 사용해 results/figures/에 정확도, 유형별 정확도, UQR 그래프를 PNG로 저장한다. results/final_summary.csv, results/qualitative_analysis.csv, RESULT_ANALYSIS.md를 작성한다. 성공·실패 대표 사례 각각 2\~3개(가능한 범위), 제한점을 포함한다. 발표 1\~4장(배경, Task, 데이터, 평가 지표) 내용을 작성하고 C에게 전달한다. 공개용 데이터는 민감정보를 검사한 뒤 B에 전달한다.
