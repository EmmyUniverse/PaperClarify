# 담당자 B --- Baseline & Experiment

## 시작 지시

기존 보안 규칙과 PROJECT_SPEC.md를 읽고 담당자 B의 업무만 수행하라. 각 단계의 계획과 필요한 파일을 설명하고 승인 후 실행하라. 단계 완료 후 파일, 테스트 결과, 오류 및 전달 사항을 보고하라. 다른 담당자의 산출물을 임의 생성하지 않는다.

## B-1. 실험 환경 구축

공통 명세와 A의 sample.json을 확인하라. Python 환경, requirements.txt, llm_client.py, 환경변수 기반 API 인증을 준비한다. 사용 가능한 LLM 모델을 사용자와 확인하고 외부 API 호출 전 전송 범위 및 예상 비용을 보고한다. 비밀정보를 로그에 남기지 않는다. 기존 환경 재설치나 변경은 승인 없이 금지한다.

## B-2. Baseline 및 공통 실행기 구현

baseline.py와 prompts/baseline_prompt.txt를 작성한다. LLM에 query, candidate_intents, candidate_questions만 제공하고 가장 유용한 첫 질문 ID 또는 STOP만 반환하도록 한다. 낮은 temperature(지원 시)를 사용하고 모델·설정을 기록한다. 유효하지 않은 ID 및 API 오류를 기록하며 제한된 재시도 정책을 사전에 정의한다. run_experiment.py는 공통 CLI와 CSV 계약을 준수하고 baseline/improved를 선택 가능하게 한다. Improved 파일이 없으면 명확한 오류를 출력한다. sample.json으로 정상/STOP/실패 경로를 테스트한다. 정답 정보가 API에 전달되지 않는지 확인한다.

## B-3. 초기 Baseline 실험

필수 입력: A의 development_20.json, evaluate.py, C의 information_gain.py. 개발 20개에서 Baseline을 실행하고 공통 평가 모듈로 평가한다. results/development/baseline/에 predictions.csv, metrics_summary.csv, metrics_by_type.csv, case_level_results.csv, experiment_config.json을 저장한다. 오류 사례를 A/C에 전달한다. 초기 Baseline 설정을 보존하고 임의로 변경하지 않는다. 테스트 데이터는 사용하지 않는다.

## B-4. 최종 비교 실험

필수 입력: C의 improved_agent.py, information_gain.py, ACTION_ITEMS.md, A의 평가 코드. 개발 예시로 인터페이스 통합 테스트를 수행하고 두 모델의 코드 및 설정을 팀과 확정한다. 확정 후 A로부터 test_30.json을 받는다. 동일한 30개 사례와 후보로 Baseline 및 Improved를 실행한다. results/test/baseline/ 및 results/test/improved/에 각각 예측, 평가 결과, 설정을 저장한다. 실행 실패를 숨기지 않는다. 테스트 결과 확인 후 코드나 프롬프트를 재조정하지 않는다.

## B-5. 실험 결과 정리

results/test/model_comparison.csv, comparison_by_type.csv, case_level_comparison.csv를 생성한다. 사례별 Both Correct / Improved Only Correct / Baseline Only Correct / Both Incorrect 분류를 포함한다. A/C에 원본 예측과 평가 결과 및 설정을 전달한다. 발표 5\~7장(Baseline, 초기 결과, 실패 분석)을 실제 결과로 작성한다.

## B-6. GitHub 공개 준비

A/C의 최종 산출물을 받은 후 README.md, requirements.txt, .gitignore를 정리한다. README에 목적, 데이터, 방법, 설치, 실행 명령, 실제 결과, Action Item, 제한점, 팀 기여를 포함한다. API 키, .env, 개인정보, 내부 경로, 민감한 로그 및 Git 이력을 검사한다. 데이터 50개와 코드 재현 가능성을 점검한다. 공개 파일 목록과 검사 결과를 보고하고 명시적 승인 후에만 GitHub 공개를 진행한다. 실제 공개 링크를 C에 전달한다. 공개 권한이나 도구가 없으면 사용자에게 필요한 명령과 절차를 안내한다.
