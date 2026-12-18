# Text-to-SQL: RAG vs 파인튜닝 비교 연구

## 결론

- **Spider dev에서는 파인튜닝의 효과가 가장 컸습니다.** QLoRA 파인튜닝은 실행 정확도를 1,034문항 중 31문항 올렸고(p=0.014), RAG의 값 주입은 7문항으로 유의하지 않았습니다(p=0.40).
- **그 이득은 다른 분포로 옮겨가지 않았습니다.** 같은 어댑터를 train_others 1,095문항에 적용하면 실행 정확도는 1문항 차이(p=1.0)였습니다. 다만 이 평가셋은 DB가 비어 있어 실행 채점의 변별력이 약합니다.
- **예제 검색은 Exact Match만 올렸습니다.** dev에서 Exact Match는 122문항 늘었지만 실행 정확도는 2문항 줄었습니다. train과 dev의 DB가 분리된 조건의 결과입니다.

## 비교표 (Spider dev, n=1,034)

| 조건 | Test-Suite Accuracy | Exact Match |
|---|---|---|
| 클라우드 API (Gemini 3.6 Flash, 상한 참고) | 83.1% | 80.5% |
| 로컬 베이스 (Qwen2.5-Coder-7B) | 72.7% | 56.5% |
| + RAG (few-shot + 값 주입) | 73.8% | 69.0% |
| + QLoRA 파인튜닝 | 75.7% | 76.3% |
| + QLoRA 파인튜닝 + 값 주입 (값 매처 v2) | 76.7% | 76.3% |

전체 조건과 분석은 [RESULTS.md](RESULTS.md), 프로젝트 배경/목적/진행 순서는 [project-text2sql-brief.md](project-text2sql-brief.md) 참고.

## 개발 환경

```bash
uv sync
```

## 프로젝트 구조

```
src/rag_text2sql/
  data/       # 데이터셋 로드 (WikiSQL, Spider)
  eval/       # 평가 스크립트 (test-suite accuracy, exact match)
  models/     # 로컬/클라우드 모델 서빙 클라이언트
  rag/        # 스키마/예제 검색 (RAG)
  finetune/   # LoRA/QLoRA 파인튜닝
  api/        # FastAPI 엔드포인트
scripts/      # 실행 스크립트 (평가 파이프라인 등)
data/         # 데이터셋 저장 위치 (git 추적 제외)
third_party/  # 외부 평가 코드 vendoring (taoyds/test-suite-sql-eval, Apache-2.0)
tests/
```
