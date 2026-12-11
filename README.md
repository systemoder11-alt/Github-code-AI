# Gcodea

Gcodea는 외부 AI API 키에 의존하지 않고 자체 모델을 연구·학습하는 프로젝트입니다.

## 현재 구현
- 문자 단위 tokenizer
- PyTorch 기반 causal Transformer
- 학습 CLI와 체크포인트 저장
- 프롬프트 기반 텍스트 생성 CLI
- 검색어로 GitHub 공개 저장소 검색
- 선택한 저장소의 파일 트리와 제한된 텍스트 소스를 컨텍스트 보고서로 수집

## 빠른 시작
Python 3.11 이상을 권장합니다.

```bash
python -m pip install -r requirements.txt
python -m gcodea.train
python -m gcodea.generate --prompt "def add(a, b):" --tokens 120
```

## GitHub 프로젝트 검색 및 분석 컨텍스트
검색어로 프로젝트를 찾고 결과 번호를 골라 파일 구조와 일부 텍스트 소스를 모읍니다.

```bash
python -m gcodea.github_search
python -m gcodea.github_search --query "discord bot python"
python -m gcodea.github_search --query "python chatbot" --select 2 --output chatbot_context.txt
```

GitHub 공개 API를 사용하며 외부 AI API 키는 필요하지 않습니다. 익명 검색은 GitHub의 요청 제한을 받습니다. 공개 저장소만 대상으로 하며, 기본적으로 README와 최대 7개의 코드/텍스트 파일을 가져옵니다. 파일 크기와 전체 컨텍스트에도 제한을 둡니다. 저장소 코드는 실행하지 않습니다.

이 기능은 소스 컨텍스트를 모으는 탐색기이지, 그 자체로 모델이 내용을 이해하거나 학습하는 기능은 아닙니다. 현재 작은 모델은 대규모 코드베이스를 안정적으로 분석할 수준이 아닙니다.

## 데이터와 한계
학습 데이터는 UTF-8 `data/train.txt`에 넣습니다. 품질은 데이터 양과 품질, 모델 크기, 학습 시간에 좌우됩니다. 샘플 코퍼스는 실행 확인용이며 유용한 코딩 AI를 학습시키기에는 부족합니다. 데이터의 라이선스를 확인하고 별도 평가가 필요합니다.
