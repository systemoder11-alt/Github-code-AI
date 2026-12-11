# Gcodea

Gcodea는 외부 AI API 키에 의존하지 않고 자체 모델을 연구·학습하는 프로젝트입니다.

## 현재 구현

- 문자 단위 tokenizer
- PyTorch 기반 causal Transformer
- 학습 CLI와 체크포인트 저장
- 프롬프트 기반 텍스트 생성 CLI
- 샘플 코퍼스 및 기본 의존성

## 빠른 시작

Python 3.11 이상을 권장합니다.

```bash
python -m pip install -r requirements.txt
python -m gcodea.train
python -m gcodea.generate --prompt "def add(a, b):" --tokens 120
```

학습 데이터는 UTF-8 `data/train.txt`에 넣습니다. 생성 결과의 품질은 데이터 양과 품질, 모델 크기, 학습 시간에 크게 좌우됩니다.

## 중요한 한계

`data/train.txt`는 실행 확인용으로 매우 작습니다. 이것만으로 유용한 코딩 AI가 학습되지는 않습니다. 실제 코딩 모델을 만들려면 라이선스를 확인한 충분한 코드·문서 데이터, 평가 테스트, 더 큰 모델과 연산 자원이 필요합니다. 현재 구현은 연구용 초기 언어 모델이며 완성된 코딩 에이전트가 아닙니다.
