## Day 3 - 2026-11-30

### 오늘 직접 구현한 것

- `SGD.update()`: params의 모든 key를 순회하면서 학습률과 gradient를 곱한 값을 기존 파라미터에서 빼도록 구현했다. Affine 계층과 params가 동일한 배열 객체를 공유하므로 `-=` 연산자를 사용해 제자리 갱신했다.
- `train()`: 미니배치마다 Forward → Loss → Backward → Update가 순서대로 실행되도록 구현했다. Day 1, 2에서 구현한 함수들을 연결해 전체 학습 과정이 반복되도록 했다.

### 오늘 확인한 shape와 수식

**1. SGD의 파라미터 갱신**

`W ← W - lr × dW`

`b ← b - lr × db`

gradient는 손실이 증가하는 방향을 나타내므로 손실을 줄이기 위해 반대 방향으로 파라미터를 갱신한다.

현재 가중치가 3이고 학습률이 0.1일 때,

- gradient가 8이면: 3 - 0.1 × 8 = 2.2
- gradient가 -8이면: 3 - 0.1 × (-8) = 3.8

가중치 자체의 부호를 바꾸는 것이 아니라, 가중치의 변화량을 gradient와 반대 부호로 만드는 것이다.

**2. 파라미터와 gradient의 shape**

| 파라미터 | 파라미터 shape | Gradient shape |
|---|---|---|
| W1 | (784, 128) | (784, 128) |
| b1 | (128,) | (128,) |
| W2 | (128, 10) | (128, 10) |
| b2 | (10,) | (10,) |

파라미터와 이에 대응하는 gradient의 shape가 같아야 원소별 갱신이 가능하다.

**3. 미니배치 학습 흐름**

| 단계 | 호출 함수 | 입력 | 결과 |
|---|---|---|---|
| Forward | model.forward() | x_batch (B, 784) | logits (B, 10) |
| Loss | criterion.forward() | logits, y_batch (B,) | loss (스칼라) |
| Backward | criterion.backward() | forward에서 저장한 확률과 정답 | dlogits (B, 10) |
| Backward | model.backward() | dlogits (B, 10) | model.grads |
| Update | optimizer.update() | model.params, model.grads | 파라미터 갱신 |

**반드시 성립해야 하는 조건**

- 파라미터와 gradient의 key 및 shape가 일치해야 한다.
- 파라미터 갱신 전후에 배열 객체가 유지되어야 한다.
- Backward는 해당 미니배치의 Forward와 Loss 계산 이후에 실행되어야 한다.
- 각 미니배치에서 계산한 gradient를 이용해 파라미터를 갱신해야 한다.

### 막힌 지점과 해결 과정

**1. SGD에서 제자리 갱신이 필요한 이유**

- 증상: 기존 배열을 유지하면서 값을 변경해야 한다는 설명이 잘 이해되지 않았다.
- 내가 세운 가설: ReLU와 SoftmaxWithLoss에서 사용했던 것처럼 배열의 복사본을 만들어 수정해야 한다고 생각했다.
- 시도 1: 새로운 배열을 만들어 대입하는 방식과 기존 배열을 직접 수정하는 방식의 차이를 확인했다.
- 시도 2: model.params와 Affine의 self.W가 동일한 배열 객체를 참조하는 구조를 확인했다.
- 해결: 복사본을 생성하거나 새로운 배열을 대입하면 Affine 계층이 기존 배열을 계속 참조할 수 있다. 따라서 `-=` 연산자를 사용해 기존 배열의 내용을 직접 변경하도록 구현했다.

**2. Gradient의 반대 방향으로 갱신하는 이유**

- 증상: SGD에서 gradient를 더하지 않고 빼는 이유가 명확하게 이해되지 않았다.
- 내가 세운 가설: gradient의 부호를 반대로 바꾸는 것과 관련이 있다고 생각했다.
- 시도 1: 손실 함수의 그래프에서 기울기가 양수인 구간과 음수인 구간을 비교했다.
- 시도 2: 동일한 가중치와 학습률에서 gradient의 부호를 바꿔 갱신되는 값을 계산했다.
- 해결: gradient가 양수이면 파라미터를 감소시키고, 음수이면 증가시키는 방식으로 현재 위치에서 손실이 감소하는 방향을 선택한다는 것을 확인했다. Momentum이나 Adam은 이전 gradient 정보도 사용하므로 현재 gradient의 정확한 반대 방향으로만 이동하는 것은 아니라는 점도 확인했다.

**3. 전체 학습 루프에서 각 함수의 연결**

- 증상: train()에서 model, criterion, optimizer를 어떤 순서로 호출하고 반환값을 어떻게 전달해야 할지 감이 오지 않았다.
- 내가 세운 가설: 이전에 구현한 Affine, ReLU 등의 함수를 직접 호출해야 하는지 확인할 필요가 있다고 생각했다.
- 시도 1: model.forward()와 model.backward()가 내부적으로 각 계층의 함수를 호출하는 구조를 확인했다.
- 시도 2: 각 함수의 인자와 반환값을 정리하고, criterion.backward()의 반환값이 model.backward()로 전달되는 흐름을 확인했다.
- 해결: Forward에서 logits를 구하고, criterion에서 loss와 출력층 gradient를 계산한 뒤 model.backward()로 각 파라미터의 gradient를 계산했다. 마지막으로 optimizer에 model.params와 model.grads를 전달하도록 구현했다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
|---|---|---|
| 프로젝트 제공 코드 및 주석 | SGD의 제자리 갱신 조건 | `-=` 연산자를 사용해 구현 |
| AI | 배열 객체 공유와 제자리 갱신의 차이 | params와 Affine의 배열 참조 관계를 기준으로 구현 방식 확인 |
| AI | Gradient의 부호와 SGD 갱신 방향 | 양수·음수 gradient에 따른 가중치 변화 계산 비교 |
| AI | Forward, Loss, Backward, Update의 연결 관계 | 각 함수의 인자와 반환값을 확인한 뒤 train() 직접 구현 |
| 동료 PR #11 | Epoch, learning rate, batch size, hidden size에 따른 학습 결과 | PR에 기록된 실험 결과와 조건을 비교했으며, 별도의 재현 실험은 진행하지 않음 |

### 코드 없이 답할 질문 3개

**Q1. SGD에서 gradient의 반대 방향으로 파라미터를 갱신하는 이유는 무엇인가?**

Gradient는 현재 위치에서 손실이 가장 가파르게 증가하는 방향을 나타낸다. 따라서 손실을 최소화하기 위해 gradient의 반대 방향으로 파라미터를 이동시킨다. 학습률은 이때 이동하는 크기를 결정한다.

**Q2. SGD에서 새로운 배열을 생성하지 않고 제자리 갱신해야 하는 이유는 무엇인가?**

model.params와 Affine 계층은 동일한 가중치 배열 객체를 공유한다. 새로운 배열을 생성해 params에 대입하면 Affine은 기존 배열을 계속 참조할 수 있다. 기존 배열의 내용을 직접 변경해야 다음 순전파에서 갱신된 가중치가 사용된다.

**Q3. Forward → Loss → Backward → Update 순서로 학습해야 하는 이유는 무엇인가?**

Forward에서 현재 파라미터를 사용해 예측값을 계산하고, Loss에서 예측값과 정답의 차이를 계산한다. Backward에서는 해당 손실에 대한 각 파라미터의 gradient를 계산한다. Update에서는 이 gradient를 이용해 파라미터를 갱신한다. 다음 미니배치에서는 갱신된 파라미터로 동일한 과정을 반복한다.