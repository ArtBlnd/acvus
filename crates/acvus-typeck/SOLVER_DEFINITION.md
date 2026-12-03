# solver: 정의와 논증

이 문서는 solver의 말로만 쓴다. solver는 `∀M: TypeModel`로 쓰이고, 몫을 불투명한 것으로 다룬다. 타입, 참조, 이름, 제네릭은 모델의 말이고 11절에만 나온다. 모델 쪽은 `MODEL_DEFINITION.md`다.

`†`가 붙은 줄은 대화에서 유도했고 확인받기 전인 줄이다.

## 1. 대상

- **변수**: 그래프의 정점.
- **몫**: 변수가 정해졌을 때 갖는 것. 모델의 타입 `Quotient`의 원소다.
- **도메인**: 변수의 위쪽에 모인 것. 모델의 타입 `Domain`의 원소다.
- **선**: 두 변수 사이의 관계. bound, apply, expect, part 넷이다.
- **정해졌다**: 몫이 있다.

## 2. 공리와 가정

- A1. 변수 사이의 관계는 넷이다: 같다, 아래다, 그 안의 것이다, 한 방향으로 간다.
- A2. part는 몫이 정해질 때 있게 되는 변수다.
- A3. part의 사슬은 유한하다.
- H1. 선들은 서로 독립이다.
- H2. 한 phase의 선은 그 phase가 시작할 때 전부 있다.

## 3. 선의 정의

`l`이 아래, `u`가 위다. 선은 "누가 누구를 기다리는가"로 정의된다.

| 선 | 기다림 |
|---|---|
| `bound(l, u)` | `u`는 `l`을 기다린다. `l`에 하한이 없으면 `l`도 `u`를 기다린다. |
| `apply(l, u)` | `u`는 `l`을 기다린다. |
| `expect(l, u)` | `l`은 `u`를 기다린다. |
| `part(v, p)` | `p`는 `v`를 기다린다. |

"같다"는 양쪽 bound다.

## 4. 논증 A: 순서

1. bound는 apply와 expect를 합친 것이다. (3절의 표)
2. 서로 기다리는 변수들은 bound에서만 생긴다. 그 변수들이 **무리**다. (1)
3. apply, expect, part는 기다림이 한쪽이다. 그러므로 source가 target보다 먼저 끝난다.
4. 그 순서는 추이적이고 단조적이다. 그 순서 위의 위치가 **phase**다. (3)
5. bound는 phase 안에 있고, apply, expect, part는 phase를 잇는다. (2, 4)
6. apply, expect, part로 된 순환 위의 변수는 끝나는 때가 없다. solver는 그 변수들을 순환으로 판정한다. (3, A3)

## 5. 논증 B: 건너가는 것

1. 정해졌다는 것은 몫이 있다는 것이다. (정의)
2. 있는 몫은 그대로다.
3. 다른 변수 쪽에 놓이는 것은 그 몫의 사본이다. 그러므로 source의 몫은 그대로이고, source와 target은 서로 다른 변수로 남는다. (2)
4. 그러므로 선의 평가는 "source의 몫의 사본으로 target 쪽에 놓을 것을 만든다" 하나다. (3)
5. `apply(l, u)`는 `l`의 몫에서 `u`의 **아래쪽**에 놓을 몫을 만든다.
6. `expect(l, u)`는 `u`의 몫에서 `l`의 **위쪽**에 놓을 도메인을 만든다.
7. `bound(l, u)`는 둘을 다 한다. 올라가는 쪽은 몫 그대로다. 내려가는 쪽은 그 몫 하나를 가리키는 도메인이다.†
8. 한 변수의 아래쪽에 모인 몫들은 join되고, 위쪽에 모인 도메인들은 meet된다.
9. `decide`는 아래쪽에 모인 것과 위쪽에 모인 것을 함께 받아 그 변수의 몫을 정한다. 둘을 함께 보는 자리는 여기 하나다.

## 6. 논증 C: 다음 phase

1. part는 몫이 정해질 때 있게 된다. (A2)
2. 그러므로 part에 걸리는 선은 전부 그 몫이 정해지는 때나 그 뒤에 그려진다. (1)
3. 어떤 선이 그려질지는 그 몫이 정한다. 몫을 읽는 것은 모델이다.
4. 그러므로 그 선은 모델이 그린다. (2, 3)
5. 모델이 몫을 손에 쥐는 때는 join, meet, `apply`, `expect`, `decide`가 불릴 때다. 그러므로 그리는 손은 그 다섯에 주어진다. (4)
6. 그릴 수 있는 것은 변수와 3절의 선이다. (A1)
7. 그리기는 시작하기 전인 phase에 닿는다. (H2)
8. 그러므로 phase 하나는 독립된 풀이 하나이고, phase에서 phase로 가는 것은 "새 변수와 그 선"이다. (H1, 7)

## 7. 논증 D: 존재성

1. 무리는 bound를 따라 위로 올라간다.
2. 그래프는 유한하다. 그러므로 올라가는 사슬에는 끝이 있다.
3. 위는 아래를 전부 가진 뒤에 정해진다.
4. 그러므로 끝에서 무리 전체를 한 번에 한 몫으로 정하는 것은 3과 같은 규칙이고, 추이적이고 단조적이다. (1, 3)
5. `fallback`은 끝에서 반드시 몫을 준다.
6. 그러므로 풀이가 끝나면 모든 변수에 몫이 있다. (2, 5)
7. 그러므로 모든 apply와 expect는 평가된다. (6, 논증 B의 4)

## 8. solver가 하는 일

- S1. 서로 아래인 변수들을 한 변수로 만든다.
- S2. part인 변수는, 그것을 part로 가진 모든 변수의 줄(위아래의 bound 전부)이 정해진 뒤에 푼다.
- S3. 무리를 가장 낮은 변수에서 시작한다. 무리 안 모든 변수의 하한이 정해졌거나 무리 안에 있을 때 `decide`를 묻는다.
- S4. `Decide(q)`이면 무리를 한 변수로 만들고 몫을 `q`로 둔다. `Next`이면 위의 정해지기 전인 변수 전부를 무리에 넣고 다시 묻는다.
- S5. 위에 정해지기 전인 변수가 없는 무리가 `Next`이면 `fallback`의 몫을 둔다.
- S6. 변수가 정해지면 그 변수에서 나가는 apply와 expect를 평가해 target 쪽에 놓는다.
- S7. 변수가 정해지면 `parts`가 내는 변수들을 그 변수의 part로 둔다.
- S8. 풀 것이 남았는데 풀 수 있는 것이 없으면 `solve`는 남은 변수들을 낸다. 순환 위의 변수와 그것을 기다리는 변수다. (논증 A의 6)
- S9. 정해진 변수에 놓이는 그리기는 패닉이다: 정해진 변수에 `below`와 `above`, 위가 정해진 `apply`, 아래가 정해진 `expect`, 양쪽이 정해진 `bound`. 한쪽만 정해진 `bound`는 정해지기 전인 쪽에만 놓는다. (I1, I4)

## 9. 계약

```rust
pub trait TypeModel: Sized {
    /// 변수의 아래쪽에 모이는 것, 그리고 정해진 변수가 갖는 것.
    type Quotient: SemiLatticeJoin<Self> + Clone;
    /// 변수의 위쪽에 모이는 것.
    type Domain: SemiLatticeMeet<Self> + Clone;
    /// apply 선에 붙는 것.
    type Mapping;
    /// expect 선에 붙는 것.
    type Demand;
    /// 풀이 동안 읽히는 것.
    type Context;

    /// 아래의 몫에서 위의 아래쪽에 놓을 몫을 만든다.
    fn apply<D>(mapping: &Self::Mapping, lower: &Self::Quotient, draw: &mut D, context: &Self::Context)
        -> Self::Quotient
    where
        D: Draw<Self>;

    /// 위의 몫에서 아래의 위쪽에 놓을 도메인을 만든다.
    fn expect<D>(demand: &Self::Demand, upper: &Self::Quotient, draw: &mut D, context: &Self::Context)
        -> Self::Domain
    where
        D: Draw<Self>;

    /// bound의 내려가는 쪽: 이 몫 하나를 가리키는 도메인. †
    fn within(upper: &Self::Quotient, context: &Self::Context) -> Self::Domain;

    /// 올라가는 무리가 여기서 정해지는가.
    fn decide<D>(joined: &Joined<Self>, draw: &mut D, context: &Self::Context) -> Step<Self::Quotient>
    where
        D: Draw<Self>;

    /// 사슬의 끝에서 무리의 몫.
    fn fallback<D>(joined: &Joined<Self>, draw: &mut D, context: &Self::Context) -> Self::Quotient
    where
        D: Draw<Self>;

    /// 이 몫의 part인 변수들.
    fn parts(quotient: &Self::Quotient) -> impl Iterator<Item = ClassId>;
}

/// 한 변수(무리)에 모인 것.
pub struct Joined<M: TypeModel> {
    /// 아래쪽에 모인 몫들의 join.
    pub below: Option<M::Quotient>,
    /// 위쪽에 모인 도메인들의 meet.
    pub above: Option<M::Domain>,
}

pub enum Step<Q> {
    Next,
    Decide(Q),
}

pub trait SemiLatticeJoin<M: TypeModel> {
    fn join<D>(self, other: &Self, draw: &mut D, context: &M::Context) -> Self
    where
        D: Draw<M>;
}

pub trait SemiLatticeMeet<M: TypeModel> {
    fn meet<D>(self, other: &Self, draw: &mut D, context: &M::Context) -> Self
    where
        D: Draw<M>;
}

/// 그리는 손. AST도 모델도 이것으로 그린다.
pub trait Draw<M: TypeModel> {
    /// 새 변수.
    fn variable(&mut self) -> ClassId;
    /// 변수의 아래쪽에 몫을 놓는다.
    fn below(&mut self, variable: ClassId, quotient: M::Quotient);
    /// 변수의 위쪽에 도메인을 놓는다.
    fn above(&mut self, variable: ClassId, domain: M::Domain);
    fn bound(&mut self, lower: ClassId, upper: ClassId);
    fn apply(&mut self, mapping: M::Mapping, lower: ClassId, upper: ClassId);
    fn expect(&mut self, demand: M::Demand, lower: ClassId, upper: ClassId);

    /// 주어진 변수들이 전부 그 아래인 변수. 하나뿐이면 그 변수다.
    /// `variable`과 `bound`로 된 기본 메서드다.
    fn join_of<I>(&mut self, lowers: I) -> ClassId
    where
        I: IntoIterator<Item = ClassId>;
}
```

## 10. 모델이 지키는 법칙

- M1. join과 meet은 교환, 결합, 멱등이다. 새로 그린 변수의 이름을 빼고 본다.
- M2. `apply`, `expect`, `within`, `decide`, `fallback`, `parts`는 받은 것만의 함수다.
- M3. `fallback`은 모든 `joined`에 몫을 준다.
- M4. 사본은 원본과 같은 몫이다 (`Clone`).
- M5. 모델이 그리는 사슬은 유한하다. (A3을 solver가 판정하는 것은 이미 있는 그래프의 순환이다.)

## 11. 모델의 일

타입, 참조, 이름, 제네릭, 호출이 9절의 함수들 안에서 어떻게 정해지는지는 `MODEL_DEFINITION.md`에 있다. 그 위의 시그니처는 `src/system.rs`의 `TypeSystem`이다.
