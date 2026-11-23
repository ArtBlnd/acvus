# 타입 시스템의 정의 (초안)

정의는 모델(`src/`)이다. 이 문서는 모델에 넣을 결정 가운데 도메인의 것만 뽑아 적은 것이고, 세션이 바뀌어도 그 결정을 잇기 위한 기록이다. 정의는 아직 완성되지 않았다.

- **[정해짐]** 은 받은 답이다. 끝의 괄호는 그 답이 있는 `ANSWERS.md`의 절이다.
- **[미정]** 은 아직 정하지 않은 것이다. 질문으로 두고, 논의에서 나온 안은 "논의된 안"으로만 적는다.
- **[보류]** 는 정했지만 모델에는 당장 구현하지 않기로 한 것이다. 모델이 그 대신 무엇을 하는지와, 그래서 정의와 달라지는 프로그램을 함께 적는다.
- **근거** 는 그 문장이 다른 문장에서 따라 나올 때, 전제가 되는 문장이다.

`docs/transparency-constraint-type-system.md`는 정의가 아니라 목표를 적어 둔 것이다. 어긋나면 이 문서와 `ANSWERS.md`가 우선한다.

## 1. 용어

한 가지에 한 낱말만 쓴다.

| 용어 | 뜻 |
|---|---|
| 타입 | head 하나와, head의 key마다 있는 part로 이루어진 유한한 것. |
| head | 타입에서 part를 뺀 것. 타입을 트리로 보면 그 root다. 생성자와 나머지로 나뉜다. |
| 생성자 | head에서 join이 바꾸지 못하는 부분. reference, `Vec`, object, `u8`. |
| head의 나머지 | head에서 join이 합치는 부분. reference가 `&mut`인가 `&`인가, object의 field, enum의 variant. |
| part | head의 key 하나에 있는 타입. `&T`의 part는 `T`다. `Option<T>`의 part는 `T`이고 그 key는 `Some`의 payload다. variant는 key이고 노드가 아니다. |
| 깊이 | 타입을 트리로 볼 때의 높이. |
| 노드 | type variable 하나. head가 정해질 대상이다. 식마다, part마다, hole마다 하나씩 있다. store의 class다. |
| hole | head가 적히지 않은 노드. 선언에 적힌 `T`이고, 호출마다 새로 만들어진다. |
| lower bound | "A는 B의 lower bound다"는 A인 값이 B인 값으로 쓰인다는 관계다. 받은 말로는 join 관계다. |
| upper bound | A를 lower bound로 갖는 노드, 또는 A가 넘겨지는 parameter. A에게 요구되는 타입이다. |
| join | 두 head의 최소 상계. 생성자가 같을 때만 있다. |
| parametric | 생성자가 part에 대해 parametric하다는 것은, part의 타입에 따라 갈리는 정의가 없다는 것이다(parametricity). |
| transparent | 언어가 정의한 생성자. part에 대해 parametric하다. part끼리의 관계가 covariant인가 invariant인가는 생성자마다 정해져 있다(§4). 받은 말의 structural과 같다. |
| opaque | parametric하다는 보장이 없는 생성자. part의 타입에 따라 갈리는 정의(특수화된 impl, associated type)가 있을 수 있다. part에 대해 invariant다. Haskell의 nominal role에 해당한다. |
| domain | 노드가 될 수 있는 타입 전체의 집합. |
| 결정 | 노드의 head를 한 번 정하는 것. 정한 뒤에는 바뀌지 않는다. |
| 의존 | "N은 M에 의존한다"는 N을 정하려면 M이 먼저 정해져야 한다는 것이다. "M의 생성자에 의존한다"는 M의 생성자만 정해지면 된다는 것이다. |
| SCC | 그래프의 강연결 요소. 어느 그래프의 것인지는 쓸 때마다 적는다. |
| fixpoint | 지금 있는 노드와 관계에서 더 기록할 관계가 없는 상태. |
| 대입 가능하다 | 타입이 upper bound에 exact, coercion, conversion 가운데 하나로 넘겨질 수 있다는 것(assignable). 받은 말로는 "닿는다"다. 받은 말의 casting은 conversion과 같다. |
| 등급 | exact, coercion, conversion의 순서. exact가 가장 높다. 받은 말로는 "닿는 순서"다. |
| 대안을 고르는 노드 | 유한한 대안 가운데 하나가 다른 노드에 의존해 정해지는 노드. 정해진 대안이 관계를 기록한다. |
| 대응하는 노드 | parameter의 타입에서 key들의 열을 따라 이르는 노드에 대해, 인자의 타입에서 같은 열을 따라 이르는 노드. |
| scheme | lambda 본문의 타입을, 풀리지 않은 제약과 함께 일반화한 것(constrained type scheme). |
| instantiate | scheme의 instance를 호출하는 쪽에 만드는 것. |
| instance | instantiate가 만든 노드들. |
| closure | lambda의 텍스트와 그것이 capture한 노드의 묶음. |
| 일반화되는 노드 | lambda 본문의 노드 가운데 instance마다 새로 만들어지는 것(§9). |
| 완전히 결정된 | 노드가 결정되었고, 그 part도 모두 완전히 결정되었다는 것. |

## 2. 범위와 요구

- **[정해짐]** 이 타입 시스템은 한 질문에서 도출한 것이다: 타입 주석이 없으면서 에러 위치가 정확한 타입 시스템은 무엇이 되어야 하는가. (풀이)
- **[정해짐]** borrowck, initck, exhaustiveness는 범위 밖이다. 값에 어떤 field가 실제로 있는가, 그 타입의 값을 만들 수 있는가는 initck의 범위다. (reference, 풀이)
- **[정해짐]** reference는 "빌렸는데 공유하는가, 공유하지 않는가, 아니면 소유했는가"뿐이다. 포인터의 의미가 없다. (reference)
- **[정해짐]** 되돌리지 않는다. 되돌리면 종료의 문제가 된다. (풀이)
- **[정해짐]** 텍스트의 순서에 의존하지 않는다. `let x = parse_json(...); x.field` 뒤에 `x`의 타입을 알려 주는 문장이 오는 프로그램은 통과한다. (풀이)
- **[정해짐]** 탐색하지 않는다. 가능한 조합을 모두 구하는 것은 SAT이다. 대안을 가정해 그 결과를 따져 보고 되돌리는 일을 하지 않는다. 대안은 계산된 조건이 거짓일 때만 제거한다(§6.4). 해가 하나뿐인데도 거절되는 프로그램이 있어도 된다. (풀이)

## 3. 노드와 관계

- **[정해짐]** 모든 것은 노드와 세 관계로 환원된다. (풀이)
  1. 식, part, hole은 각각 노드다. hole은 head가 적히지 않은 노드일 뿐이라, hole이 있는 타입과 part가 있는 타입은 같은 꼴이다. parameter `&[U]`는 `&` 노드, slice 노드, `U` 노드 셋이다.
  2. 노드 사이의 관계는 셋이다: 다른 노드의 part다, 다른 노드의 lower bound다, 같은 노드다.

  `let r = if c { &mut x } else { &y };`에서 `r`, `&mut x`, `&y`, `x`, `y`는 서로 다른 노드다. `&mut x`는 head가 `&mut`이고 part가 `x`다. `&mut x`와 `&y`는 `r`의 lower bound다.
- **[정해짐]** 관계가 기록되는 때는 둘이다. 텍스트만으로 기록되는 것이 있고, 대안을 고르는 노드(§7)가 정해진 뒤에야 기록되는 것이 있다. (풀이)
- **[정해짐]** 타입은 유한하다. part가 없는 타입에서 끝나기 때문이다. (풀이)
- **[정해짐]** 받은 말 "구조는 순환할 수 있고 한 번에 정해진다"는 서로 의존하는 노드들을 SCC로 한 번에 정한다는 뜻이다(§6). 자기 part에 이르는 노드는 거절한다(§6.3). (풀이)

## 4. head의 join

- **[정해짐]** lower bound들의 head는 join으로 하나가 된다. coercion이 아니다. `&mut`과 `&`의 join은 `&`다. join이 없으면 type mismatch다. (풀이)
  - 근거(한 번에 결정된다): join은 두 head에 대해 하나이거나 없고, 어떤 순서로 합쳐도 같다. 고를 것이 없으므로 되돌릴 일이 없다.
- **[정해짐]** join은 생성자가 같을 때만 있다. 그래서 노드의 생성자는 lower bound 하나의 생성자가 정해지면 정해진다. head의 나머지는 lower bound가 모두 정해져야 정해진다. (함수)
  - 근거: 다른 lower bound의 생성자가 다르면 mismatch로 거절되므로, 거절되지 않는 한 생성자는 그 하나와 같다.
- **[정해짐]** A가 B의 lower bound이면, A의 part와 B의 같은 key의 part는 B의 head에 따라 lower bound 관계이거나 같은 노드다. transparent이고 covariant인 part는 lower bound 관계이고, 그 밖에는 같은 노드다(아래 표). (풀이)

  `if c { Some({x: 10u8}) } else { Some({x: 10u16, y: 10u8}) }`는 `Option`이 transparent라 두 payload가 결과의 payload의 lower bound이고, object가 transparent라 두 `x`가 그 `x`의 lower bound이며, `u8`과 `u16`은 생성자가 달라 mismatch다. `Vec<&mut A>`와 `Vec<&B>`는 `Vec`이 opaque라 mismatch다.
  - 근거(opaque면 같은 노드): `T`가 parametric하다는 보장이 없으면 `U = X`일 때의 impl이 따로 있을 수 있다. 그러면 `T<X>`와 `T<Y>` 사이에 말할 수 있는 관계는 `X`와 `Y`가 같은 타입일 때뿐이다. Rust에서 `T<X>`를 `T<Y>`로 transmute하는 것이 layout이 같아도 UB인 이유와 같다.
  - 근거(transparent면 lower bound 관계): object의 `x.t`는 `t`의 타입이 무엇이든 field 읽기이고, 언어가 정의한 것이라 다른 뜻을 가질 수 없다.
- **[정해짐]** `Option`, object, reference는 transparent다. extern 타입(`Vec`)과 struct는 opaque다. struct를 opaque로 두면 통과하는 프로그램의 집합이 부분집합이 될 뿐이다. (풀이)
- **[정해짐]** object의 join은 field를 합친다. (풀이)
- **[정해짐]** part끼리의 관계는 생성자마다 이렇다. (풀이)

  | 생성자 | part의 관계 |
  |---|---|
  | `&`, tuple, array, slice, `Option`, `Result`, `Error`, enum, object | lower bound 관계(covariant) |
  | `&mut`의 target | 같은 노드(invariant) |
  | `Fn`의 parameter와 결과 | 같은 노드(invariant) |
  | extern 타입, struct | 같은 노드(opaque) |

  - 근거(`&mut`): 쓸 수 있는 reference를 통해서는 더 큰 타입의 값이 들어올 수 있다. `let mut a = &mut s1; let mut b = &s2; let r = if c { &mut a } else { &mut b }; *r = &s3;`에서 target이 covariant면 `r`의 target은 `&S`이고, `a`의 타입은 `&mut S`인데 `&S`인 값이 들어간다.
  - 근거(`Fn`): `Fn(&mut T)`인 함수 값을 `Fn(&T)`가 요구되는 곳에 쓰면, 부르는 쪽은 `&`를 넘기는데 함수는 `&mut`을 기대한다. parameter는 covariant일 수 없다. 결과만 covariant로 둘 수도 있으나 단순한 쪽으로 둔다.
  - reference는 part의 관계가 생성자가 아니라 head의 나머지(`&mut`인가 `&`인가)에 달려 있다. part는 그것을 가진 노드의 결정에 의존하므로(§6.1) 순서의 문제는 없다.
- **[정해짐]** join에서 `!`는 가장 작은 원소다. `!`와 h의 join은 h다. §7.1의 "생성자를 갖는다"에서 `!`가 적힌 노드는 갖지 않는 것으로 친다. (풀이)

## 5. 노드 하나의 결정

- **[정해짐]** suffix 없는 literal은 lower bound가 아니라, Rust의 `{integer}`처럼 그 노드에 domain을 기록한다. 노드의 domain은 그 노드에 기록된 domain들의 교집합이고, 기록된 것이 없으면 모든 타입이다. 교집합이 비면 거절이다(empty domain). 정해지는 타입은 domain 안이어야 하고 fallback도 그렇다. (풀이)
- **[정해짐]** 노드는 순서가 있는 세 단계로 정해진다. 교집합이 아니다. 단계마다 결과는 셋 중 하나다: 하나로 정해질 수 있으면 정한다. 하나로 정해질 수 없으면 거절한다. 그 단계의 입력이 없으면 다음 단계로 간다. (풀이, coercion과 conversion)

  | 단계 | 입력 | 정한다 | 거절한다 | 다음 단계로 |
  |---|---|---|---|---|
  | 1 | lower bound의 head들 | join이 있고 domain 안이다 | join이 없거나 domain 밖이다 | lower bound가 없다 |
  | 2 | upper bound의 head들 가운데 domain 안인 것 | 하나다 | 하나가 아니다 | upper bound가 없다 |
  | 3 | domain | domain의 fallback(`i32`, `f64`). 기록된 domain이 없으면 `!` | fallback이 domain 밖이다 | |

  여기서 따라 나오는 것:
  - 1단계로 정해지는 노드는 upper bound에 의존하지 않는다.
  - fallback은 bound가 하나도 없을 때만 한다. bound가 둘 있어 하나로 정해지지 않는 노드는 fallback하지 않고 거절된다. (fallback)
- **[정해짐]** upper bound의 head들은 join되지 않고 같아야 한다(받은 말: LUB는 없다). `g(&mut u8)`과 `h(&u8)`에 넘겨지고 lower bound가 없는 노드는 거절이다. upper bound가 head가 적히지 않은 노드이면 그 노드와는 먼저 한 노드가 된다(§6.2). (풀이, coercion과 conversion)
- **[정해짐]** B가 A의 upper bound이면, B의 part와 A의 같은 key의 part는 §4의 표에 따라 upper bound 관계이거나 같은 노드다. `let a; g(&a);`에서 `g(&[u8])`이면 `a`는 `[u8]`이다. (풀이)
- **[정해짐]** 2단계로 정해진 노드에는 coercion과 conversion이 적용되지 않는다. upper bound로 conversion되는 타입을 찾아 그 노드의 타입으로 정하지 않는다. `let a; g(&a); h(&a);`에서 `g(&[u8])`, `h(&Vec<u8>)`이면 `as_slice`가 있어도 `a`는 거절이다. (coercion과 conversion)
- **[미정]** 무엇이 free인가. 예: 결정되지 않았고, lower bound가 없고, domain이 integer인 노드. (정의가 아직 없는 것)

## 6. 결정의 순서

### 6.1 의존

- **[정해짐]** "정해질 수 있다"는 지금 가진 bound로 하나가 나온다는 뜻이 아니다. 그 노드가 의존하는 노드가 모두 정해졌고, 그 bound로 하나가 나온다는 뜻이다. (풀이)
- **[정해짐]** 겉이 먼저 결정되고 안쪽이 결정된다. part는 그것을 가진 노드에 의존한다. (풀이)
  - 근거: part끼리 lower bound 관계인지 같은 노드인지는 그것을 가진 노드의 head에 달려 있다(§4).
- **[정해짐]** 서로 의존하는 노드들은 SCC를 이뤄 한 번에 결정한다. 경우는 둘이다: SCC가 노드 하나인 경우와 여럿인 경우. 여럿인 경우는 §6.2, §6.3, §6.4의 셋이고, 셋 다 결정되거나 거절된다. (풀이)
- **[정해짐]** 노드가 의존하는 것은 셋이다: 자기 lower bound인 노드. lower bound가 없으면 자기 upper bound인 노드. 자기에게 관계를 기록할 수 있는 대안을 고르는 노드. 예외를 두지 않는다. (풀이)
- **[미정]** SCC 안에서 fallback과 대안의 제거(§6.4)의 순서. fallback으로 정해진 것이 다시 대안을 제거하게 하는가?

### 6.2 lower bound 관계뿐인 SCC

- **[정해짐]** 의존의 SCC 안에 있는 관계가 lower bound 관계뿐이면 그 노드들을 한 노드로 합친다. 경우는 둘이다. (풀이)

  | 경우 | 예 | 합친 노드 |
  |---|---|---|
  | 서로의 lower bound다 | `acc = id(acc)`, `id<T>: T -> T`. parameter가 hole이라 `acc`가 hole의, hole이 결과의, 결과가 `acc`의 lower bound다 | `acc`의 다른 lower bound로 정해진다 |
  | lower bound가 없는 노드와 그 upper bound다 | `let x; let b = if c { x } else { 0u8 };` | lower bound가 `u8`이라 둘 다 `u8` |
  | | `let y; g(&y); let z = y;`, `g(&[u8])` | lower bound가 없고 upper bound가 `[u8]`이라 둘 다 `[u8]` |

  - 근거(첫째): 서로의 lower bound이면 같은 타입이다.
  - 근거(둘째): lower bound가 없는 X는 2단계로 정해지고, 2단계는 upper bound의 head를 그대로 갖는다(§5). B가 X의 upper bound이므로 X의 head와 B의 head는 같다.
  - 누가 먼저 정해지는가를 두지 않으므로, 위 두 프로그램에서 순서가 반대라는 문제가 없다.
- **[정해짐]** 합치면 part도 같은 노드가 된다. 합치지 않았다면 X의 part가 B의 part의 lower bound였을 프로그램 가운데 일부가 거절된다. (풀이)
- **[정해짐]** `let x; g(&x); let b = if c { x } else { make_vec() };`에서 `g(&[u8])`, `make_vec() -> Vec<u8>`이면 `x`와 `b`가 한 노드이고 lower bound가 `Vec<u8>`이라 `Vec<u8>`이며, `g(&x)`는 `as_slice`로 대입 가능해 통과한다. "upper bound의 head들은 같아야 한다"(§5)는 head가 적힌 upper bound끼리의 규칙이다. (풀이)
- **[미정]** 합치기와 §7.1의 "생성자를 갖는다"의 순서. §7.1은 lower bound 관계만 따라 정의하고 합치기는 거기에 넣지 않는다. `x`가 adjustment의 결과에 의존하므로 adjustment가 `x`의 SCC보다 먼저 정해진다고 보았으나 모델로 확인하지 않았다.

### 6.3 part 간선을 지나는 순환

이 절의 그래프는 "A는 B의 lower bound다"와 "P는 O의 part다"를 간선으로 한다.

- **[정해짐]** 이 그래프에서 part 간선을 지나는 순환 위에는 유한한 타입이 없다. `x = Some(x)`가 그렇다: `Some(x)`는 `x`의 lower bound이고, `x`는 그 payload의 lower bound이고, payload는 `Some(x)`의 part다. (풀이)
  - 근거: A가 B의 lower bound이면 깊이(A) ≤ 깊이(B)다(a ≤ a ⊔ b). P가 O의 part이면 깊이(P) < 깊이(O)다. 순환 위의 노드 N에 대해 깊이(N) < 깊이(N)이 되어 모순이다.
- **[정해짐]** 찾는 방법은 질의다. 순환 위의 노드를 실제로 합치지 않고, 이 그래프의 SCC 안에 part 간선이 있는가를 질의한다. "합쳐 보면 노드가 자기 part가 되는가"와 같은 질의다. 있으면 거절이고, 없으면 그 SCC는 §6.2의 경우다. (풀이)
  - 근거(합치지 않는다): 노드가 정해진 뒤에 생긴 관계가 순환을 만들 수 있고, 정해진 노드는 다른 노드와 합칠 수 없다.
- **[정해짐]** 질의는 fixpoint마다, 그 fixpoint의 결정보다 먼저 한다. 그러면 질의를 통과한 그래프에 규칙을 적용했는데 결정되지도 거절되지도 않는 노드가 있으면 버그다. (풀이)
  - 근거(먼저 한다): 순환이 있는 채로 결정을 이어 가면 part의 part가 끝없이 만들어져 종료하지 않는다.
  - 근거(매번 한다): `y = x; if let Some(p) = x {..} if let Some(q) = y {..} p = Some(q);`에서 "`p`는 `q`의 lower bound다"는 `x`와 `y`가 `Option`으로 정해진 뒤에 생기고, 그때 순환이 생긴다.
- **[정해짐]** 전체 비용을 O(n)에 가깝게 하려면 이 그래프의 SCC를 store 안에서 점진적으로 유지해야 한다. 의존의 그래프와는 lower bound 간선의 방향이 반대다. 모델에서는 fixpoint마다 `snapshot` 위에서 계산해도 된다. (풀이)
- **[미정]** 질의에서 뺄 수 있는 노드. 논의된 안: 완전히 결정된 노드는 뺀다. 결정되었지만 완전히 결정되지는 않은 노드는 순환 위에 있을 수 있어 빼지 못한다. 완전히 결정된 노드의 lower bound와 part가 모두 완전히 결정되어 있다는 전제는, 2단계로 정해지는 노드가 끼는 경우를 확인하지 않았다.
- **[미정]** 질의를 매번 통과하면 결정이 끝난다는 것. 논증하지 않았다.

### 6.4 대안이 여럿 남은 노드가 있는 SCC

- **[정해짐]** 의존의 SCC 안에 대안이 여럿 남은 노드가 있으면, SCC 안의 대안을 고르는 노드마다 의존하는 것이 정해진 조건을 계산해 거짓인 대안을 제거한다. 남은 대안이 하나인 노드가 있으면 그 관계를 기록하고 SCC를 다시 구한다. 그런 노드가 없으면 거절한다. (풀이)
  - 조건의 계산이 아닌 추론은 하지 않는다. `x = g(x)`에서 두 후보가 모두 `&A`를 돌려주더라도 "결과는 `&`다"를 대안을 제거하는 데 쓰지 않는다. 그 프로그램은 해가 하나여도 거절된다.

## 7. 대안을 고르는 노드

receiver의 adjustment, auto-deref, 인자 넘기기, 후보 고르기가 이것이다.

### 7.1 공통

- **[정해짐]** 조건이 성립하는 대안이 없으면 거절한다. 대안에 순서가 있으면(§7.2, §7.4) 조건이 성립하는 첫째를 고른다. 순서가 없으면(§7.5) 하나가 남아야 하고, 여럿이 남으면 모호하므로 거절한다. (함수, 풀이)
- **[정해짐]** 이 노드는 receiver와 인자의 노드 가운데 lower bound가 있는 것에만 의존한다. lower bound가 없는 노드는 이 노드에 의존한다. (풀이, 함수)
  - 근거: lower bound가 있는 노드는 upper bound에 의존하지 않으므로(§5), 이 노드가 기록하는 upper bound를 거쳐 이 노드에 의존하지 않는다. 따라서 그 경로로는 이 노드를 지나는 의존의 순환이 없다. 이 논증은 이 노드 하나만으로 성립한다. 호출의 결과가 그 노드의 lower bound인 경우는 아래 두 항목에 있다.
- **[정해짐]** 이 절에서 노드가 **생성자를 갖는다**는 것은 다음 가운데 하나다: 텍스트가 그 노드에 head를 적었다. 또는 생성자를 갖는 lower bound가 있다. "lower bound가 있다"는 생성자를 갖는다는 뜻이고, "lower bound가 없다"는 갖지 않는다는 뜻이다. `let x; x = x.clone();`의 `x`는 lower bound가 그 호출의 결과뿐이고, 그 결과가 생성자를 가지려면 `x`가 가져야 하므로, 생성자를 갖지 않는다. (함수)
- **[정해짐]** adjustment, auto-deref, 인자 넘기기는 의존하는 노드의 생성자에만 의존한다. 생성자는 lower bound 하나로 정해지므로(§4), 이 노드는 그 노드의 결정이 아니라 생성자를 갖는 lower bound 하나에 의존한다. (함수)

  `let mut x = make(); x = x.clone();`에서 `make() -> Vec<u8>`이면 노드는 `make()`의 결과의 생성자 `Vec`에 의존하고 `clone`의 결과에는 의존하지 않는다. 결과의 생성자가 `Vec`과 다르면 `x`가 mismatch로 거절된다.
  - 근거: 새 가정을 들이지 않고 §4의 "생성자는 lower bound 하나로 정해진다"를 노드의 정의에 쓴 것이다.
- **[정해짐]** 그래서 §6.4에 해당하는 것은 head의 나머지에 의존하는 후보 고르기(§7.5)뿐이다. (풀이)

### 7.2 receiver의 adjustment

- **[정해짐]** `1.plus(2)`는 `plus(1, 2)`와 동치다. adjustment는 `x.f()`가 있고 `f(&X)`일 때 `f(&x)`로 바꾸는 것이다. 대안이 정해진 뒤에는 풀어 쓴 호출과 완전히 같은 판정이다. (함수)
- **[정해짐]** receiver와 첫 parameter 사이의 노드 하나다. 첫 parameter의 head가 그 upper bound다. 대안은 그대로, `&mut x`, `&x`이고, 이 순서에서 조건이 성립하는 첫째를 고른다. coercion으로 대입 가능한가는 조건에 넣지 않는다. `f(&mut A)`와 `f(&A)`가 있으면 전자로 결정된다. (함수)

  | 대안 | 조건 |
  |---|---|
  | 그대로, receiver에 lower bound가 있다 | receiver의 생성자가 parameter의 생성자와 같다. `&mut`인가 `&`인가에는 의존하지 않고, 그 차이는 인자 넘기기에서 확인된다. |
  | 그대로, receiver에 lower bound가 없다 | parameter가 reference가 아니다. |
  | `&mut x`, `&x` | 텍스트에 있는 head(`&mut`, `&`)가 parameter의 head와 같다. `a: A`에서 `f(&A)`만 있으면 `&mut a`는 성립하지 않고 `&a`가 성립한다. |

  `let x; x.f();`에서 `f(&[u8])`이면 `f(&x)`이고 `x`는 `[u8]`이다. `x: &X`에서 `f(&X)`이면 `f(x)`다. `let x; x.g();`에서 `g(A)`이면 `g(x)`이고 `x`는 `A`다.
  - 근거(receiver의 결정에 의존하면 안 된다): `let x; x.f();`에서 노드가 `x`의 결정에 의존하면, `x`의 upper bound는 노드가 정해져야 기록되므로 서로 의존하고, 풀어 쓴 `f(&x)`와 다른 답이 된다.
- **[정해짐]** adjustment는 따로 도는 앞 단계가 아니라 풀이 안의 노드다. 생성자에만 의존하므로 다른 결정을 기다리지 않는다. 예전 답 "다른 어떤 것보다 먼저이고, HIR이 있다면 HIR이 푼다"는 이 정의가 대신한다. (함수)

### 7.3 `x.f`의 auto-deref

- **[정해짐]** §7.2와 같은 종류의 노드 하나다. 대안은 그대로(`x.f`)와 deref(`(*x).f`)이고, upper bound는 field `f`를 가진 타입이다(reference가 아니다). (함수)

  | `x` | 대안 |
  |---|---|
  | lower bound가 있고 생성자가 reference다 | deref. target에 같은 규칙을 적용한다. |
  | lower bound가 있고 생성자가 reference가 아니다 | 그대로 |
  | lower bound가 없다 | 그대로 |

  `let x = parse_json(..); x.field`는 셋째 줄이고 통과한다. `x`가 reference라는 것이 upper bound에서만 오면(`let x; h(x); x.f;`에서 `h(&S)`) 거절한다. `(*x).f`라고 쓰면 통과한다.

### 7.4 인자 넘기기

- **[정해짐]** 등급은 exact, coercion, conversion의 순서다. coercion은 그 변환이 계속 만들어질 수 있는 꼴이고, conversion은 아니다. (함수, `as _`)
- **[정해짐]** parameter의 노드마다, 인자의 대응하는 노드에 대해 다음과 같다. (함수, 풀이)

  | parameter의 노드 | 인자의 대응하는 노드 | |
  |---|---|---|
  | hole이다 | | 의존하지 않는다. 대응하는 노드가 hole의 lower bound다. |
  | 생성자가 적혀 있다 | lower bound가 있다 | 그 생성자에 의존한다. |
  | 생성자가 적혀 있다 | lower bound가 없다 | 의존하지 않는다. parameter의 노드가 대응하는 노드의 upper bound다(§5). |

  둘째 줄의 노드 모두에서 인자의 생성자가 parameter와 같으면 인자가 parameter의 lower bound가 된다. 다른 노드가 있으면 conversion을 찾는다. exact인가 coercion인가는 관계를 바꾸지 않고, 타입이 다 정해진 뒤의 확인이다.
- **[정해짐]** conversion은 인자의 노드에서, 그 타입 전체에 적용한다. part에 생긴 upper bound(§5)에는 적용하지 않는다. `let a: Vec<u8>; g(&a);`에서 `g(&[u8])`이면 `a`는 `Vec<u8>`, `&a`는 `&Vec<u8>`이고, `&a`에 `as_slice: &Vec<T> -> &[T]`를 적용한다. (풀이)
  - 근거: `as_slice`는 `&`까지 포함한 타입에서 찾아진다. part인 `Vec<u8>`과 `[u8]`만 비교하면 대입 가능하지 않다.
- **[정해짐]** conversion의 결과가 parameter의 lower bound가 된다. `let a: Vec<u8>; let n = first(&a);`에서 `first<U>: &[U] -> U`이면, `as_slice`를 적용한 `&[u8]`의 `u8`이 `U`의 lower bound이고 `n`은 `u8`이다. 이 관계는 텍스트만으로는 기록할 수 없고, `U`는 이 노드에 의존한다. (풀이)
  - 근거: `U`가 먼저 정해지면 bound가 없어 `!`로 fallback하고, 뒤에 기록되는 `u8`과 다르다.
- **[미정]** coercion의 목록과 각각의 조건.
- **[미정]** 생성자를 바꾸는 coercion(배열에서 slice로, `!`에서 다른 타입으로)이 있는가. 있다면 "생성자가 같으면 lower bound 관계, 다르면 conversion"과 어떻게 맞추는가.
- **[미정]** conversion의 조건. 목표 문서에는 "선언된 함수를 거치는 길이 정확히 하나"로 적혀 있다.
- **[미정]** conversion을 찾을 때 인자의 어느 깊이의 노드까지 의존하는가. 선언된 함수의 parameter가 upper bound보다 깊이 적혀 있을 수 있다(`&Vec<u8> -> &str`).

### 7.5 후보가 여럿인 함수 고르기

- **[정해짐]** 후보들의 parameter 목록이 인자의 upper bound다. 이 노드는 모든 인자의 노드 가운데 lower bound가 있는 것과 literal의 domain에 의존해, 조건이 거짓인 후보를 제거한다. 하나가 남으면 그것이다. 그 후보의 parameter가 lower bound가 없는 인자의 upper bound가 되고, 그 후보의 결과 타입이 호출의 타입이 된다. (함수, coercion과 conversion)

  | 프로그램 | 결과 |
  |---|---|
  | `pick(0)`, 후보 `(i32)`, `(String)` | domain이 `String`을 제거한다. `0`은 `i32` |
  | `pick(0)`, 후보 `(i32)`, `(u8)` | 둘이 남아 거절. fallback하지 않는다 |
  | `pick2(0, y)`, `y: u8`, 후보 `(i32, i32)`, `(u8, u8)` | `y`가 `(i32, i32)`를 제거한다. `0`은 `u8` |

- **[정해짐]** 인자가 여러 후보에 대입 가능하면 등급(§7.4)이 높은 후보를 고른다. 인자마다 등급이 가장 높은 후보가 다르면 어느 쪽으로도 결정되지 않고 거절한다. (함수)
- **[정해짐]** 등급의 비교(exact인가 coercion인가)는 생성자만으로 되지 않고 인자의 head의 나머지가 필요하다. 그래서 이 비교는 그 인자의 결정에 의존한다. (함수)
- **[정해짐]** 그 인자의 lower bound에 이 호출의 결과가 있으면 거절이다. 따로 둔 규칙이 아니라 도출이다. `x = g(x)`에서 후보가 `g(&mut A) -> &mut A`, `g(&A) -> &A`이고 `x`에 다른 lower bound `&mut A`가 있는 경우다. (풀이)
  - 근거: 호출은 `x`의 결정에, `x`는 호출의 결과에 의존하므로 SCC다(§6.1). 두 후보의 조건이 의존하는 `x`의 head의 나머지가 정해지지 않아 어느 조건도 계산되지 않고, 둘이 남는다. 남은 대안이 하나인 노드가 없으므로 거절이다(§6.4).
  - 이 프로그램에는 실제로 해가 둘 있다. 첫째 후보를 고르면 `x`는 `&mut A`이고, 둘째를 고르면 `x`는 `&A`다.
- **[정해짐]** 후보의 조건은 호출 결과의 upper bound에 의존하지 않는다. 결과는 후보에서 타입을 받는 쪽이다. 결과 타입만 다른 후보들 가운데 고르는 일은 하지 않는다. hole로 적힌 결과(`parse<T>() -> T`)는 upper bound에서 정해진다(§5). (함수)
  - 근거: 결과가 쓰이는 곳으로 후보를 고르면 정보가 인자에서 결과로 가는 방향과 반대로 흘러 에러 위치가 흐려진다.

### 7.6 호출 하나

- **[정해짐]** hole이 있는 호출은 한 번에 정한다. 인자를 하나씩 적용하면 순서가 생기기 때문이다. 호출 하나가 한 단위다. 인자의 노드 가운데 lower bound가 있는 것이 입력이고, hole은 모든 인자에서 모은 lower bound의 join으로 정해지며, lower bound가 없는 노드와 결과가 출력이다. hole이 없는 호출은 모을 것이 없는 경우다. receiver의 adjustment, 후보 고르기, 인자 넘기기가 이 한 단위에 든다. local type argument inference(Pierce & Turner)와 같은 꼴이다. (풀이)

## 8. `as`, `e?`, context

- **[정해짐]** `as`의 의도는 국소 추론을 미리 해서 타입을 정하는 것이다. `let a = Vec::new() as Vec<u8>;`는 `a`가 upper bound를 받기 전에 국소적으로 미리 정하겠다는 것이다. (`as _`)
- **[정해짐]** `as _`는 `identity(v: T) -> T { v }`와 같되, 결과 쪽의 bound가 인자 쪽으로 전파되지 않는다. 대안을 고르는 노드가 아니고 따로 규칙이 필요하다. `pick2(0 as _, y)`에서 `0`은 upper bound에 의존하지 않고 `i32`로 정해지고, 답은 거절이다. `_`만 허용한다. (`as _`)
- **[미정]** `as`의 규칙 전체. 따로 다시 정한다. 받은 답 "그 타입의 모든 깊이에서 노드를 둘로 나누고, 위에서 아래로 lower bound를 갖는다"와 `ANSWERS.md`의 `let a; g(&a); h(&a as _);` 예는 다시 정할 대상이다. 논의된 안: type ascription이다. 안쪽 식의 노드가 `as` 식의 노드의 lower bound이되, `as` 식의 노드는 안쪽 노드의 upper bound가 아니다. 적힌 타입은 안쪽에는 upper bound이고 `as` 식의 노드에는 텍스트가 쓴 head다.
- **[정해짐]** `e?`는 desugar해서 푼다. (`as _`)
- **[미정]** `e?`를 desugar한 꼴. 목표 문서의 O25에 안이 있다.
- **[정해짐]** `@context = 0;`은 context 타입인 extern fn의 parameter에 `0`을 넣는 것과 같다. (context와 brand)

## 9. lambda

- **[정해짐]** lambda는 노드들의 그래프를 다시 쓰는 메타 차원이다. scheme을 담는 그래프와 그것이 instantiate되는 그래프는 서로 다른 것이다. (lambda)
- **[정해짐]** 2 phase로 instantiate된다. instantiate는 호출에서 하고, extern fn도 같다. (lambda, 함수)
  1. 본문을 풀지 않은 채로 노드와 관계의 그래프로 만든다. 이것이 template이다.
  2. 호출마다 그 그래프를 바깥 그래프에 복사한다. capture한 노드는 바깥의 노드이고, 나머지는 새 노드다.
- **[정해짐]** 이것은 constrained type scheme의 instantiate다(HM(X)). 복사하는 것은 풀린 타입이 아니라 풀리지 않은 관계다. 그래서 scheme을 generalize하는 조건이 따로 없고, instantiate는 capture가 정해지기를 기다리지 않는다. capture한 노드를 바깥과 공유하는 것은 "환경에 자유롭게 나타나는 변수는 일반화하지 않는다"는 generalization의 규칙이다. (lambda)
- `let mut acc = 0u8; let add = |x| acc + x; acc = add(1);`은 통과하고 `acc`는 `u8`이다. `add(1)`의 instance에서 parameter와 본문의 결과가 새 노드이고 `acc`는 바깥의 노드다. `+`의 후보 고르기는 `acc`의 생성자에만 의존하고(§7.1) 그것은 lower bound `0u8` 하나로 정해지므로, 호출의 결과에 의존하지 않는다. 손으로 따라간 것이고 모델로 확인하지 않았다.
- **[정해짐]** 값을 따라 자기 자신에 이르는 재귀는 거절해도 된다. 받아들이는 범위가 좁은 것은 상관없다. (풀이)
  - 논의된 안: 따로 둔 규칙 없이 §6.4에서 나온다. `f = f(..)`에서 호출은 `f`의 member(어느 closure인가)에 의존하고, member는 head의 나머지라 `f`의 lower bound가 모두 정해져야 하는데, 그 lower bound에 호출의 결과가 있다.
- **[정해짐]** 본문의 노드 가운데 parameter와 이어진 것만 instance마다 복사하고, 나머지는 바깥 그래프에 한 번 둔다. parameter와 이어지지 않은 것은 lambda 안에 있어도 바깥에 쓴 것과 같다. 그래서 그 부분의 오류는 호출이 없어도 그 자리에서 한 번 난다. `let f = || 1; take16(f()); take32(f());`는 `1`이 바깥의 노드 하나라서 거절이다. (lambda)
- **[정해짐]** 본문의 그래프는 본문이 만든 노드와 본문의 대안을 고르는 노드를 정점으로, 본문이 기록하는 관계를 간선으로 한다. 간선에 방향은 없다. capture한 노드는 바깥의 것이라 정점이 아니다. **일반화되는 노드**는 본문의 그래프에서 parameter 노드와 같은 연결 요소에 있는 노드다. (lambda)

  `let f = |x| { let k = 1; let y = x * scale; log(k); y };`에서 `x`, `*`의 호출, `y`, 결과는 일반화되는 노드다. `scale`은 capture다. `k`, `1`, `log`의 호출은 `x`와 이어지지 않아 바깥에 하나 있다. 본문이 `(y, k)`를 돌려주면 tuple이 `y`와 `k`를 part로 가져 `k`와 `1`도 일반화된다.
  - 근거(방향을 두지 않는다): 타입의 정보는 lower bound에서 위로도(1단계), upper bound에서 아래로도(2단계) 간다.
  - 근거(어떻게 나누어도 틀린 프로그램이 통과하지 않는다): 복사하지 않아도 되는 노드를 복사하면 instance마다 따로 정해질 뿐이다. 복사해야 할 노드를 공유하면 모든 instance의 bound가 한 노드에 모여 더 거절될 뿐이다. 이 정의가 정하는 것은 어느 프로그램이 통과하는가와 오류가 어디서 나는가다.
  - 일반화되는 노드와 관계로 이어진 노드는 모두 일반화되므로, 바깥에 둔 본문의 노드는 instance와 관계가 없다. instance에서 bound를 받는 바깥 노드는 capture뿐이다.
  - 치르는 값: parameter의 타입과 무관한 노드도 이어져 있으면 복사된다(위의 `k`).
- **[정해짐]** lambda 식의 노드는 그 lambda가 capture한 노드와 이어져 있다. 그래서 바깥 lambda의 일반화되는 노드를 capture한 안쪽 lambda의 식은 일반화되는 노드이고, 바깥의 instance마다 복사된다. 복사된 노드는 그 instance의 노드를 capture한 새 closure다. 그런 capture가 없는 안쪽 lambda는 바깥에 하나 있다. (lambda)
  - 근거: `let outer = |x| { let inner = |y| x + y; inner(1) };`에서 `x`는 `outer`의 instance마다 다른 노드다. `inner`의 closure가 하나뿐이면 그것이 capture한 `x`가 어느 instance의 것인지 정할 수 없다.
- **[정해짐]** closure는 lambda의 텍스트와 capture한 노드의 묶음이다. 함수 값의 head의 member가 가리키는 것이 이것이다. (lambda)
- **[정해짐]** instance가 기록하는 관계는 capture한 노드의 bound가 된다. `let mut last = None; let remember = |x| last = Some(x); remember(1u8);`에서 `last`는 `Option<u8>`이다. `let mut out = Vec::new(); let push = |x| out.push(x); push(1u8);`은 통과하고 `out`은 `Vec<u8>`이다. (lambda)
  - 근거: 타입 주석이 없으므로, closure가 capture의 타입을 정하지 못하면 closure 안에서만 쓰이는 변수는 타입을 얻을 길이 없다.
  - 치르는 값: capture에 모인 bound가 mismatch일 때 원인은 모인 것 전부다. 그리고 capture한 노드가 호출에 의존한다(아래).
- **[정해짐]** capture가 bound를 받는다는 것은, template 안에 그 capture와 일반화되는 노드 사이의 관계가 있다는 것이다. `|x| last = Some(x)`의 `last`는 bound를 받고, `|y| f(y)`의 `f`는 callee일 뿐이라 받지 않는다. (lambda)
- **[정해짐]** closure c에서 bound를 받는 capture는, callee의 head의 member에 c가 있는 호출에 의존한다. (lambda)
- **[보류]** 위 의존을 정확히 구현하지 않는다. 어느 호출의 callee에 c가 있는지는 callee가 정해져야 알기 때문이다. 모델은 넓혀서 구현한다: bound를 받는 capture는 함수 값을 부르는 모든 호출에 의존한다. (lambda)
  - 근거(넓혀도 안전하다): 의존을 더 두면 서로 의존하는 SCC가 더 생길 뿐이다. 그런 SCC는 lower bound 관계뿐인 SCC가 아니라서 합쳐지지 않고, 남은 대안이 하나인 노드가 없어 거절된다(§6.4). 틀린 프로그램이 통과하지는 않는다.
  - 정의와 달라지는 프로그램: `let mut handlers = Vec::new(); let add = |h| handlers.push(h); add(|x| x + 1); let h = handlers.first(); h(2);`. 정의로는 통과한다. `add`의 closure는 `h`의 member가 아니기 때문이다. 모델에서는 `handlers`의 원소가 `h(2)`에, `h(2)`가 `h`의 결정에, `h`가 그 원소에 의존해 거절된다.
  - 좁힐 때의 안: 따로 도는 분석(control-flow analysis)을 두지 않는다. 풀이가 하는 일을 한 번 더 구현하게 되기 때문이다. 함수 값의 member를 생성자처럼 lower bound마다 미리 정해지는 것으로 다룬다. 좁혀도 통과하던 프로그램이 거절로 바뀌지 않는다.
- **[정해짐]** 이름으로 자기 자신에 이르는 재귀는 단형 재귀다. 본문 안에서 자기 자신을 부르는 호출은 instance를 새로 만들지 않고, 지금의 parameter와 결과의 노드를 쓴다. Hindley-Milner에서 자기 binding group 안의 use가 일반화되지 않는 것과 같다. (lambda)
- **[정해짐]** 만나는 lambda는 join된다. 함수 값의 head의 member는 closure의 집합이고 join은 그 집합을 합친다. member가 여럿인 callee를 부르는 호출은 member마다 template을 instantiate하고, 인자는 instance마다 그 parameter에 넘겨진다. 그래서 모든 member가 받는 인자만 통과하고(받은 말: 교집합), 맞지 않는 인자는 그 호출에서 거절된다. (lambda)
- `ANSWERS.md`의 예전 예를 지금의 정의로 따라간 결과다. 손으로 따라간 것이다.

  | 예 | 예전 답 | 지금의 정의 |
  |---|---|---|
  | `let f = \|\| 1; take(f());`, `take(u16)` | 거절 | 통과. `1`은 `u16` |
  | `let a = 1; let f = \|\| a; take(f());`, `take(u16)` | 거절, `a`는 `i32` | 통과. `a`는 `u16` |
  | `let mut last = None; let remember = \|x\| last = Some(x); remember(1u8);` | `last`는 `Option<!>` | `last`는 `Option<u8>` |
  | `let mut a = None; let f = \|\| a = Some(0u8);` | 부르지 않아도 `a`는 `Option<u8>` | 같음 |
  | 앞에 `last = Some(0u8);`이 있고 `remember(1u16)` | 그 인자에서 거절 | 거절. 원인은 `last`의 payload에 모인 것 전부 |
  | `let h = if c { \|x\| x.to_u32().to_string() } else { \|x\| x.to_string() }; h(10u32); h(0f32);` | 첫째 통과, 둘째 거절 | 같음 |
  | `let h = if c { \|x\| 0u8 } else { \|x\| "a" };` | 부르지 않아도 mismatch로 거절 | 부르지 않으면 통과. 부르면 그 호출의 결과에서 mismatch |

- **[정해짐]** 만나는 두 lambda의 결과는 호출 없이 비교되지 않는다. `if c { |x| 0u8 } else { |x| "a" }`는 두 결과가 각각 바깥의 노드(`u8`, `&str`)이고 둘 사이에 관계가 없다. 부르는 호출이 있으면 그 결과에서 mismatch다. (lambda)

## 10. 거절, brand와 scope

- 앞 절들에서 정해진 거절을 모으면 이렇다: join이 없다(§4), domain이 비거나 정해진 타입이 domain 밖이다(§5, brand가 scope 밖으로 나가는 것을 포함한다), upper bound의 head가 하나가 아니다(§5), part 간선을 지나는 순환 위에 있다(§6.3), 대안이 없거나 여럿이다(§6.4, §7), 타입이 upper bound에 대입 가능하지 않다(§7.4).
- **[정해짐]** 거절은 원인이 겹치는 것이 맞다. (함수)
- **[정해짐]** brand는 branded type이다(Rust의 HRTB를 쓴 GhostCell). extern 타입의 part이고, 모든 extern 타입에 있는 것은 아니다. 중요한 것은 hole이 있고 그 hole에서 brand가 같은가다. generic은 invariant다. (context와 brand)
- **[정해짐]** scope는 거절에만 쓰인다. `{ }`, `if`, `match`의 scoping을 포함해 나머지는 타입 시스템의 말로 환원된다. (context와 brand)
- **[정해짐]** brand는 domain으로 다룬다. (context와 brand)
  1. brand는 use에서 만들어지고, 그 use가 있는 scope에 속한다.
  2. brand가 놓이는 노드(extern 타입의 brand part)는 만들어진 scope를 domain으로 기록한다. scope S가 기록하는 domain은 S에서 보이는 brand의 집합, 곧 S가 그 brand의 scope 안에 있는 brand 전부다.
  3. brand는 생성자다. 서로 다른 brand 사이에는 join이 없다.
- 여기서 다음이 나온다.
  - brand가 자기 scope 밖으로 나가면 거절이다. 바깥 scope의 노드의 domain에는 안쪽에서 만든 brand가 없고, 정해지는 타입은 domain 안이어야 한다(§5). `let x; { let h = open(1); x = Some(h); }`에서 `open<B>: u8 -> Handle<; B>`이면, `Option`이 covariant라 payload끼리 lower bound 관계이고, `Handle`이 opaque라 두 brand part가 같은 노드가 되며, 그 노드의 domain은 바깥 scope의 것이라 안쪽에서 만든 brand가 domain 밖이다.
  - 서로 다른 brand는 하나가 되지 않는다. extern 타입이 opaque라 brand의 part는 같은 노드가 되고(§4), 한 노드에 두 brand가 적히면 mismatch다.
  - 하나가 된 두 노드가 바깥쪽 scope에 속한다는 것은 규칙으로 두지 않는다. 노드의 domain은 교집합이고(§5), 두 scope에서 모두 보이는 brand는 둘을 함께 감싸는 scope에서 보이는 brand와 같다.
  - 근거(거절이 반드시 난다): brand는 항상 extern 타입의 part이고 extern 타입은 opaque이므로, 값이 바깥 scope로 가는 길에는 brand의 노드가 바깥 scope의 노드와 같은 노드가 되는 지점이 있다.
  - domain은 scope 하나로 적는다. 교집합은 두 scope를 함께 감싸는 가장 안쪽 scope이고(`Scopes::outer`), domain 안인가는 노드의 scope가 brand의 scope 안에 있는가다(`Scopes::lies_within`).
- **[정해짐]** lambda의 본문에서 만든 brand는 그 lambda의 scope에 속한다. 그 brand가 붙은 값을 lambda의 결과로 돌려주면 호출한 쪽에서 거절된다. GhostCell에서 token이 closure 밖으로 나가지 못하는 것과 같다. (context와 brand)
- 모든 노드가 결정된 뒤에 따로 질의하는 거절은 지금까지 없다. 순환은 fixpoint마다 하는 질의이고(§6.3), brand는 결정할 때의 domain 확인이다.
- **[미정]** 거절이 이름하는 것. 무엇을 원인으로 보고하는가?
