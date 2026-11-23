# 타입 시스템의 정의 (초안)

이 타입 시스템을 엄밀하게 정의하려는 문서의 초안이다. 정의는 아직 완성되지 않았다.

- **[정해짐]** 은 받은 답에서 온 문장이다. 출처는 `ANSWERS.md`의 절 이름으로 적는다.
- **[미정]** 은 아직 정의가 없는 곳이다. 답을 채우지 않고 질문으로 둔다. 논의에서 나온 안이 있으면 "논의된 안"으로만 적는다.

`docs/transparency-constraint-type-system.md`는 정의가 아니라 목표를 적어 둔 것이다. 이 문서와 어긋나면 이 문서와 `ANSWERS.md`가 우선한다.

## 0. 용어

| 용어 | 뜻 |
|---|---|
| 타입 | 값의 종류. head 하나와, head가 정하는 자리마다의 part로 이루어진다. |
| head | 타입의 맨 바깥 한 겹. 생성자와 그 member다. `&T`의 head는 `&`, `Vec<u8>`의 head는 `Vec`. `&`와 `&mut`은 서로 다른 head다. |
| part | head의 한 자리에 놓인 타입. 자리는 key로 구별한다. `&T`의 part는 `T`. part가 없는 타입도 있다(`u8`, `!`). |
| class | 같은 타입이어야 하는 것들의 동치류. 풀이의 단위다. |
| lower bound | class에 들어오는 것. 그 class의 값이 될 수 있는 것이다. |
| upper bound | class가 넘겨지는 곳이 요구하는 타입. |
| domain | class가 될 수 있는 타입 전체의 집합. 좁힌 것이 없으면 모든 타입이고, suffix 없는 literal이 좁힌다. |
| join | 두 head를 함께 담는 가장 작은 head. 없을 수도 있다. |
| 결정 | class의 head를 한 번 정하는 것. 정한 뒤에는 바뀌지 않는다. |
| SCC | 서로의 결정을 기다리는 class들의 묶음(강연결 요소). |
| 관계 | 두 class 사이에 처음부터 기록할 수 있는 사실. 타입을 읽지 않고 기록한다. |
| 절차 | 정해진 타입을 입력으로 받아, 무엇을 기록할지 정하는 것. 입력이 정해지기 전에는 실행할 수 없다. |
| scheme | lambda 본문의 타입을, 풀리지 않은 제약과 함께 일반화한 것(constrained type scheme). |
| instantiate | scheme의 사본을 호출하는 쪽에 만드는 것. |

## 1. 대상

- **[정해짐]** 타입은 동치류다. 타입에는 구조(head와 part)가 있고, 구조가 없는 타입도 있다. 구조가 없는 타입에서 재귀가 끝나므로 유한하다. (풀이)
- **[정해짐]** reference는 "빌렸는데 공유하는가, 공유하지 않는가, 아니면 소유했는가"뿐이다. 포인터의 의미가 없다. (reference)
- **[정해짐]** brand는 branded type이다. extern 타입의 part이고, 모든 extern 타입에 있는 것은 아니다. 중요한 것은 hole이 있고 그 hole에서 brand가 같은가다. generic은 invariant다. (context와 brand)
- **[정해짐]** borrowck, initck, exhaustiveness는 이 타입 시스템의 범위 밖이다. (reference)

## 2. 관계

처음부터 기록되고, 타입을 읽지 않고 닫히는 부분이다.

- **[정해짐]** 텍스트만으로는 기록할 수 없는 관계가 있다. 절차의 판정이 끝나야 생기는 관계다(§3의 `first(&a)`). (풀이)
- **[정해짐]** 구조는 순환할 수 있다. (풀이)
- **[정해짐]** 모든 것은 노드로 환원된다. (풀이)
  1. 노드는 type variable 하나이고, head가 정해질 대상이다.
  2. part도 hole도 노드다. hole은 head가 적히지 않은 variable일 뿐이라, hole이 있는 타입과 part가 있는 타입은 같은 꼴이다. parameter `&[U]`는 `&` 노드, slice 노드, `U` 노드 셋이다.
  3. 노드 사이의 관계는 셋이다: 다른 노드의 part다, 다른 노드의 lower bound다(join 관계), 같은 노드다.
  4. 노드 하나는 세 단계로 정해진다(§3). bound를 줄 수 있는 노드가 모두 정해진 뒤에 정한다.
  5. 서로의 lower bound인 노드들은 한 노드다.
- **[미정]** 이 다섯으로 환원되지 않는 것: 인자를 head가 적힌 parameter에 넘기는 자리. 인자의 타입을 읽은 뒤에야 3의 어느 관계를 맺을지가 정해진다.
- **[미정]** 닫힘의 법칙. 논의된 안: (1) 한 class에서 같은 key의 part는 한 class다. (2) 서로 들어가는 class들은 한 class다. (3) lower bound의 part는 upper의 part이기도 하다. (3)을 어떤 꼴의 법칙으로 적을 것인가?

## 3. 결정

- **[정해짐]** 되돌리지 않는다. 되돌리면 종료의 문제가 된다. (풀이)
- **[정해짐]** 텍스트의 순서에 의존하지 않는다. `let x = parse_json(...); x.field` 뒤에 `x`의 타입을 알려 주는 문장이 오는 프로그램은 통과한다. (풀이)
- **[정해짐]** 겉이 먼저 결정되고 안쪽이 결정된다. (풀이)
- **[정해짐]** 서로 기다리는 class들은 SCC를 이뤄 한 번에 결정한다. (풀이)
- **[정해짐]** class를 정하는 것은 교집합이 아니라 순서가 있는 단계다. 먼저 lower bound로 정해 보고, 정해지지 않으면 하나씩 다음 단계로 전진한다. lower bound로 정해지면 upper bound는 결정에 쓰이지 않고, coercion과 conversion이 적용될 수 있다. lower bound가 없으면 upper bound에서 정해진다. LUB는 없다. upper bound의 casting tree는 올라가지 않는다. (coercion과 conversion, 풀이)
- **[정해짐]** 단계는 셋이고, 단계마다 결과는 셋 중 하나다: 하나로 정해질 수 있으면 정한다. 여러 개라 하나로 정해질 수 없으면 거절한다. 그 단계가 보는 것이 아무것도 없으면 다음 단계로 간다. (풀이)

  | 단계 | 보는 것 | 정한다 | 거절한다 | 다음 단계로 |
  |---|---|---|---|---|
  | 1 | lower bound의 head들 | join이 있고 domain 안이다 | join이 없거나(mismatch) domain 밖이다 | lower bound가 없다 |
  | 2 | upper bound의 head들 가운데 domain 안인 것 | 하나다 | 하나가 아니다 | upper bound가 없다 |
  | 3 | domain | domain의 fallback(`i32`, `f64`), domain을 좁힌 것이 없으면 `!` | fallback이 domain 밖이다 | |

- **[정해짐]** 식마다 type variable이 따로 있고, head는 그 variable에 속한다. `let r = if c { &mut x } else { &y };`에서 `r`, `&mut x`, `&y`, `x`, `y`는 서로 다른 variable이다. `&mut x`는 head가 `&mut`이고 part가 `x`이며, `&y`는 head가 `&`이고 part가 `y`다. 둘은 `r`과 join 관계에 있다. (풀이)
- **[정해짐]** lower bound들의 head는 semilattice의 join으로 하나가 된다. coercion이 아니다. `&mut`과 `&`의 join은 `&`다. join은 하나이거나 없으므로 한 번에 결정할 수 있고, 없으면 type mismatch다. 하나를 정하고 되돌리기를 반복해야 하는 규칙은 SAT이므로 두지 않는다. (풀이)
- **[정해짐]** join은 구조를 따라 안쪽으로 이어진다. 자리마다 "이 타입은 structural인가"를 묻는다. structural이면 join할 수 있고 그 part에서 다시 묻는다. structural이 아니면 join할 수 없고, 다르면 type mismatch다. `if c { Some({x: 10u8}) } else { Some({x: 10u16, y: 10u8}) }`는 `Option`이 structural이라 합쳐지고, object가 structural이라 합쳐지고, `u8`과 `u16`은 structural이 아니라 type mismatch다. (풀이)
- **[정해짐]** structural인가는 transparency로 정해진다: 그 타입이 part를 어떻게 쓰는지 볼 수 있는가. 볼 수 있으면 transparent이고 structural이다. part가 무엇이냐에 따라 달라지는데 어떻게 달라지는지 볼 수 없으면 opaque이고 structural이 아니다. `Vec<X>`의 `Vec`은 opaque다. `Option`, object, reference는 transparent다. (풀이)
- **[정해짐]** upper bound의 head들은 join되지 않고 같아야 한다. `g(&mut u8)`과 `h(&u8)`에 넘겨지고 lower bound가 없는 variable은 거절이다. head가 transparent면 upper bound의 part가 그 자리 part의 upper bound가 되고, opaque면 같은 variable이다. `let a; g(&a);`에서 `g(&[u8])`이면 `a`는 `[u8]`이다. `[u8]`인 값은 만들 수 없어서 `a`를 init하지 못하지만, 그것은 initck가 거절한다. (풀이)
- **[정해짐]** upper bound에 닿는지(exact, coercion, conversion)는 upper bound가 처음 붙은 자리에서, 그 자리의 타입이 part까지 모두 정해진 뒤에 타입 전체로 확인한다. part로 내려간 자리에서는 확인하지 않는다. `let a: Vec<u8>; g(&a);`에서 `g(&[u8])`이면, `a`는 `Vec<u8>`이고 `&a`는 `&Vec<u8>`로 정해져 있고, 그 정해진 타입 위에서 `&a`에 `&Vec<T> -> &[T]`를 적용한다. (풀이)
- **[정해짐]** upper bound에 hole이 있으면, 닿는지의 판정의 결과가 그 hole의 lower bound가 된다. `let a: Vec<u8>; let n = first(&a);`에서 `first<U>: &[U] -> U`이면, `&a`가 `&Vec<u8>`로 정해진 뒤 `as_slice`를 적용한 `&[u8]`의 `u8`이 `U`의 lower bound가 된다. 이 관계는 판정에 달려 있어 텍스트만으로는 기록할 수 없고, `U`는 판정이 끝나기를 기다린다. 먼저 정해지면 `!`로 fallback해 뒤에 온 `u8`과 어긋난다. (풀이)
- **[정해짐]** "정해질 수 있다"는 지금 가진 bound로 하나가 나온다는 뜻이 아니다. bound를 줄 수 있는 type variable이 모두 정해졌고, 그 bound로 하나가 나온다는 뜻이다. 경우는 둘이다: 교착이 없어 SCC가 노드 하나인 경우와, 교착이 있어 SCC 안의 노드가 여럿인 경우. (풀이)
- **[정해짐]** 서로의 lower bound인 variable들은 같은 타입이므로 한 노드로 푼다. 호출의 결과가 그 호출의 인자에 들어가는 순환(`acc = id(acc)`)이 이것이다. (풀이)
- **[미정]** hole이 있는 호출을 한 번에 정하는 방법. 인자를 하나씩 적용하면 순서가 생기므로 전부 모은 뒤 한 번에 정해야 하고, hole이 없는 경우의 일반화여야 한다. 논의된 안(맞는 것 같다는 답을 받음): 호출 하나가 한 단위다. 인자에서 lower bound가 있는 자리는 스스로 정해져 입력이 되고, hole은 모든 인자에서 모은 lower bound의 join으로 한 번에 정해지며, lower bound가 없는 자리와 결과는 그 뒤에 타입을 받는 출력이다. local type argument inference(Pierce & Turner)와 같은 꼴이다.
- **[정해짐]** SCC가 여러 노드일 때의 경우는 셋이고, 셋 다 풀리거나 거절된다. (풀이)

  | SCC 안에 있는 것 | 처리 |
  |---|---|
  | lower bound 관계뿐 | 한 노드로 합친다 |
  | part 간선이 있다 | 거절한다. 유한한 타입이 없다(§6) |
  | 대안이 여럿 남은 노드가 있다 | 확실히 안 되는 것을 지우고, 하나가 남으면 그 관계를 기록해 다시 본다. 더 지울 것이 없는데 여럿이면 거절한다 |

- **[정해짐]** 대안을 고르는 노드(adjustment, auto-deref, 인자 넘기기, 후보 고르기)는 lower bound가 있는 자리만 읽는다. 그런 자리는 upper bound를 읽지 않고 정해지므로 그 노드에 의존하지 않는다. lower bound가 없는 자리는 읽지 않고 그 노드의 결과를 받는다. adjustment, auto-deref, 인자 넘기기는 생성자만 읽으므로(§4.1) 위 표의 셋째 줄에 걸리지 않는다. 걸리는 것은 닿는 순서를 비교해야 하는 후보 고르기뿐이다. (풀이, 함수)
- **[정해짐]** struct는 opaque로 둔다. opaque로 두면 transparent일 때보다 덜 받아들일 뿐이라 안전하다. (풀이)
- **[정해짐]** 값에 그 field가 실제로 있는가는 initck의 일이고 타입 검사의 질문이 아니다. object의 join은 field를 합친다. (reference, 풀이)
- **[정해짐]** suffix 없는 literal은 lower bound가 아니다. Rust의 `{integer}`처럼, class가 될 수 있는 타입 전체인 domain을 좁힌다. (풀이)
- **[정해짐]** class의 domain은 그 class에 걸린 domain들의 교집합이다. 교집합이 비면 거절이다(empty domain). 정해지는 타입은 domain 안이어야 하고, fallback도 그렇다. domain은 유한한 타입 공간이고, 그 안에 들어가지 못하면 틀린 것이다. (풀이)
- **[정해짐]** 탐색하지 않는다. 모든 교집합을 구하는 것은 SAT이고, 하지 않는다. 확실히 안 되는 것만 지운다. 해가 하나뿐인데도 거절되는 프로그램이 있어도 된다. (풀이)
- **[정해짐]** fallback은 bound에 아무것도 없을 때만 한다. 그때 `!`가 되기도 한다. bound를 둘 받아 정해지지 않는 class는 fallback하지 않고 거절된다. (fallback)
- **[정해짐]** upper bound를 보고 정해진 class에는 coercion과 conversion이 적용되지 않는다. (coercion과 conversion)
- **[미정]** SCC 안에서의 계산 순서. "지우기"가 끝난 뒤에 fallback을 적용하는가? fallback으로 정해진 것이 다시 지우기를 일으키는가?
- **[미정]** 무엇이 free인가. 예: 결정되지 않았고, lower bound가 없고, domain이 integer인 class. (정의가 아직 없는 것)
- **[미정]** 값이 좁혀진 결과로 SCC 안에 새 구조가 생겨야 할 때, 그 구조를 어떻게 넣는가. 예:

  ```rust
  let mut acc = 0u8;
  let add = |x| acc + x;
  acc = add(1);
  ```

  `acc`는 `u8`로 좁혀지지만, `add`의 사본을 만들어 그 결과를 `acc`에 이어야 하고, `acc`와 호출과 `add`의 scheme이 한 SCC다.

## 4. 절차

정해진 타입을 입력으로 받는 것들이다. 절차마다 입력, 출력, 실행되는 때를 적는다.

### 4.1 receiver의 adjustment

- **[정해짐]** `1.plus(2)`는 `plus(1, 2)`와 동치다. (함수)
- **[정해짐]** receiver를 그대로, `&mut`, `&`의 순서로 확인해서, 후보의 첫 파라미터와 같은 head인 첫 번째로 확정한다. coercion으로 닿는가는 보지 않는다. (함수)
- **[정해짐]** 다른 어떤 것보다 먼저다. 타입 시스템이 아니어도 될 정도로 먼저이고, HIR이 있다면 HIR이 푼다. 확정된 뒤에는 그 호출을 풀어 쓴 것과 완전히 같은 판정이다. (함수)
- **[정해짐]** adjustment는 타입을 읽고 대안을 고르는 절차와 같은 꼴이 아니다. 선제적으로 이루어져야 `x.f()`가 `f(&x)`를 호출하는 것과 같아진다. (함수)
- **[정해짐]** adjustment는 노드 하나다. receiver와 첫 parameter 사이에 놓인 함수이고, parameter의 head를 upper bound로 본다. 국소적으로 교착이 생기지 않는 노드이고, 그 논증은 이 노드 하나만으로 성립한다. (함수)
  - 대안은 그대로, `&mut x`, `&x`이고 이 순서로 확인해 맞는 첫째를 고른다. `&mut x`와 `&x`는 head가 텍스트에 있으므로 parameter의 head와 바로 비교한다.
  - receiver에 lower bound가 있으면 "그대로"는 receiver의 head를 읽어 parameter의 head와 같을 때 맞는다. receiver는 upper bound를 읽지 않고 정해지므로 이 노드에 의존하지 않는다.
  - receiver에 lower bound가 없으면 읽을 것이 없으므로 기다리지 않는다. "그대로"는 parameter가 reference가 아닐 때 맞는다.
  - `let x; x.f();`에서 `f(&[u8])`이면 `f(&x)`이고 `x`는 `[u8]`이다. `x: &X`에서 `f(&X)`이면 `f(x)`다. `let x; x.g();`에서 `g(A)`이면 `g(x)`이고 `x`는 `A`다.
- **[정해짐]** head는 생성자와 나머지로 나뉜다. 생성자는 join이 바꾸지 못하는 부분이고(reference, `Vec`, object, `u8`), 나머지는 join이 합치는 부분이다(`&mut`인가 `&`인가, member). lower bound끼리는 생성자가 다르면 mismatch이므로, 노드의 생성자는 lower bound 하나만 정해져도 안다. 나머지는 lower bound가 모두 정해져야 안다. (함수)
- **[정해짐]** adjustment 노드는 receiver의 생성자만 읽는다. 묻는 것은 receiver가 reference인가 하나다. "그대로"는 receiver의 생성자가 parameter의 생성자와 같을 때, 곧 두 head가 join될 때 맞는다. `&mut`인가 `&`인가는 읽지 않고, 그 차이는 고른 뒤에 인자 넘기기가 본다. 노드는 생성자를 주는 lower bound 하나를 기다릴 뿐 receiver의 결정을 기다리지 않는다. (함수)
- **[정해짐]** "lower bound가 없다"는 생성자를 주는 lower bound가 없다는 뜻이다. `let x; x = x.clone();`의 `x`는 lower bound가 그 호출의 결과뿐이고 그 결과는 `x`에서 돌아온 것이라, lower bound가 없다. `let mut x = make(); x = x.clone();`에서 노드는 `make()`가 준 `Vec`을 읽고 `clone`의 결과는 기다리지 않는다. 결과의 생성자가 `Vec`과 다르면 `x`가 mismatch로 거절된다. (함수)
- **[미정]** `!`인 lower bound는 어떤 head와도 join되므로 생성자를 주지 않는 것으로 친다(확인받지 않음).
- **[미정]** 입력이 되는 "receiver의 head"가 다른 절차(후보 고르기, lambda 호출)의 결과에 달린 프로그램을 받아들이는가?

### 4.2 `x.f`의 auto-deref

- **[정해짐]** 4.1과 같은 adjustment 노드 하나로 푼다. (함수)
- **[정해짐]** 대안은 그대로(`x.f`)와 deref(`(*x).f`)이고, upper bound는 field `f`를 가진 타입이다(reference가 아니다). `x`에 lower bound가 있으면 head를 읽어, reference면 deref하고 target에서 다시 묻고, 아니면 그대로다. `x`에 lower bound가 없으면 기다리지 않고 그대로다. (함수)
- **[정해짐]** `let x = parse_json(..); x.field`는 `x`에 lower bound가 없어 그대로이고 통과한다. `x`가 reference라는 것이 upper bound에서만 오면(`let x; h(x); x.f;`에서 `h(&S)`) 거절한다. `(*x).f`라고 쓰면 통과한다. (함수)

### 4.3 coercion과 conversion

- **[정해짐]** 타입이 완전히 정해진 다음에 적용된다. (coercion과 conversion)
- **[정해짐]** coercion은 그 변환이 계속 만들어질 수 있는 꼴이고, conversion은 아니다. (`as _`)
- **[미정]** coercion의 목록과 각각의 조건.
- **[미정]** conversion의 조건. 목표 문서에는 "선언된 함수를 거치는 길이 정확히 하나"로 적혀 있다.
- **[미정]** 적용된 뒤 part끼리 무엇이 기록되는가.

### 4.4 후보가 여럿인 함수 고르기

- **[정해짐]** 닿는 순서는 exact, coercion, casting이다. (함수)
- **[정해짐]** 인자마다 먼저 닿는 후보가 다르면 어느 쪽으로도 결정되지 않는다. 모호한 것은 거절한다. (함수)
- **[정해짐]** 후보들의 목록이 인자의 upper bound가 된다. `pick(0)`에서 후보가 `pick(i32)`, `pick(String)`이면 `0`은 정해진다. (coercion과 conversion)
- **[미정]** 입력. 인자의 head만 보는가, reference면 target의 head까지 보는가? 결과가 쓰이는 곳도 보는가?
- **[미정]** 닿는 순서를 적용하는 때. 논의된 안: 모든 인자가 정해진 뒤에 한 번.
- **[정해짐]** 후보 고르기는 모든 인자에서 lower bound가 있는 자리와 literal의 domain을 읽어 맞지 않는 후보를 지운다. 하나가 남으면 그것이고, lower bound가 없는 인자와 결과는 그 후보에서 타입을 받는다. `pick2(0, y)`에서 `y: u8`이고 후보가 `(i32, i32)`, `(u8, u8)`이면 `0`은 `u8`이다. (함수)
- **[정해짐]** 인자 넘기기는 parameter에 생성자가 적힌 자리마다 인자의 생성자를 읽는다. 모두 같으면 인자가 parameter의 lower bound가 되고, 다른 자리가 있으면 conversion을 찾는다. exact인가 coercion인가는 관계를 바꾸지 않고, 타입이 다 정해진 뒤의 확인이다. (함수)
- **[정해짐]** 닿는 순서의 비교(exact인가 coercion인가)는 생성자만으로 되지 않고 인자의 head의 나머지가 필요하다. 그 인자의 lower bound에 이 호출의 결과가 있으면(`x = g(x)`에서 후보 `g(&mut A) -> &mut A`, `g(&A) -> &A`) 서로 기다린다. 이 경우의 거절은 따로 둔 규칙이 아니라 §3의 표에서 도출된다: 서로 기다리므로 SCC이고, 어느 후보도 확실히 안 되는 것이 아니라 여럿이 남으며, 여럿이 남으면 거절이다. 이 프로그램에는 실제로 해가 둘 있다. (풀이)

### 4.5 `e as _`

- **[정해짐]** `_`는 `f(T) -> T`인 identity 함수다. 그 타입의 모든 깊이에서 class를 둘로 나누고, 위에서 아래로 lower bound를 갖는다. `_`만 허용한다. (`as _`)
- **[정해짐]** 안쪽은 쓰이는 곳을 보지 않고 정해진다. `pick2(0 as _, y)`에서 `0`은 `i32`로 확정된다. (`as _`)

- **[정해짐]** `as _`는 따로 규칙이 필요하다. `identity(v: T) -> T { v }`와 같되, 결과 쪽의 bound가 인자 쪽으로 전파되지 않는다. (`as _`)
- **[정해짐]** `as`의 의도는 국소 추론을 미리 해서 타입을 정하는 것이다. `let a = Vec::new() as Vec<u8>;`는 `a`가 upper bound를 받기 전에 국소적으로 미리 정하겠다는 것이다. (`as _`)
- **[미정]** `as`의 규칙 전체. 따로 다시 정한다. 이 절의 앞 두 줄과 `ANSWERS.md`의 `let a; g(&a); h(&a as _);` 예는 다시 정할 대상이다. 논의된 안: type ascription으로 본다. 안쪽 식의 노드가 `as` 식의 노드의 lower bound이되, 안쪽은 `as` 식의 노드를 upper bound로 읽지 않는다. 적힌 타입은 안쪽에는 upper bound이고 `as` 식의 노드에는 텍스트가 쓴 head다.

### 4.6 `e?`

- **[정해짐]** desugar해서 푼다. (`as _`)
- **[미정]** desugar한 꼴. 목표 문서의 O25에 안이 있다.

### 4.7 context

- **[정해짐]** `@context = 0;`은 context 타입인 extern fn 파라미터에 `0`을 넣는 것과 같다. (context와 brand)

## 5. lambda

- **[정해짐]** lambda는 class들의 그래프를 다시 쓰는 메타 차원이다. scheme을 담는 그래프와 그것이 instantiate되는 그래프는 서로 다른 것이다. (lambda)
- **[정해짐]** 2 phase로 instantiate된다. (lambda)
- **[정해짐]** instantiate는 호출에서 한다. extern fn도 같다. (함수)
- **[정해짐]** 값을 따라 자기 자신에 닿는 재귀는 거절해도 된다. 받아들이는 범위가 좁은 것은 상관없다. (풀이)
- **[미정]** 본문 중 어디까지를 바깥과 함께 풀고, 어디부터를 scheme으로 남기는가. 논의된 안: 바깥이 의존하는 부분만 함께 푼다(부분 평가).
- **[미정]** scheme을 굳히는 조건. 논의된 안: 남는 부분과 이어진 바깥의 class가 전부 결정되었을 때.
- **[미정]** 이름으로 자기 자신에 닿는 재귀. 논의된 안: 사본을 만들지 않고 그 본문의 파라미터와 결과에 잇는다(단형 재귀).
- **[미정]** 한 번도 불리지 않는 lambda의 본문을 검사하는가.
- **[미정]** 만나는 lambda. 예전 답은 "교집합으로 합쳐진다"이다.
- **[미정]** `ANSWERS.md`의 lambda 절에 있는 예전 답과 예들 가운데 어느 것이 유효한가.

## 6. 거절

- **[정해짐]** 결정 중의 거절: 가능한 것이 하나도 남지 않으면 거절이고, 둘 이상 남으면 거절이다. (풀이)
- **[정해짐]** 거절은 원인이 겹치는 것이 맞다. (함수)
- **[정해짐]** scope는 거절에만 쓰인다. brand가 자기 scope 밖으로 나가면 거절한다. (context와 brand)
- **[정해짐]** 자기 자신이 part인 노드에는 유한한 타입이 없다. join은 합칠 때마다 커지므로 lower bound인 쪽은 upper인 쪽보다 깊지 않고, part는 그것을 가진 노드보다 반드시 얕다. 그래서 "lower bound다"와 "part다"를 이어 따라가 자기에게 돌아오는 순환 위에는 유한한 타입이 없다. `x = Some(x)`가 그렇다: `Some(x)`는 `x`의 lower bound이고, `x`는 그 payload의 lower bound이고, payload는 `Some(x)`의 part다. `Some`은 노드가 아니라 part의 key다. (풀이)
- **[미정]** 그 순환을 찾는 방법. 논의된 안: 순환 위의 노드를 실제로 합치지는 않고, "합쳐 보면 노드가 자기 part가 되는가"를 질의한다. 곧 "lower bound다"와 "part다"를 간선으로 하는 그래프의 SCC 안에 part 간선이 있는가다. SCC 안에 part 간선이 없으면 서로의 lower bound이므로 한 노드이고(§2의 5), 있으면 거절이다. 질의는 fixpoint에 닿았을 때 먼저 하고, 그다음에 규칙대로 푼다. 그러면 질의를 통과한 그래프를 규칙대로 풀었는데 풀리지 않는 것이 있으면 버그다. 노드가 정해진 뒤에 새로 생기는 관계가 순환을 닫을 수 있으므로, 질의는 첫 fixpoint에서 한 번이 아니라 fixpoint에 닿을 때마다 한다. 타입이 끝까지 정해진 노드는 그런 순환 위에 있을 수 없으므로 질의에서 빠진다. head만 정해지고 part가 아직인 노드는 빠지지 않는다. 전체 비용을 O(n)에 가깝게 하려면 이 그래프의 SCC를 store 안에서 점진적으로 유지해야 한다(기다림의 그래프와는 lower bound 간선의 방향이 반대다). 모델에서는 fixpoint마다 `snapshot` 위에서 계산해도 된다.
- **[미정]** 다 풀린 뒤의 거절의 목록. 논의된 안: 자기 자신의 part인 class(무한 타입), brand의 escape.
- **[미정]** 거절이 이름하는 것. 무엇을 원인으로 보고하는가?
