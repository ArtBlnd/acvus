# 타입 시스템의 정의 (초안)

정의는 모델(`src/`)이다. 이 문서는 모델에 넣을 결정 가운데 도메인의 것만 뽑아 적은 것이고, 세션이 바뀌어도 그 결정을 잇기 위한 기록이다. 정의는 아직 완성되지 않았다.

- **[정해짐]** 은 받은 답이다. 끝의 괄호는 그 답이 있는 `ANSWERS.md`의 절이다.
- **[미정]** 은 아직 정하지 않았거나 확인하지 않은 것이다. 논의에서 나온 안은 "논의된 안"으로만 적는다.
- **[보류]** 는 정했지만 모델에는 당장 구현하지 않기로 한 것이다. 모델이 그 대신 무엇을 하는지와, 그래서 정의와 달라지는 프로그램을 함께 적는다.
- **근거** 는 그 문장이 다른 문장에서 따라 나올 때, 전제가 되는 문장이다.

한 문장은 한 가지를 말하고, 한 가지는 한 곳에만 적는다. 정의는 §1에만 있고, 규칙은 그 규칙의 절에만 있다. 다른 절은 절 번호로 가리킨다.

`docs/transparency-constraint-type-system.md`는 정의가 아니라 목표를 적어 둔 것이다. 어긋나면 이 문서와 `ANSWERS.md`가 우선한다.

## 1. 용어

### 1.1 타입과 순서

| 용어 | 뜻 |
|---|---|
| 타입 | head 하나와, head의 key마다 있는 part로 이루어진 것. |
| head | 타입에서 part를 뺀 것. 타입을 트리로 보면 그 root다. 생성자와 나머지로 나뉜다. |
| 생성자 | head의 두 성분 가운데 하나. head가 어느 semilattice에 속하는가를 가른다(§3). reference, `Vec`, object, `u8`. |
| head의 나머지 | head의 다른 성분. 그 생성자의 semilattice의 원소다(§3). reference가 `&mut`인가 `&`인가, object의 field, 함수 값의 closure, `Error`의 variant. |
| member | head의 나머지의 원소 하나. object의 field, 함수 값의 closure, `Error`의 variant. |
| part | head의 key 하나에 있는 타입. `&T`의 part는 `T`다. `Option<T>`의 part는 `T`이고 그 key는 `Some`의 payload다. variant는 key이고 노드가 아니다. |
| 깊이 | 타입을 트리로 볼 때의 높이. |
| join | 두 head의 최소 상계. |
| parametric | 생성자가 part에 대해 parametric하다는 것은, part의 타입에 따라 갈리는 정의가 없다는 것이다(parametricity). |
| transparent | 언어가 정의한 생성자. part에 대해 parametric하다. |
| opaque | parametric하다는 보장이 없는 생성자. part의 타입에 따라 갈리는 정의(특수화된 impl, associated type)가 있을 수 있다. Haskell의 nominal role에 해당한다. |

### 1.2 그래프

| 용어 | 뜻 |
|---|---|
| 노드 | type variable 하나. head가 정해질 대상이다. store의 class다. |
| lower bound | 노드 사이의 관계. "A는 B의 lower bound다"는 두 성분으로 이루어진다: A와 B는 생성자 하나를 함께 갖는다. 그리고 B의 head의 나머지는 A의 head의 나머지의 상계다(§4). |
| upper bound | A를 lower bound로 갖는 노드, 또는 A가 인자인 호출의 그 자리의 parameter. |
| domain | 노드의 타입이 속해야 하는 집합. |
| 대안을 고르는 노드 | 유한한 대안 가운데 하나가 정해지는 노드. 대안마다 조건이 있고, 조건은 다른 노드의 결정이나 생성자에 대한 술어이고, 대안의 집합에서 {참, 거짓}으로 가는 부분 사상을 이룬다: 조건이 이름하는 것이 정해진 대안에서만 값이 있다. 이 노드의 결정은 조건의 값이 거짓이 아닌 대안의 집합의 함수다(§5.7, §5.8). 정해진 대안이 관계를 기록한다. |
| SCC | 그래프의 강연결 요소. 어느 그래프의 것인지는 쓸 때마다 적는다. |

### 1.3 풀이

| 용어 | 뜻 |
|---|---|
| 풀이 | 노드와 관계에 §5와 §6의 규칙을 fixpoint까지 되풀이해 적용하는 것. |
| 결정 | 노드에 기록된 것(lower bound의 head들, upper bound의 head들, domain)에서 head 또는 거절로 가는 전함수의 값(§5.1). 노드마다 한 번이고 바뀌지 않는다. |
| 완전히 결정된 | 노드가 결정되었고, 그 part도 모두 완전히 결정되었다는 것. |
| 의존 | "N은 M에 의존한다"는 N을 정하려면 M이 먼저 정해져야 한다는 것이다. "M의 생성자에 의존한다"는 M의 생성자만 정해지면 된다는 것이다. |
| 생성자를 갖는다 | 노드가 생성자를 갖는다는 것은, lower bound 관계로 이어진 노드들이 함께 갖는 생성자(§4)가 적혀 있다는 것이다. 관계의 방향은 따지지 않는다. |
| fixpoint | 지금 있는 노드와 관계에서 더 기록할 관계가 없는 상태. |
| 대입 가능하다 | 타입과 그 upper bound 사이에 exact, coercion, conversion 가운데 하나가 성립한다는 것(assignable). |
| 등급 | exact, coercion, conversion의 순서. exact가 가장 높다. |
| exact, coercion, conversion | 대입 가능한 세 가지 방법. exact는 타입이 같은 것이다. coercion은 언어가 정한 변환이고 모든 `T`에 대해 성립하는 규칙의 꼴이다(`&mut T`에서 `&T`). conversion은 선언된 함수를 거치는 변환이다(`as_slice`). |

### 1.4 호출, lambda, 선언

| 용어 | 뜻 |
|---|---|
| 본문 | `fn`, method, lambda에서 parameter 뒤에 적힌 식, 그리고 script와 template의 텍스트 전체. |
| 호출 | 식 `f(a, ..)`, `x.f(a, ..)`, 그리고 연산자 식. |
| 후보 | 한 이름에 대해 있는 signature 하나. 한 이름에 후보가 여럿일 수 있다. |
| 대응하는 노드 | parameter의 타입에서 key들의 열을 따라 이르는 노드에 대해, 인자의 타입에서 같은 열을 따라 이르는 노드. |
| hole | 선언의 type parameter가 호출에서 갖는 노드. head가 적히지 않았다. |
| type parameter | 선언에 적힌 `T`. 호출에서는 hole이고, 본문만의 풀이에서는 rigid한 타입이다. |
| 선언 | extern fn, extern 타입, context의 선언과 struct의 선언, `fn`과 method의 signature. 타입이 적힌다(§8). |
| signature | 함수의 선언. type parameter, parameter의 타입, 결과의 타입, bound로 이루어진다. |
| `return` | `return e`는 타입이 `R -> !`인 함수의 호출이고 `e`가 그 인자다(return continuation). `R`은 그 본문의 결과 타입이다. 본문의 마지막 식도 그 함수의 인자다(§6). |
| 본문의 결과 노드 | `return`의 parameter의 노드. 결과 타입이 선언에 적혀 있으면 그 타입이 적힌 노드이고, 적혀 있지 않거나 `_`이면 hole이다. template에서는 instance마다 하나다. |
| 함수 값 | lambda 식의 타입. head의 나머지는 closure의 집합이다. |
| 함수 타입 | 선언에 `Fn(A) -> B`로 적는 타입. parameter와 결과가 part다. |
| closure | lambda의 텍스트와 그것이 capture한 노드의 쌍. 함수 값의 head의 member다. |
| template | lambda의 본문의 노드와 관계의 그래프. 결정이 없다. 타입 이론의 constrained type scheme이다. |
| instantiate | template의 그래프에서 호출이 있는 그래프로 가는, 관계를 보존하는 사상. 일반화되는 노드의 상은 서로 다른 새 노드이고, capture한 노드의 상은 자기 자신이다. 일반화되는 노드의 상들이 instance다. |
| 본문의 그래프 | 본문의 식, part, hole의 노드와 본문의 대안을 고르는 노드를 정점으로, 본문이 기록하는 관계를 간선으로 하는 그래프. 간선에 방향은 없다. lambda 식의 노드는 그 lambda가 capture한 노드와 이어져 있다. capture한 노드는 lambda가 적힌 그래프의 노드라 정점이 아니다. |
| 일반화되는 노드 | 본문의 그래프에서 그 lambda의 parameter의 노드와 같은 연결 요소에 있는 노드. |
| bound를 받는 capture | template 안에 그 capture와 일반화되는 노드 사이의 관계가 있는 capture. `\|x\| last = Some(x)`의 `last`는 받고, `\|y\| f(y)`의 `f`는 callee일 뿐이라 받지 않는다. |
| bound | `where` 절에 적힌 요구. 꼴은 있어야 하는 함수의 signature다. |
| rigid한 타입 | 본문만의 풀이에서 type parameter가 갖는 타입. 다른 어떤 타입과도 같지 않고, 그 타입에 대한 후보는 bound에 적힌 것뿐이다(rigid type variable, skolem). |
| 본문만의 풀이 | `fn`이나 method의 본문이 기록한 관계와 선언만으로 하는 풀이. 그 함수의 호출이 기록하는 관계는 들어 있지 않다. |
| `_`를 채운다 | 선언의 `_`에 본문만의 풀이에서 정해진 타입을 대입하는 것(substitution). |
| 묶음 | 선언에 `_`가 있고, 호출을 따라 서로에 또는 자기 자신에 이르는 `fn`과 method들(binding group). |
| 요구 | bound 하나의 type parameter를 호출에서 정해진 타입으로 바꾼 것. 이름과 인자 타입으로 이루어지고, 둘이 같으면 같은 요구다. |

### 1.5 판정

| 용어 | 뜻 |
|---|---|
| 통과, 거절 | 타입 시스템이 프로그램에 내리는 두 판정. 거절에는 위치와 원인이 있다(§11). |

### 1.6 받은 말과의 대응

| 용어 | 뜻 |
|---|---|
| 받은 말과의 대응 | join 관계 = lower bound 관계. 닿는다 = 대입 가능하다. 닿는 순서 = 등급. casting = conversion. structural = transparent. generic은 invariant다 = extern 타입은 opaque다(§5.2). LUB는 없다 = upper bound의 head들은 join되지 않는다(§5.1). 겉이 먼저 = part는 그것을 가진 노드에 의존한다(§5.3). 구조는 순환할 수 있고 한 번에 정해진다 = 서로 의존하는 노드들을 SCC로 한 번에 정한다(§5.4). 2 phase로 instantiate된다 = template이 있고, 호출마다 instantiate한다(§7). 그 cast가 계속 만들어질 수 있는 꼴 = 모든 `T`에 대해 성립하는 규칙의 꼴(coercion). 굳히기 = generalization. 교집합으로 합쳐진다 = 함수 값의 join과, member마다의 instantiate(§3, §7). |

## 2. 요구

- **[정해짐]** 이 타입 시스템은 한 질문에서 도출한 것이다: 타입 주석이 없으면서 에러 위치가 정확한 타입 시스템은 무엇이 되어야 하는가. (풀이)
- **[정해짐]** 더 추상적인 목표는 Python과 비슷한 경험을 주면서 완전한 강타입인 언어다. 글루 언어이고, 일반 언어인 척하지 않는다. 이것은 철학이고 금지가 아니다: 도메인의 개념은 언어 안에서 만든다. (목표)
- **[정해짐]** borrowck, initck, exhaustiveness는 범위 밖이다. 값에 어떤 field가 실제로 있는가, 그 타입의 값을 만들 수 있는가는 initck의 범위다. (reference, 풀이)
- **[정해짐]** reference는 "빌렸는데 공유하는가, 공유하지 않는가, 아니면 소유했는가"뿐이다. 포인터의 의미가 없다. (reference)
- **[정해짐]** 되돌리지 않는다. 되돌리면 종료의 문제가 된다. 그래서 탐색하지 않는다: 대안을 가정해 그 결과를 따져 보는 것은 되돌리는 것이고, 가능한 조합을 모두 구하는 것은 SAT이다. (풀이)
- **[정해짐]** 텍스트의 순서에 의존하지 않는다. `let x = parse_json(...); x.field` 뒤에 `x`의 타입을 알려 주는 문장이 오는 프로그램은 통과한다. (풀이)
- **[정해짐]** 해가 하나뿐인데도 거절되는 프로그램이 있어도 된다. (풀이)
  - 그래서 규칙을 더 거절하는 쪽으로 잡는 것은 허용된다. 아래에서 "더 거절할 뿐이다"라고 적은 선택은 이 뜻에서 안전하다.

## 3. 타입과 순서

- **[정해짐]** 타입은 유한하다. part가 없는 타입에서 끝난다. (풀이)
- **[정해짐]** head의 순서는 structural subtyping이다. head는 생성자와 나머지의 쌍이고, 생성자마다 그 나머지들의 join-semilattice가 하나 있다. 전체 순서는 그 semilattice들의 separated sum이다: 서로 다른 semilattice의 원소는 비교되지 않고, `!`는 모든 원소의 아래다. (풀이, lambda)

  | 생성자 | 나머지의 semilattice | join |
  |---|---|---|
  | reference | `&mut`이 `&` 아래다 | `&mut`과 `&`는 `&` |
  | object | field의 집합 | field의 합집합 |
  | 함수 값 | closure의 집합 | closure의 합집합 |
  | `Error` | variant의 집합 | variant의 합집합 |
  | 나머지가 없는 생성자(`u8`, `Vec`) | 한 점 | 자기 자신 |

  - 받은 말: structural subtyping은 처음부터 의도한 것이다.
  - 따라 나오는 것: 생성자가 다른 두 head에는 join이 없다. 생성자가 같으면 join은 그 semilattice 안에서 정해진다. `!`와 h의 join은 h다.
  - 일반적인 structural subtyping과 다른 곳은 셋이다. 순서가 있는 두 타입이 함께 갖는 것이 타입 전체의 모양이 아니라 head의 생성자 하나다(part끼리는 §5.2로 따로 이어진다). `!`는 생성자가 없는 가장 작은 원소다. 순서는 lower bound의 join에만 쓰인다(§5.1).

## 4. 그래프

- **[정해짐]** 식, part, hole은 각각 노드다. hole이 있는 타입과 part가 있는 타입은 같은 꼴이다. parameter `&[U]`는 `&` 노드, slice 노드, `U` 노드 셋이다. (풀이)
- **[정해짐]** 노드 사이의 관계는 셋이다: 다른 노드의 part다, 다른 노드의 lower bound다, 같은 노드다. `let r = if c { &mut x } else { &y };`에서 `&mut x`는 head가 `&mut`이고 part가 `x`이며, `&mut x`와 `&y`는 `r`의 lower bound다. (풀이)
- **[정해짐]** lower bound 관계는 두 성분으로 이루어진다. §3의 순서의 모양 그대로다. (풀이)

  | 성분 | A와 B 사이 | 종류 |
  |---|---|---|
  | 생성자 | 하나를 함께 갖는다 | 동치 |
  | head의 나머지 | A의 것이 B의 것 아래다 | 순서 |

  - 생성자는 노드의 집합을 lower bound 관계가 생성하는 동치 관계로 나눈 몫 위의 사상이다. "함께 갖는다"는 두 노드가 그 몫의 같은 원소에 든다는 것이다. 텍스트가 그 원소의 어느 노드에 head를 적으면 그 head의 생성자가 그 원소의 생성자다. `as`의 O가 그 원소에 있으면 I의 정해진 head의 생성자도 그렇다(§10). `!`는 생성자를 정하지 않는다.
  - 따라 나오는 것: 노드가 생성자를 갖는가(§1.3)에는 방향이 없다. 서로 다른 생성자가 둘 적히면 mismatch이고, 거절의 위치는 그 둘을 lower bound로 갖는 노드다(§11). 1단계의 join(§5.1)이 다루는 것은 나머지뿐이다.
  - 이 관계가 아닌 것이 둘 있다: head가 적힌 parameter가 인자의 upper bound인 것(§6.3)과, `as`의 I와 O 사이(§10). 그 노드들은 생성자를 함께 갖지 않고, 인자는 parameter의 lower bound가 아니다. 그 사이에 있는 것은 대입 가능이고, 대입 가능한 두 타입은 생성자가 다를 수 있다.

  | 프로그램 | 결과 |
  |---|---|
  | `let x; let y = x; y = make_ref(); x.f();`, `make_ref() -> &A`, `f(&A)` | `x`는 `y`와 함께 reference를 갖는다. adjustment는 "그대로"이고 통과한다 |
  | `let x; h(x); x.f;`, `h(&S)` | `x`는 생성자를 갖지 않는다. `&S`는 적힌 parameter다. 거절(§6.2) |
  | `let x; let o = x as _; o = make_ref(); x.f();` | `x`는 생성자를 갖지 않는다. `f(&x)`이고 `x`는 `A`다. `o`의 lower bound가 `A`와 `&A`라 거절 |

- **[정해짐]** 관계는 텍스트만으로 기록되거나, 대안을 고르는 노드(§5.8)나 노드(§5.2)가 정해진 뒤에 기록되거나, instance(§7)가 기록한다. (풀이, lambda)
- **[정해짐]** 노드의 domain은 그 노드에 기록된 domain들의 교집합이고, 기록된 것이 없으면 모든 타입이다. 교집합이 비면 거절이다(empty domain). 정해지는 타입은 domain 안이어야 하고 fallback도 그렇다. (풀이)
- **[정해짐]** domain을 기록하는 것은 둘이다. (풀이, context와 brand)

  | 기록하는 것 | 기록되는 domain |
  |---|---|
  | suffix 없는 literal | 그 literal이 가질 수 있는 타입들. Rust의 `{integer}`와 같고, lower bound가 아니다. |
  | brand part인 노드(extern 타입의 brand part)가 속한 scope | 그 scope에서 보이는 brand들. 곧 그 scope가 brand의 scope 안에 있는 brand 전부다. |

## 5. 풀이

### 5.1 노드 하나의 결정

- **[정해짐]** 노드는 순서가 있는 세 단계로 정해진다. 교집합이 아니다. 단계마다 결과는 셋 중 하나다: 하나로 정해질 수 있으면 정한다. 하나로 정해질 수 없으면 거절한다. 그 단계의 입력이 없으면 다음 단계로 간다. (풀이, coercion과 conversion)

  | 단계 | 입력 | 정한다 | 거절한다 | 다음 단계로 |
  |---|---|---|---|---|
  | 1 | lower bound의 head들 | join이 있고, `!`가 아니며, domain 안이다 | join이 없다. 또는 `!`가 아닌데 domain 밖이다 | join이 `!`다. lower bound가 없는 경우가 여기에 든다 |
  | 2 | upper bound의 head들 가운데 domain 안인 것 | 하나다 | 하나가 아니다 | upper bound가 없다 |
  | 3 | domain | domain의 fallback(`i32`, `f64`). 기록된 domain이 없으면 `!` | fallback이 domain 밖이다 | |

  - 1단계로 정해지는 노드는 upper bound에 의존하지 않는다.
  - `!`는 값이 없는 타입이고 join의 항등원이다(§3). 그래서 lower bound가 모두 `!`인 것과 lower bound가 없는 것은 같은 경우다. `let x = if c { 1 } else { return };`에서 `return`의 `!`는 1단계에서 아무것도 정하지 않고, `x`는 literal의 domain의 fallback인 `i32`다.
    - 받은 말: `i32`와 `!`의 join은 `i32`여야 한다. `!`는 공집합이고, 그렇지 않으면 never type을 둘 이유가 없다.
  - `pick(0)`에서 후보가 `(i32)`, `(u8)`이면 `0`은 upper bound가 둘이라 2단계에서 거절이고, 3단계로 가지 않는다. (fallback)

- **[정해짐]** 노드의 head는 lower bound들의 head의 join이다. coercion이 아니다. join이 없으면 type mismatch다. (풀이)
  - 근거(한 번에 결정된다): join은 두 head에 대해 하나이거나 없고, 교환과 결합이 성립한다. 고를 것이 없으므로 되돌릴 일이 없다.
- **[정해짐]** head의 나머지는 lower bound가 모두 정해져야 정해진다. 생성자는 그렇지 않다: 이어진 노드들이 함께 갖는 것이라(§4), 그 가운데 하나에 적혀 있으면 정해져 있다. (함수)
- **[정해짐]** 2단계에서 upper bound의 head들은 join되지 않고 같아야 한다. `g(&mut u8)`과 `h(&u8)`의 인자이고 lower bound가 없는 노드는 거절이다. 이것은 head가 적힌 upper bound끼리의 규칙이다. head가 적히지 않은 upper bound와는 같은 노드다(§5.5). (풀이, coercion과 conversion)
- **[정해짐]** 2단계로 정해진 노드에는 coercion과 conversion이 적용되지 않는다. upper bound로 conversion되는 타입을 찾아 그 노드의 타입으로 정하지 않는다. `let a; g(&a); h(&a);`에서 `g(&[u8])`, `h(&Vec<u8>)`이면 `as_slice`가 있어도 `a`는 거절이다. (coercion과 conversion)

### 5.2 part끼리의 관계

- **[정해짐]** A가 B의 lower bound이거나 B가 A의 upper bound이면, A의 part와 B의 같은 key의 part는 B의 head에 따라 같은 방향의 관계이거나 같은 노드다. (풀이)

  | B의 head | part끼리 |
  |---|---|
  | `&`, tuple, array, slice, `Option`, `Result`, `Error`, enum, object | 같은 방향의 관계(covariant) |
  | `&mut` | 같은 노드(invariant) |
  | `Fn` | 같은 노드(invariant) |
  | extern 타입, struct | 같은 노드(opaque) |

  - 근거(transparent면 covariant다): object의 `x.t`는 `t`의 타입이 무엇이든 field 읽기이고, 언어가 정의한 것이라 다른 뜻을 가질 수 없다.
  - 근거(opaque): parametric하다는 보장이 없으면 `U = X`일 때의 impl이 따로 있을 수 있다. 그러면 `T<X>`와 `T<Y>` 사이의 관계는 `X`와 `Y`가 같은 타입일 때에만 성립한다. Rust에서 `T<X>`를 `T<Y>`로 transmute하는 것이 layout이 같아도 UB인 이유와 같다.
  - 근거(`&mut`): `&mut`인 reference를 거쳐 그 target에 값이 대입된다. `let mut a = &mut s1; let mut b = &s2; let r = if c { &mut a } else { &mut b }; *r = &s3;`에서 target이 covariant면 `r`의 target은 `&S`이고, `a`의 타입은 `&mut S`인데 `&S`인 값이 들어간다.
  - 근거(`Fn`): `Fn(&mut T)`인 함수 값을 `Fn(&T)`가 요구되는 곳에 쓰면, 호출의 인자는 `&`인데 그 함수의 parameter는 `&mut`이다. parameter는 covariant일 수 없다.
  - struct가 opaque인 것과 `Fn`의 결과까지 invariant인 것은 더 거절할 뿐이다(§2).
  - reference는 이 관계가 head의 나머지에 달려 있으므로, B의 결정이 필요하다(§5.3).

  | 프로그램 | 결과 |
  |---|---|
  | `if c { Some({x: 10u8}) } else { Some({x: 10u16, y: 10u8}) }` | `Option`과 object가 covariant라 두 `x`의 타입이 한 노드의 lower bound이고, `u8`과 `u16`은 mismatch |
  | `Vec<&mut A>`와 `Vec<&A>`가 한 노드의 lower bound다 | `Vec<T>`와 `Vec<U>`의 join은 `T`와 `U`가 같은 타입일 때만 있다. `&mut A`와 `&A`는 같은 타입이 아니므로 join이 없어 mismatch다. `&`로 join되지 않는다 |
  | `let a; g(&a);`, `g(&[u8])` | `[u8]`이 `a`의 upper bound이고 `a`는 `[u8]` |

### 5.3 의존

- **[정해짐]** 노드는 의존하는 것이 모두 정해진 뒤에, 그때의 bound로 정한다. 지금 가진 bound로 하나가 나온다고 해서 정하지 않는다. (풀이)
- **[정해짐]** 의존은 다음이 전부이고, 예외를 두지 않는다. (풀이, 함수, lambda)

  | 의존하는 것 | 의존하는 대상 | 근거 |
  |---|---|---|
  | 노드 | 자기 lower bound인 노드 | 1단계의 입력이다. |
  | lower bound인 노드가 없는 노드 | 자기 upper bound인 노드 | 2단계의 입력이다. |
  | 노드 | 자기에게 관계를 기록할 수 있는 것 | 그 노드가 먼저 정해지면, 뒤에 기록되는 관계와 맞지 않는 타입으로 정해질 수 있다. 관계를 기록하는 것은 대안을 고르는 노드(§5.8), instance(§7), 그리고 자기 lower bound의 part에 관계를 기록하는 노드의 결정(§5.2)이다. |
  | part | 그것을 가진 노드 | part끼리의 관계가 그 노드의 head에 달려 있다(§5.2). |
  | 대안을 고르는 노드 | 그 조건이 이름하는 노드의 생성자. 조건이 head의 나머지에 달려 있으면 그 노드의 결정 | 조건을 계산하려면 정해져 있어야 한다. 어느 조건이 무엇을 이름하는가는 §6에 있다. |

### 5.4 SCC

- **[정해짐]** 서로 의존하는 노드들은 의존의 SCC를 이루고, 한 번에 정한다. 노드가 여럿인 SCC는 다음 셋 가운데 하나이고, 셋 다 결정되거나 거절된다. (풀이)

  | SCC 안에 있는 것 | 처리 | 절 |
  |---|---|---|
  | lower bound 관계뿐 | 그 노드들은 같은 노드다 | §5.5 |
  | part 간선을 지나는 순환 | 거절한다 | §5.6 |
  | 대안을 고르는 노드 | 조건의 값이 거짓이 아닌 대안의 집합으로 정한다 | §5.7 |

- **[정해짐]** 대안을 고르는 노드가 있는 SCC의 노드는 그 대안을 고르는 노드보다 먼저 fallback으로 정하지 않는다. 대안을 고르는 노드가 §5.7로 정해져 그 관계가 기록된 뒤에, 나머지 노드를 세 단계로 정한다. (fallback)
  - 근거: fallback은 노드를 정하는 셋째 단계이고(§5.1), 노드는 자기에게 관계를 기록할 수 있는 대안을 고르는 노드가 정해진 뒤에 정한다(§5.3).
  - `pick(0)`에 후보 `(i32)`, `(u8)`이 있을 때 fallback이 먼저면 `0`이 `i32`가 되고 `(u8)`의 조건이 거짓이 되어 통과한다. 받은 답은 거절이다(§5.1).

### 5.5 lower bound 관계뿐인 SCC

- **[정해짐]** 같은 노드인 경우는 둘이다. (풀이)

  | 경우 | 근거 | 예 | 결과 |
  |---|---|---|---|
  | 서로의 lower bound다 | 같은 타입이다. | `acc = id(acc)`, `id<T>: T -> T`. `acc`가 hole의, hole이 결과의, 결과가 `acc`의 lower bound다 | `acc`의 다른 bound로 정해진다 |
  | lower bound가 없는 노드 X와 그 upper bound B다 | X는 2단계로 정해지고 2단계는 upper bound의 head를 그대로 가지므로(§5.1), X의 head와 B의 head는 같다. | `let x; let b = if c { x } else { 0u8 };` | 둘 다 `u8` |
  | | | `let y; g(&y); let z = y;`, `g(&[u8])` | 둘 다 `[u8]` |
  | | | `let x; g(&x); let b = if c { x } else { make_vec() };`, `g(&[u8])`, `make_vec() -> Vec<u8>` | 둘 다 `Vec<u8>`. `g(&x)`는 `as_slice`로 대입 가능하다 |

  - X와 B 사이에는 정하는 순서가 없다. 둘째와 셋째 예는 순서가 있다면 서로 반대여야 한다.
  - 같은 노드이면 그 part도 같은 노드다. X의 part가 B의 part의 lower bound인 것보다 더 거절할 뿐이다(§2).

### 5.6 part 간선을 지나는 순환

이 절의 그래프는 "A는 B의 lower bound다"와 "P는 O의 part다"를 간선으로 한다. 의존의 그래프와는 lower bound 간선의 방향이 반대다.

- **[정해짐]** 이 그래프에서 part 간선을 지나는 순환 위에는 유한한 타입이 없다. `x = Some(x)`가 그렇다: `Some(x)`는 `x`의 lower bound이고, `x`는 그 payload의 lower bound이고, payload는 `Some(x)`의 part다. (풀이)
  - 근거: A가 B의 lower bound이면 깊이(A) ≤ 깊이(B)다(a ≤ a ⊔ b). P가 O의 part이면 깊이(P) < 깊이(O)다. 순환 위의 노드 N에 대해 깊이(N) < 깊이(N)이 되어 모순이다.
- **[정해짐]** 이 그래프의 SCC 안에 part 간선이 있으면 거절이다. 순환 위의 노드들은 같은 노드가 아니다. (풀이)
  - 근거(같은 노드가 아니다): 노드가 정해진 뒤에 기록된 관계로 순환이 생길 수 있고, 정해진 노드와 다른 노드 사이에는 "같은 노드다"가 기록되지 않는다.
- **[정해짐]** 질의는 fixpoint마다, 그 fixpoint의 결정보다 먼저 한다. (풀이)
  - 근거(먼저 한다): 순환이 있는 채로 결정을 이어 가면 part의 part가 끝없이 만들어져 종료하지 않는다.
  - 근거(매번 한다): `y = x; if let Some(p) = x {..} if let Some(q) = y {..} p = Some(q);`에서 "`p`는 `q`의 lower bound다"는 `x`와 `y`가 `Option`으로 정해진 뒤에 생기고, 그때 순환이 생긴다.
- **[정해짐]** 질의를 통과한 그래프에 규칙을 적용했는데 결정되지도 거절되지도 않는 노드가 있으면 버그다. (풀이)
- **[정해짐]** 전체 비용을 O(n)에 가깝게 하려면 이 그래프의 SCC를 store 안에서 점진적으로 유지해야 한다. 모델에서는 fixpoint마다 `snapshot` 위에서 계산해도 된다. (풀이)

### 5.7 대안을 고르는 노드가 있는 SCC

- **[정해짐]** SCC 안의 대안을 고르는 노드마다, 조건의 값이 거짓이 아닌 대안의 집합이 있다. 조건의 값은 그 조건이 이름하는 것 가운데 정해진 것만으로 정해지고, 그 밖의 추론으로는 정해지지 않는다. 그 집합의 원소가 하나인 노드는 그 대안으로 정해지고 그 관계가 기록되며(§4), SCC의 나머지 노드에는 그 관계가 기록된 뒤의 의존으로 §5.3~§5.7이 적용된다. 그런 노드가 없으면 거절이다. (풀이)

  `x = g(x)`에서 후보가 `g(&mut A) -> &mut A`, `g(&A) -> &A`이고 `x`에 다른 lower bound `&mut A`가 있는 경우가 이것이다.
  - 등급의 비교는 `x`의 결정에, `x`는 호출의 결과에 의존하므로 SCC다(§5.3).
  - 두 후보의 조건이 의존하는 `x`의 head의 나머지가 정해지지 않아 두 조건 모두 값이 없고, 조건의 값이 거짓이 아닌 대안이 둘이라 거절이다.
  - 이 프로그램에는 해가 둘 있다. 첫째 후보를 고르면 `x`는 `&mut A`이고, 둘째를 고르면 `x`는 `&A`다.
  - 두 후보가 모두 `&A`를 돌려주더라도 "결과는 `&`다"로 조건의 값을 정하지 않는다. 그 프로그램은 해가 하나여도 거절된다.

### 5.8 대안을 고르는 노드

- **[정해짐]** 조건이 성립하는 대안이 없으면 거절한다. 대안에 순서가 있으면(§6.2, §6.4) 조건이 성립하는 첫째를 고른다. 순서가 없으면(§6.3) 조건이 성립하는 대안이 하나여야 하고, 여럿이면 모호하므로 거절한다. (함수, 풀이)
- **[정해짐]** 이 노드가 기록하는 upper bound를 거치는 의존의 순환은 없다. 이 논증은 이 노드 하나만으로 성립한다. (함수, 풀이)
  - 근거: 이 노드가 upper bound를 기록하는 것은 생성자를 갖지 않는 노드뿐이고(§6.3, §6.4), 그런 노드에는 의존하지 않는다. 생성자를 갖는 노드에 대해서는 그 생성자가 적힌 노드 하나에 의존하고(§4), 적힌 head는 다른 것에 의존하지 않는다.
  - 근거(호출의 결과가 그 노드의 lower bound여도 순환이 아니다): 이 노드는 그 노드의 결정이 아니라, 함께 갖는 생성자가 적힌 노드 하나에 의존한다(§4).

  | 프로그램 | `x` |
  |---|---|
  | `let mut x = make(); x = x.clone();`, `make() -> Vec<u8>` | `make()`의 결과에서 생성자 `Vec`을 갖는다. 노드는 `clone`의 결과에 의존하지 않는다. 결과의 생성자가 `Vec`과 다르면 `x`가 mismatch다. |
  | `let x; x = x.clone();` | 생성자를 갖지 않는다. `x`와 이어진 노드는 그 호출의 결과뿐이고, 어디에도 head가 적혀 있지 않다. |

## 6. 호출

대안을 고르는 노드는 넷이다: receiver의 adjustment, auto-deref, 등급 고르기, 후보 고르기.

- **[정해짐]** 이 노드들의 조건은 receiver와 인자의 노드 가운데 생성자를 갖는 것의 생성자를 이름한다. 그 노드의 결정에 의존하면 그 노드와 서로 의존한다(§6.2의 근거). (풀이, 함수)
- **[정해짐]** `return e`는 타입이 `R -> !`인 함수의 호출이고, `e`가 그 인자다. 본문의 마지막 식도 그 함수의 인자다. `R`은 그 본문의 결과 타입이고, 선언에 적혀 있지 않거나 `_`이면 hole이다. (함수, 경계의 선언)
  - 따라 나오는 것: 적힌 결과 타입은 `return`의 인자의 upper bound다. upper bound의 둘째 경우(§1.2)이고, 따로 정한 것이 아니다. 결과 타입이 hole이면 인자들이 그 hole의 lower bound이고, hole은 그 join으로 정해진다(§6.4).
  - 따라 나오는 것: 결과 타입이 적힌 본문에서 대입 가능한가는 `return`마다 확인되고, 거절의 위치는 그 `return`이다. `return`들의 식을 먼저 join하지 않는다.

  | 프로그램 | 결과 |
  |---|---|
  | `fn one() -> u16 { 1 }` | `1`은 parameter `u16`의 인자다. `1`은 `u16` |
  | `fn one() -> _ { 1 }` | parameter가 hole이고 `1`이 그 lower bound다. upper bound가 없어 `i32`(§8.5) |

### 6.1 호출 하나

- **[정해짐]** 호출 하나가 한 단위다. receiver의 adjustment, 후보 고르기, 등급 고르기가 이 단위에 든다. 이 단위는 생성자를 갖는 인자의 노드에 의존한다. hole의 lower bound는 모든 인자의 대응하는 노드이고, hole은 그 join으로 정해진다. 이 단위가 관계를 기록하는 것은 생성자를 갖지 않는 인자의 노드와 결과다. hole이 없는 호출은 그런 lower bound가 없는 경우다. local type argument inference(Pierce & Turner)와 같은 꼴이다. (풀이)
  - 근거: 인자를 하나씩 적용하면 순서가 생긴다.

### 6.2 reference를 붙이거나 떼는 노드

- **[정해짐]** `x.f(..)`의 receiver와 `x.f`의 `x`에 노드가 하나씩 있고, 둘은 같은 꼴이다. (함수)

  | | receiver의 adjustment | auto-deref |
  |---|---|---|
  | 식 | `x.f(..)` | `x.f` |
  | upper bound | `f`의 첫 parameter의 head | field `f`를 가진 타입. reference가 아니다. |
  | 대안, 순서대로 | 그대로, `&mut x`, `&x` | 그대로, `*x` |
  | "그대로"의 조건, `x`가 생성자를 갖는다 | `x`의 생성자가 parameter의 생성자와 같다 | `x`의 생성자가 reference가 아니다 |
  | "그대로"의 조건, `x`가 생성자를 갖지 않는다 | upper bound가 reference가 아니다 | upper bound가 reference가 아니다. 곧 항상 성립한다. |
  | 나머지 대안의 조건 | 텍스트에 있는 head(`&mut`, `&`)가 parameter의 head와 같다 | `x`의 생성자가 reference다. 고른 뒤 target에 같은 규칙을 적용한다. |

  | 프로그램 | 결과 |
  |---|---|
  | `let x; x.f();`, `f(&[u8])` | `f(&x)`. `x`는 `[u8]` |
  | `x: &X`, `x.f()`, `f(&X)` | `f(x)` |
  | `let x; x.g();`, `g(A)` | `g(x)`. `x`는 `A` |
  | `a: A`, `a.f()`, `f(&A)`만 있다 | `&mut a`는 성립하지 않고 `&a`가 성립한다 |
  | `f(&mut A)`와 `f(&A)`가 있다 | 순서에 따라 `&mut` |
  | `let x = parse_json(..); x.field` | 그대로. 통과한다 |
  | `let x; h(x); x.f;`, `h(&S)` | 그대로가 골라지고, `x`의 upper bound `&S`와 맞지 않아 거절. `(*x).f`라고 쓰면 통과한다 |

- **[정해짐]** `1.plus(2)`는 `plus(1, 2)`와 동치다. adjustment의 대안이 정해진 뒤에는 풀어 쓴 호출과 완전히 같은 판정이다. (함수)
  - 근거(`x`의 결정에 의존하면 안 된다): `let x; x.f();`에서 노드가 `x`의 결정에 의존하면, `x`의 upper bound는 노드가 정해져야 기록되므로 서로 의존하고, 풀어 쓴 `f(&x)`와 다른 답이 된다.
- **[정해짐]** adjustment의 "그대로"는 `&mut`인가 `&`인가에 의존하지 않고, coercion으로 대입 가능한가도 조건에 넣지 않는다. 그 차이는 등급 고르기(§6.4)에서 확인된다. (함수)

### 6.3 후보가 여럿인 함수 고르기

- **[정해짐]** 후보들의 parameter 목록이 인자의 upper bound다. 조건은 생성자를 갖는 인자의 노드와 literal의 domain에 의존하고, 조건이 성립하는 후보가 하나여야 한다(§5.8). 그 후보의 parameter가 생성자를 갖지 않는 인자의 upper bound가 되고, 그 후보의 결과 타입이 호출의 타입이 된다. (함수, coercion과 conversion)

  | 프로그램 | 결과 |
  |---|---|
  | `pick(0)`, 후보 `(i32)`, `(String)` | `String`은 `0`의 domain 밖이라 `(String)`의 조건이 거짓이다. `0`은 `i32` |
  | `pick2(0, y)`, `y: u8`, 후보 `(i32, i32)`, `(u8, u8)` | `y`가 `u8`이라 `(i32, i32)`의 조건이 거짓이다. `0`은 `u8` |

- **[정해짐]** 후보의 조건은 "인자가 그 parameter에 대입 가능한가"다. 인자의 노드가 갖는 생성자와 parameter의 생성자 사이에 exact, coercion, conversion 가운데 하나가 성립할 수 있는가로 답한다. conversion의 적용은 인자가 완전히 결정된 뒤이지만(§6.4), 이 답은 생성자와 선언만의 함수라 그 전에 정해진다. (함수, coercion과 conversion)

  | 프로그램 | 결과 |
  |---|---|
  | `let mut acc = 0u8; acc = acc + 1;`, 후보 `(u8, u8) -> u8`, `(u16, u16) -> u16` | `acc`는 `0u8`과 함께 `u8`을 갖는다. `u8`과 `u16` 사이에는 셋 가운데 어느 것도 성립하지 않아 `(u16, u16)`의 조건이 거짓이다. 통과하고 `acc`는 `u8` |
  | `let a = make(); g(&a);`, `make() -> Vec<u8>`, 후보 `g(&[u8])`, `g(&String)` | `as_slice`가 있어 `g(&[u8])`의 조건이 참이고, `g(&String)`의 조건은 거짓이다. `&a`가 정해진 뒤에 `as_slice`가 적용된다 |

  - 받은 말: `acc`의 lower bound가 `u8`이니 `acc`는 `u8`이다.
  - 생성자라는 말이 필요한 것은 생성자가 head의 전부가 아닌 경우다. reference에는 나머지(`&mut`인가 `&`인가)가 있고, `u8`에는 나머지가 없다.
- **[정해짐]** 인자가 여러 후보에 대입 가능하면 등급이 높은 후보를 고른다. 인자마다 등급이 가장 높은 후보가 다르면 어느 쪽으로도 결정되지 않고 거절한다. (함수)
  - 등급의 비교가 인자의 결정에 의존하는 것은 후보들이 head의 나머지로 갈릴 때다(§5.3). exact인가 coercion인가는 head의 나머지에 달려 있다.
  - 생성자가 같은 후보와 conversion으로만 대입 가능한 후보 사이에서는 앞의 것이 등급이 높고, 이것은 생성자만으로 답해진다. `let mut x = make(); x = g(x);`에서 후보가 `g(Vec<u8>) -> Vec<u8>`, `g(&A) -> Vec<u8>`이고 `view: Vec<u8> -> &A`가 있으면 첫 후보가 골라지고 통과한다.
- **[정해짐]** 후보의 조건은 호출 결과의 upper bound에 의존하지 않는다. 결과 타입만 다른 후보들 가운데 고르는 일은 하지 않는다. hole로 적힌 결과(`parse<T>() -> T`)는 2단계로 정해진다. (함수)
  - 근거: 결과의 upper bound로 후보를 고르면 인자가 결과의 타입을 정하는 것과 반대 방향의 의존이 생기고, 에러의 위치가 정확하지 않게 된다(§2).
- **[정해짐]** §5.7에 해당하는 것은 등급을 비교하는 후보 고르기뿐이다. (풀이)

### 6.4 등급 고르기

- **[정해짐]** 대안은 등급의 순서다. (함수, `as _`)
- **[정해짐]** parameter의 노드마다, 인자의 대응하는 노드에 대해 다음과 같다. (함수, 풀이)

  | parameter의 노드 | 인자의 대응하는 노드 | |
  |---|---|---|
  | hole이다 | | 의존하지 않는다. 대응하는 노드가 hole의 lower bound다. |
  | 생성자가 적혀 있다 | 생성자를 갖는다 | 그 생성자에 의존한다. |
  | 생성자가 적혀 있다 | 생성자를 갖지 않는다 | 의존하지 않는다. parameter의 노드가 대응하는 노드의 upper bound다. |

  어느 줄에서나 parameter의 노드는 인자의 대응하는 노드의 upper bound이고(§6.3), part끼리의 관계는 §5.2를 따른다. 둘째 줄의 노드 가운데 생성자가 다른 것이 있고 coercion도 성립하지 않으면 conversion의 적용을 시도한다.

- **[정해짐]** exact인가 coercion인가는 기록되는 관계를 바꾸지 않는다. 타입이 다 정해진 뒤의 확인이다. (함수)
- **[정해짐]** conversion은 인자의 노드에서, 그 타입 전체에 적용한다. part에 생긴 upper bound(§5.2)에는 적용하지 않는다. conversion이 적용되면 parameter는 인자가 아니라 그 결과의 upper bound다. (풀이)
  - 근거: `as_slice: &Vec<T> -> &[T]`의 parameter는 `&`까지 포함한 타입이다. part인 `Vec<u8>`과 `[u8]`만 비교하면 대입 가능하지 않다.

  | 프로그램 | 결과 |
  |---|---|
  | `let a: Vec<u8>; g(&a);`, `g(&[u8])` | `&a`는 `&Vec<u8>`이고, `&a`에 `as_slice`를 적용한다 |
  | `let a: Vec<u8>; let n = first(&a);`, `first<U>: &[U] -> U` | `as_slice`를 적용한 `&[u8]`의 `u8`이 `U`의 lower bound이고 `n`은 `u8` |

  - 둘째 예에서 `U`의 lower bound는 등급 고르기가 정해져야 기록되므로, `U`는 그 등급 고르기에 의존한다(§5.3). `U`가 먼저 정해지면 `!`로 fallback하고, 뒤에 기록되는 `u8`과 다르다.

- **[정해짐]** conversion의 적용은 인자의 타입이 완전히 결정된 뒤에 시도한다. (coercion과 conversion)
  - 받은 말: coercion과 conversion은 타입이 다 정해지고 나서 apply를 시도하는 것이 전부다.
  - 그래서 conversion의 적용은 인자의 노드의 어느 깊이까지가 아니라 그 타입 전체의 결정에 의존한다. 선언된 함수의 parameter가 upper bound보다 깊이 적혀 있어도(`&Vec<u8> -> &str`) 같다.
- **[정해짐]** coercion은 다음이 전부다. (coercion과 conversion)

  | coercion | join의 순서(§3)와의 관계 |
  |---|---|
  | `&mut T`에서 `&T` | 같다 |
  | `!`에서 아무 타입 | 같다 |
  | enum이나 `Error`에서 variant가 더 많은 것으로 | 같다 |
  | 함수 값에서 closure가 더 많은 것으로 | 같다 |
  | 함수 값에서 함수 타입으로 | §8.7 |
  | `&[T; n]`에서 `&[T]`, `&mut [T; n]`에서 `&mut [T]` | 다르다. 양쪽의 생성자가 다르다 |
  | object에서 field가 더 적은 것으로 | 다르다. join은 field의 합집합이라 방향이 반대다 |

  - 받은 말: 마지막 줄이 join과 다른 것은 variance 때문이다.
- **[정해짐]** conversion은 선언된 함수 `S → T`이고, 여럿을 이은 것(`S → U → T`)도 conversion이다. 인자의 타입에서 parameter의 타입으로 가는 길이 정확히 하나여야 한다. (coercion과 conversion)

## 7. lambda

- **[정해짐]** lambda는 노드들의 그래프를 다시 사용하는 메타 차원이다. template의 그래프와 그것이 instantiate되는 그래프는 서로 다른 것이다. (lambda)
- **[정해짐]** instantiate는 호출에서 하고, extern fn도 같다. 일반화되는 노드는 instance마다 새 노드이고, capture한 노드는 instance마다 같은 노드다. (lambda, 함수)
  - constrained type scheme의 instantiate와 같다(HM(X)). instance의 관계는 template의 관계의 상이고 template에는 결정이 없으므로, generalize하는 조건이 따로 없고 capture의 결정에 의존하지 않는다. capture한 노드가 instance마다 같은 노드인 것은 "환경에 자유롭게 나타나는 변수는 일반화하지 않는다"와 같다.
- **[정해짐]** 본문의 노드 가운데 일반화되는 노드가 아닌 것은 lambda가 적힌 그래프에 한 번 있다. 그 노드들은 lambda 밖에 적힌 식의 노드와 같이 풀리고, 그 거절은 호출이 없어도 한 번 난다. (lambda)
  - 근거(본문의 그래프에 방향이 없다): 노드의 타입은 lower bound로도(1단계) upper bound로도(2단계) 정해진다.
  - 근거(일반화되는 노드를 어떻게 정의해도 더 거절할 뿐이다, §2): 일반화되지 않아도 되는 노드가 일반화되면 instance마다 따로 정해진다. 일반화되어야 할 노드가 일반화되지 않으면 모든 instance의 bound가 그 한 노드의 bound다. 이 정의가 정하는 것은 어느 프로그램이 통과하는가와 오류가 어디서 나는가다.
  - 일반화되는 노드와 관계로 이어진 노드는 모두 일반화되므로, 한 번 있는 본문의 노드는 instance와 관계가 없다. instance가 관계를 기록하는 instance 밖의 노드는 capture뿐이다.
  - 따라 나오는 것: parameter의 타입과 무관한 노드도 이어져 있으면 일반화된다. `let f = |x| { let k = 1; let y = x * scale; log(k); y };`에서 `k`, `1`, `log`의 호출은 한 번 있다. 본문이 `(y, k)`를 돌려주면 tuple이 `y`와 `k`를 part로 가져 `k`와 `1`도 일반화된다.
- **[정해짐]** 바깥 lambda의 일반화되는 노드를 capture한 안쪽 lambda의 식은 일반화되는 노드이고, 바깥의 instance마다 새 노드다. 그 노드는 그 instance의 노드를 capture한 새 closure다. (lambda)
  - 근거: `let outer = |x| { let inner = |y| x + y; inner(1) };`에서 `x`는 `outer`의 instance마다 다른 노드다. `inner`의 closure가 하나뿐이면 그것이 capture한 `x`가 어느 instance의 것인지 정할 수 없다.
- **[정해짐]** instance가 기록하는 관계는 capture한 노드의 bound가 된다. (lambda)
  - 근거: 타입 주석이 없으므로, instance의 관계가 capture의 bound가 아니면, closure 안에서만 쓰이는 변수에는 bound가 없다.
  - 따라 나오는 것: capture의 bound가 mismatch일 때 원인은 그 bound 전부다. 그리고 bound를 받는 capture는 callee의 head의 member에 그 closure가 있는 호출에 의존한다(§5.3). 그 호출의 instance가 그 capture에 관계를 기록하기 때문이다.
- **[보류]** bound를 받는 capture의 의존을 정확히 구현하지 않는다. 어느 호출의 callee에 그 closure가 있는지는 callee가 정해져야 알기 때문이다. 모델에서는 의존이 더 많다: bound를 받는 capture는 함수 값을 부르는 모든 호출에 의존한다. (lambda)
  - 근거(더 거절할 뿐이다, §2): 의존이 더 있으면 서로 의존하는 SCC가 더 있다. 그런 SCC는 lower bound 관계뿐인 SCC가 아니라서 그 노드들이 같은 노드가 아니고, 조건의 값이 거짓이 아닌 대안이 하나인 노드가 없어 거절된다(§5.7).
  - 정의와 달라지는 프로그램: `let mut handlers = Vec::new(); let add = |h| handlers.push(h); add(|x| x + 1); let h = handlers.first(); h(2);`. 정의로는 통과한다. `add`의 closure는 `h`의 member가 아니기 때문이다. 모델에서는 `handlers`의 원소가 `h(2)`에, `h(2)`가 `h`의 결정에, `h`가 그 원소에 의존해 거절된다.
  - 정의대로 구현할 때의 안: 별도의 분석(control-flow analysis)은 없다. 풀이가 하는 일을 한 번 더 구현하게 되기 때문이다. 함수 값의 member를 생성자처럼 lower bound마다 미리 정해지는 것으로 다룬다. 그렇게 해도 통과하던 프로그램이 거절로 바뀌지 않는다.
- **[정해짐]** member가 여럿인 callee를 부르는 호출은 member마다 instantiate하고, 인자는 instance마다 그 parameter의 lower bound다. 그래서 모든 member의 instance에서 거절되지 않는 인자만 통과하고, 어느 instance에서 거절되는 인자는 그 호출에서 거절된다. 두 closure의 결과는 호출 없이 비교되지 않는다. (lambda)
- **[정해짐]** 이름으로 자기 자신에 이르는 재귀는 단형 재귀다. 본문 안에서 자기 자신을 부르는 호출은 instantiate하지 않고, 그 본문의 parameter와 결과의 노드가 그 호출의 parameter와 결과다. Hindley-Milner에서 자기 binding group 안의 use가 일반화되지 않는 것과 같다. (lambda)
- **[정해짐]** 값을 따라 자기 자신에 이르는 재귀는 거절해도 된다. (풀이)

  | 프로그램 | 결과 |
  |---|---|
  | `let mut acc = 0u8; let add = \|x\| acc + x; acc = add(1);` | 통과. `acc`는 `u8`. `+`의 후보 고르기는 `acc`의 생성자에만 의존하고, 그 생성자는 `0u8`에 적혀 있다 |
  | `let mut out = Vec::new(); let push = \|x\| out.push(x); push(1u8);` | 통과. `out`은 `Vec<u8>` |
  | `let mut last = None; let remember = \|x\| last = Some(x); remember(1u8);` | `last`는 `Option<u8>` |
  | 위에 `remember(1u16)`을 더한다 | 거절. 원인은 `last`의 payload의 bound 전부 |
  | `let mut a = None; let f = \|\| a = Some(0u8);` | 부르지 않아도 `a`는 `Option<u8>` |
  | `let f = \|\| 1; take(f());`, `take(u16)` | 통과. `1`은 `u16` |
  | `let a = 1; let f = \|\| a; take(f());`, `take(u16)` | 통과. `a`는 `u16` |
  | `let f = \|\| 1; take16(f()); take32(f());` | 거절. `1`은 한 번 있는 노드다 |
  | `let h = if c { \|x\| x.to_u32().to_string() } else { \|x\| x.to_string() }; h(10u32); h(0f32);` | 첫째 통과, 둘째 거절 |
  | `let h = if c { \|x\| 0u8 } else { \|x\| "a" };` | 부르지 않으면 통과. 부르면 그 호출의 결과에서 mismatch |

## 8. 선언이 있는 것: struct, impl, fn

### 8.1 무엇을 적는가

- **[정해짐]** 타입을 적는가는 선언이 있는가로 갈린다. 선언에는 타입을 빠짐없이 적고, 본문만의 풀이에서 정해질 곳은 `_`로 적는다. "타입 주석이 없다"(§2)는 셋째 줄에 대한 말이다. (경계의 선언)

  | 종류 | 타입 | 방식 |
  |---|---|---|
  | extern fn, extern 타입, context | 전부 적는다 | 선언 |
  | struct, impl의 method, `fn` | 전부 적는다: type parameter, field와 parameter와 결과의 타입, `where` | 선언 |
  | lambda, script와 template의 본문, 지역 변수 | 적지 않는다 | 추론(§3~§7) |

  - 근거(일부만 적으면 남는 것): 안 적은 부분은 본문에서 나오므로 본문을 고치면 signature가 바뀌어 그 함수의 호출이 거절된다. 어디를 적어야 하는가가 프로그램의 다른 곳에 달린다(`order.qty()`는 `qty`가 하나뿐일 때만 안 적어도 된다). signature 전체가 선언에 적혀 있지 않다.

- **[미정]** 문법.

### 8.2 struct

- **[정해짐]** struct는 선언이 있는 opaque한 타입이다. struct의 part는 선언된 type parameter이고, type argument가 다른 두 값은 서로 다른 타입이다. (struct와 impl)

  `struct Point<X, Y> { x: X, y: Y }`이면 `Point::new(1u8, 2u8)`과 `Point::new("a", true)`는 둘 다 통과하고 타입이 다르다.

- **[정해짐]** 밖에서는 field가 보이지 않는다. `node.a`로 접근할 수 없다. "타입에 있다"는 타입이 같은가를 가른다는 뜻이고, 밖에서 보인다는 뜻이 아니다. (struct와 impl)
  - field를 이름으로 만들고 읽는 것이 그 struct의 impl block 안에서만 된다는 것은 목표 문서의 문장이고, 받은 답은 아니다.
- **[정해짐]** field의 타입에 자기 자신이 나오는 struct는 받아들인다. `struct Node<T> { value: T, next: Option<Node<T>> }`의 타입 `Node<u8>`은 유한하다. (struct와 impl)
  - 근거: 선언이 field의 타입을 적으므로 타입이 유한하고, 거절하려면 규칙이 따로 있어야 한다. 크기가 정해지는가는 범위 밖이다(§2). `let a; g(&a);`에서 `a`가 `[u8]`이 되는 것과 같은 처리다.

### 8.3 bound

- **[정해짐]** bound는 `where` 절에 적는다. signature의 집합에 이름을 붙이는 것은 줄임이고 뜻을 더하지 않는다. concept처럼 타입에 대한 술어를 따로 적는 꼴은 쓰지 않는다. (경계의 선언)
  - 근거(concept가 안 되는 이유): C++의 concept는 template의 호출만 검사하고 본문은 concept에 대해 검사하지 않는다. 본문을 고치면 호출이 거절되는 일이 남는다.
- **[정해짐]** `where`는 struct, impl block, `fn`에 붙는다. (경계의 선언)

  | 붙는 곳 | 무엇에 대한 bound인가 | 만족해야 하는 것 |
  |---|---|---|
  | struct | struct의 type parameter | 그 struct의 모든 값. 부르지 않는 method가 쓰는 것도 포함한다 |
  | impl block | struct의 type parameter와, 그 block의 method들의 type parameter | 그 block의 method의 호출 |
  | `fn` | 그 `fn`의 type parameter | 그 `fn`의 호출 |

- **[정해짐]** struct의 bound는 impl block에서도 요구된 것이어야 한다. (경계의 선언)
- **[정해짐]** struct의 bound는 impl block에 적어야 한다. 적지 않아도 요구된 것으로 보지 않는다. (경계의 선언)
  - 근거: 적지 않으면 그 bound의 signature가 본문만의 풀이에서 후보가 아니다. 본문이 그것을 부르거나 struct의 값을 만들면 후보가 없어 본문에서 거절된다. 규칙을 더하지 않아도 나온다.
  - 적지 않아도 요구된 것으로 보는 것(Rust의 implied bounds, RFC 2089)은 규칙을 하나 더하는 것이고, 나중에 더하면 통과하는 프로그램이 늘 뿐이다.
- **[정해짐]** bound로 적을 수 있는 것에는 제한이 둘 있다. bound의 결과 타입에는 제한이 없다. (경계의 선언)
  1. bound의 인자 타입 각각은 type parameter 하나(`T`), 그것에 reference를 붙인 것(`&T`, `&mut T`), type parameter가 전혀 없는 타입 가운데 하나다.
  2. bound의 인자 타입에 나오는 type parameter는 그 선언의 parameter의 타입에(어느 깊이에든) 나오는 것이다. method에서는 `self`도 parameter이고, struct의 선언에서는 struct의 type parameter가 그것이다.

  | 선언 | 판정 |
  |---|---|
  | `fn total<T>(xs: &Vec<T>) -> T where add(T, T) -> T` | 통과. `T`는 `xs`의 타입에 나온다 |
  | `fn f<T>(x: T) where f(Vec<T>) -> ()` | 제한 1을 어긴다. `f(u8)`가 `f(Vec<u8>)`를, 그것이 `f(Vec<Vec<u8>>)`를 요구한다 |
  | `fn chain<T, U>(x: T) where wrap(&T) -> U, chain(U) -> ()` | 제한 2를 어긴다. `U`는 `wrap`의 결과로만 정해지고, `wrap`이 `Vec<T>`를 돌려주면 서로 다른 요구가 끝없이 있다 |
  | `fn print_all<C, I, X>(c: &C) where iter(&C) -> I, next(&mut I) -> Option<X>, show(&X) -> String` | 제한 2를 어긴다. `I`와 `X`가 parameter의 타입에 나오지 않는다 |

  - 근거(확인이 끝난다): 호출에서 parameter의 타입에 나오는 type parameter는 인자의 타입의 part로 정해진다. 두 제한에 따라 bound가 요구하는 호출의 인자 타입은 그 part이거나, 거기에 reference를 붙인 것이거나, 선언에 적힌 type parameter 없는 타입이다. 고른 후보에도 같은 논증이 적용되므로, 어느 요구에서도 인자 타입은 처음 호출의 인자의 타입들의 part이거나 선언들에 적힌 타입이다. 그런 타입과 이름이 유한하므로 서로 다른 요구가 유한하다. §5.6의 깊이 논증과 같은 꼴이고, System O에서 종료를 보장하는 제한과 같은 종류다.
  - 따라 나오는 것: 넷째 줄처럼 한 bound의 결과 타입이 다른 bound의 인자 타입인 요구(Rust의 associated type에 대한 bound)를 적을 수 없다. 컨테이너와 순회를 일반적으로 다루는 코드는 host의 extern fn으로 적는다. 이 제한은 나중에 풀 수 있고, 풀면 통과하는 프로그램이 늘 뿐이다.
  - 받은 말: 함수의 값으로 전달되는 함수에 대한 제약은 어렵고, 거기가 진짜 고차다. bound로 적지 않는다.

- **[정해짐]** 호출에서 bound `f(A₁, …, Aₙ) -> R` 하나를 확인하는 것은 인자 타입이 `A₁ … Aₙ`인 `f`의 호출 하나를 확인하는 것이다. 후보는 인자로 고르고(§6.3), 고른 후보에 bound가 있으면 그것도 같은 방법으로 확인한다. 같은 요구는 한 번만 확인한다. (경계의 선언)
  - bound의 결과 타입은 인자가 정한다. 결과만 다른 후보들 가운데 고르지 않기 때문이다(§6.3).

### 8.4 본문의 검사

- **[정해짐]** `fn`과 method의 본문은 선언에 대해 검사한다. 본문에서 type parameter는 rigid한 타입이고, `where`의 signature는 그 타입에 대한 후보다. parameter는 적힌 타입을 갖고, 적힌 결과 타입은 `return`의 parameter다(§6). bound가 없는 type parameter가 타입인 값이 인자인 호출은 후보가 없어 본문에서 거절한다. (경계의 선언)
  - 근거(본문을 호출마다 다시 풀면 안 된다): 본문을 호출마다 instantiate해 풀면(§7의 방식) 본문 안의 후보 고르기가 그 호출의 타입으로 다시 정해진다. 후보가 `show<T>(&T)`와 `show(&Decimal)`일 때 `show(&self.qty)`는 rigid한 `Q`에 대해서는 앞의 것이 골라지고, `Q`가 `Decimal`인 값으로 다시 풀면 둘 다 맞는다. 선언도 본문도 그대로인데 호출에 따라 본문 안에서 거절된다.

### 8.5 `_`

- **[정해짐]** `fn`과 method의 선언에서 타입의 어느 곳에나 `_`를 적을 수 있다. 그곳의 타입은 본문만의 풀이에서 정해진다. (경계의 선언)
  - `_`인 곳의 노드 가운데, 본문만의 풀이에서 lower bound도 upper bound도 domain도 기록되지 않아 `!`로 fallback했을 노드는 hole이 된다.
  - 근거(hole이 되어야 한다): 그렇지 않으면 결과가 hole인 extern fn의 호출을 그대로 돌려주는 `fn`의 결과가 `!`다. serde 같은 것을 쓸 수 없다.
  - `_`를 적은 곳의 타입은 본문에 의존한다. 본문을 고치면 그곳의 타입이 바뀔 수 있다.

  | 선언과 본문 | `_`에 정해지는 타입 |
  |---|---|
  | `fn step(..) -> Result<OrderId, _>`, 본문에 `?`가 둘 | 두 오류를 variant로 갖는 `Error`(§10) |
  | `fn rename(&mut self, s: _) { self.symbol = s; }` | field의 선언에서 `Symbol` |
  | `fn pair(&self, x: _) -> _ { (x, self.qty) }` | `x`는 hole. `pair<X>(&Self, X) -> (X, Q)` |
  | `fn load(s: &str) -> _ { parse(s) }`, `parse<T>(&str) -> T` | hole. `load<T>(&str) -> T` |
  | `fn apply(&mut self, order: _) { self.add(order.qty()); }`, `qty`의 후보가 여럿 | 본문에서 거절. `order`에 생성자가 없어 조건이 성립하는 후보가 하나가 아니다(§5.8). 타입이나 bound를 적어야 한다 |

- **[정해짐]** `_`인 곳의 노드에 domain이 기록되어 있으면 hole이 되지 않고 그 domain의 fallback으로 정해진다. `fn one() -> _ { 1 }`은 `one() -> i32`다. (경계의 선언)
  - 근거(`i32`로 fallback한다): literal은 domain만 기록하고(§4), 결과 노드와 `1`의 노드는 같은 노드이며(§5.5), 본문만의 풀이에는 호출이 기록하는 upper bound가 없어 3단계로 간다(§5.1).
  - 근거(hole이 아니다): 선언에서 hole에 대해 적을 수 있는 것은 bound뿐이다. "정수 타입이어야 한다"는 타입에 대한 술어라 bound로 적을 수 없다.
- **[정해짐]** `_`의 노드의 lower bound가 함수 값이거나 `_`의 노드가 본문에서 호출의 callee이면, 그 `_`는 `Fn(_, ..) -> _`로 적힌 것과 같다. 안의 `_`도 본문만의 풀이에서 정해진다. (경계의 선언)
  - 근거(함수 값은 그대로 `_`를 채울 수 없다): closure가 capture한 노드는 본문의 노드이므로, 그 함수 값을 그 `fn` 밖에서 부르면 그 호출과 `fn`의 본문이 노드를 공유한다. 그 호출마다 lambda의 본문을 instantiate해 풀면 `fn`의 본문의 일부가 호출마다 다시 풀린다. 선언에 적을 수 있는 함수의 타입은 함수 타입뿐이다.

  | 본문 | `_` |
  |---|---|
  | `fn rule(&self) -> _ { \|t\| last(t) > self.entry }`, `last(&Ticker) -> Decimal` | `Fn(&Ticker) -> bool` |
  | `fn ident() -> _ { \|x\| x }` | `x`는 hole. `ident<X>() -> Fn(X) -> X`. `let f = ident(); f(1u8); f("a");`는 둘째 호출이 거절이다 |
  | `fn bad() -> _ { \|o\| o.qty() }`, `qty`의 후보가 여럿 | 본문에서 거절. 함수 타입을 적어야 한다 |
  | `fn step(.., decide: _) { .. create_order(ex, &self.symbol, decide(&t), self.qty) }` | `decide: Fn(&Ticker) -> Side`. 인자에서 `&Ticker`, `create_order`의 parameter에서 `Side` |

- **[정해짐]** 본문이 없는 선언(struct의 field, extern의 선언)에는 `_`를 적을 수 없다. 그곳의 타입을 정할 본문이 없다. (경계의 선언)

### 8.6 호출과 묶음

- **[정해짐]** 호출에서 `fn`과 method는 extern fn과 같다. hole이 새로 만들어지고, parameter가 인자의 upper bound가 되고, bound가 확인되고, 결과의 타입이 그 호출의 타입이 된다(§6). (경계의 선언)
- **[정해짐]** `fn`과 method의 호출은 `_`를 채운 선언만으로 관계를 기록한다. 호출과 본문은 노드를 공유하지 않고, 본문은 호출마다 다시 풀리지 않는다. (경계의 선언)
  - 근거: 노드를 공유하면 호출의 결과의 upper bound가 본문의 노드의 upper bound가 된다. `fn pick(&self, x: _) -> _ { log_u8(x); x }`를 `take16(p.pick(v))`로 쓰면 `x`의 upper bound가 `u8`과 `u16` 둘이 되고, 거절의 원인에 본문이 들어간다. `u16`은 호출의 결과의 upper bound이고, 본문의 노드의 upper bound가 아니다.
  - 본문이 `_`가 있는 다른 함수를 부르면 불리는 함수의 `_`를 먼저 채운다. 선언에 `_`가 없는 함수는 순서와 무관하다.
- **[정해짐]** 묶음의 함수들은 함께 푼다. 묶음 안의 호출은 hole을 새로 만들지 않고 불리는 함수의 parameter와 결과의 노드를 그대로 쓴다(§7의 단형 재귀와 같다). 묶음이 풀린 뒤에 `_`를 채운다. (경계의 선언)

  | 본문 | `_` |
  |---|---|
  | `fn count(n: u8) -> _ { if n == 0 { 0u8 } else { count(n - 1) } }` | 결과 노드의 lower bound가 `0u8`과 자기 자신이다. `u8` |
  | `fn is_even(n: u32) -> _ { if n == 0 { true } else { is_odd(n - 1) } }`와 `is_odd`의 대칭인 본문 | 두 결과 노드가 서로의 lower bound라 같은 노드이고(§5.5), lower bound는 `true`와 `false`다. 둘 다 `bool` |

### 8.7 함수 값과 함수 타입

- **[정해짐]** 함수 값인 노드의 upper bound가 `Fn(A) -> B`로 적힌 타입이면, 그 함수 값의 closure마다 본문을 한 번 instantiate한다. parameter는 `A`, 결과는 `B`다. 그 instance는 lambda가 적힌 곳의 풀이 안에서 함께 풀리고, capture에 관계를 기록하는 것은 §7과 같다. 타입 `Fn(A) -> B`에는 어느 closure인가가 없다. (경계의 선언)
  - 그런 upper bound는 호출의 parameter다: `fn`, method, extern fn의 선언에 적힌 parameter의 타입, 그리고 `return`의 parameter인 적힌 결과 타입(§6).
  - 따라 나오는 것: 타입이 `Fn(A) -> B`인 callee의 호출은 instantiate하지 않는다. 한 가지 타입으로만 부를 수 있다.

## 9. brand, scope, context

- **[정해짐]** brand는 branded type이다(Rust의 HRTB를 쓴 GhostCell). extern 타입의 part이고, 모든 extern 타입에 있는 것은 아니다. 중요한 것은 hole이 있고 그 hole에서 brand가 같은가다. (context와 brand)
- **[정해짐]** brand는 호출에서 만들어지고, 그 호출이 있는 scope에 속한다. brand는 생성자다. brand part인 노드의 domain은 §4에 있다. (context와 brand)
  - brand가 자기 scope 밖의 노드의 타입에 나타나면 거절이다(escape). 바깥 scope의 노드의 domain에는 안쪽에서 만든 brand가 없다. `let x; { let h = open(1); x = Some(h); }`에서 `open<B>: u8 -> Handle<; B>`이면, payload끼리 lower bound 관계이고, `Handle`이 opaque라 두 brand part가 같은 노드이며(§5.2), 그 노드의 domain은 바깥 scope의 것이다.
  - 근거(거절이 반드시 난다): brand는 항상 extern 타입의 part이고 extern 타입은 opaque이므로, 그 값의 노드가 바깥 scope의 노드의 lower bound이면 brand의 노드가 바깥 scope의 노드와 같은 노드다.
  - 서로 다른 brand는 하나가 되지 않는다. 한 노드에 두 brand가 적히면 join이 없어 mismatch다(§5.1).
  - 같은 노드인 두 노드가 바깥쪽 scope에 속한다는 것은 규칙이 아니다. 두 scope에서 모두 보이는 brand는 둘을 함께 감싸는 scope에서 보이는 brand와 같으므로, domain의 교집합(§4)이 그것이다.
  - domain은 scope 하나로 적는다. 교집합은 두 scope를 함께 감싸는 가장 안쪽 scope이고(`Scopes::outer`), domain 안인가는 노드의 scope가 brand의 scope 안에 있는가다(`Scopes::lies_within`).
- **[정해짐]** scope는 거절에만 쓰인다. `{ }`, `if`, `match`의 scoping을 포함해 나머지는 타입 시스템의 말로 환원된다. (context와 brand)
- **[정해짐]** lambda의 본문에서 만든 brand는 그 lambda의 scope에 속한다. 타입에 그 brand가 나오는 값이 lambda의 결과이면 그 호출에서 거절된다. GhostCell에서 token이 closure 밖으로 나가지 못하는 것과 같다. (context와 brand)
- **[정해짐]** `@context = 0;`은 `0`이 context 타입인 parameter의 인자인 extern fn의 호출과 같다. (context와 brand)

## 10. `as`, `e?`

- **[정해짐]** `as`의 의도는 국소 추론을 미리 해서 타입을 정하는 것이다. (`as _`)
- **[정해짐]** `as`에 적을 수 있는 것은 지금은 `_`뿐이다. `as`의 노드는 대안을 고르는 노드가 아니다. (`as _`)
- **[정해짐]** `e as _`의 노드 O는 `e`의 노드 I와 다른 노드이고, 타입의 모든 깊이에서 그렇다. I의 타입이 O의 lower bound다. O는 I의 upper bound가 아니다: I는 O에 의존하지 않고, 둘은 §5.5의 같은 노드가 아니다. (`as _`)
  - 받은 말: `as _`는 `identity(v: T) -> T { v }`와 같되, 결과 쪽의 bound가 인자 쪽으로 전파되지 않는다.
  - O는 lower bound로 정해지는 노드이므로, O가 인자인 호출에서 coercion과 conversion이 적용될 수 있다(§5.1).
  - 근거(O는 I의 upper bound가 아니어야 한다): O의 upper bound가 I의 upper bound가 되면 `pick2(0 as _, y)`의 `0`이 `u8`이 되어 통과한다. 받은 답은 거절이다.

  | 프로그램 | 결과 |
  |---|---|
  | `pick2(0 as _, y)`, `y: u8`, 후보 `(i32, i32)`, `(u8, u8)` | 거절. `0`은 upper bound가 없어 `i32`이고, 두 후보의 조건이 모두 거짓이다 |
  | `let a; h(&a); g(&a as _);`, `h(&Vec<u8>)`, `g(&[u8])` | 통과. `a`는 `h`의 `Vec<u8>`이고, `&a as _`는 `&Vec<u8>`이며, `g`에서 `as_slice`가 적용된다 |
  | `let a; g(&a); h(&a as _);` | 거절. `a`는 `g`의 `[u8]`이고, `&[u8]`에서 `&Vec<u8>`로 가는 변환이 없다 |

- **[정해짐]** opaque한 생성자 아래에서도 I의 part와 O의 part는 서로 다른 노드이고, I의 part가 O의 part의 lower bound다. §5.2의 "같은 노드"는 `as`의 I와 O 사이에는 적용하지 않는다. (`as _`)
  - 받은 말: `as`는 그 타입의 모든 깊이에서 class를 둘로 나누고, 위에서 아래로 lower bound를 갖는다.
  - 근거(opaque한 타입의 part가 달라지지 않는다): O의 part의 lower bound는 I의 part 하나뿐이라, 1단계에서 그 타입 그대로 정해진다.
- **[정해짐]** I와 O는 생성자를 함께 갖지 않는다. 이 절에서 "I가 O의 lower bound다"는 I의 정해진 타입이 O의 1단계의 입력이라는 뜻이고, §4의 lower bound 관계의 두 성분 가운데 생성자의 성분이 없다. O 쪽에 적힌 생성자는 I에서 읽히지 않는다. (`as _`)
  - 근거: 함께 가지면 O 쪽에 적힌 생성자가, I의 생성자를 이름하는 조건의 값을 정한다. 받은 말의 "결과 쪽의 bound가 인자 쪽으로 전파된다"가 이것이다. 프로그램은 §4의 표 셋째 줄이고, 받은 답은 거절이다.
- **[정해짐]** `e?`는 desugar해서 푼다. (`as _`)
- **[정해짐]** `Error`는 언어가 정의한 타입 하나다(lang item). `e?`는 `e`의 오류를 `return`한다(§6). 결과 타입의 오류 부분이 hole이면 그 오류들이 hole의 lower bound이고, 그 `Error`들의 join은 variant의 합집합이다(§3). (`e?`)
  - hole인 결과 노드는 다른 노드와 같이 lower bound의 join으로 정해진다(§5.1). 선언이 없는 본문(lambda, script)에서는 오류의 타입이 그 lower bound들의 join이다. 선언이 있는 `fn`과 method에서는 결과 타입의 그곳에 `_`를 적는다(§8.5).
- **[정해짐]** `e`의 오류가 `x`일 때 `e?`가 `return`하는 것의 타입은 `Result<?, T>`다. `T`는 `x`의 타입에 이름이 있는가로 갈린다. (`e?`)
  - variant의 이름은 `x`의 타입의 이름이다. 그래서 `T`는 `x`의 생성자에 의존한다.

  | `x`의 타입 | `T` |
  |---|---|
  | 이름이 있는 타입 `N`(enum, struct, extern 타입) | variant가 `N(x)` 하나인 `Error` |
  | `Error` | 그 `Error` 그대로 |
  | 이름이 없는 타입(`i32` 등) | `Error<x>`. variant가 있는 `Error`와 생성자가 다르다 |

  | 본문의 `?`들의 오류 | 결과의 오류 |
  |---|---|
  | `ParseErr`, `IoErr` | variant가 `ParseErr(..)`, `IoErr(..)`인 `Error` |
  | `i32`, `i32` | `Error<i32>` |
  | `i32`, `u8` | mismatch. `Error<i32>`와 `Error<u8>`의 part가 같은 key다 |
  | `i32`, `ParseErr` | mismatch. 생성자가 다르다(§3) |

- **[정해짐]** `?`는 지금은 `Result`에만 쓴다. `Option`은 나중에 같은 규칙을 일반화해서 더한다. (`e?`)

## 11. 판정

- **[정해짐]** 거절은 원인이 겹치는 것이 맞다. (함수)
  - 한 프로그램에서 거절이 여럿 날 수 있고, 같은 식이 여러 거절의 원인에 함께 들 수 있다. 원인을 한 거절에만 배정하지 않는다.
- 모든 노드가 결정된 뒤에 따로 질의하는 거절은 지금까지 없다. 순환은 fixpoint마다 하는 질의이고(§5.6), brand는 결정할 때의 domain 확인이다(§4).
- **[정해짐]** bound에 대한 거절의 위치는 호출이다. 함수의 호출이 그 함수의 bound를 만족하지 않으면 그 호출이고, 거절은 그 bound를 이름한다. 본문 안에서 rigid한 타입에 대한 호출에 후보가 없으면 본문 안의 그 호출이다. (struct와 impl)
- **[정해짐]** 거절의 위치는 규칙이 실패한 노드나 호출이고, 원인은 그 규칙의 입력 전부다. 입력 가운데 하나를 골라 원인으로 삼지 않는다. (함수)
  - 근거: 노드는 의존하는 것이 모두 정해진 뒤에 한 번 정해진다(§5.3). 그래서 실패한 규칙의 입력은 그 노드의 bound 전부다.

  | 거절 | 위치 | 원인 |
  |---|---|---|
  | lower bound들의 join이 없다(§5.1) | 그 노드 | 그 노드의 lower bound 전부 |
  | upper bound가 하나가 아니다(§5.1) | 그 노드 | 그 노드의 upper bound 전부 |
  | domain 밖이다(§4) | 그 노드 | domain을 기록한 것과, 그 head를 가진 bound |
  | 조건이 성립하는 대안이 하나가 아니다(§5.7, §5.8) | 그 호출 | 조건의 값이 거짓이 아닌 대안 전부. 그런 대안이 없으면 대안 전부 |
  | part 간선을 지나는 순환(§5.6) | 순환 위의 노드 | 순환을 이루는 관계 |
  | bound를 만족하지 않는다(§8.3) | 그 호출 | 그 bound |

  `let x = if c { 1u8 } else { "a" };`에서 위치는 `if` 식의 노드이고, 원인은 `1u8`과 `"a"` 둘 다다.

  `let v = if c { ms() } else { ss() };`에서 `ms() -> Vec<&mut A>`, `ss() -> Vec<&A>`이면 이것도 첫 줄이다. 위치는 `if` 식의 노드이고, 원인은 두 결과다. part의 노드에서 따로 나는 거절이 아니다(§5.2).
  - 받은 말: `Vec<T>`와 `Vec<U>`의 join이 존재하지 않아서 type mismatch다.

## 12. 확인할 것

논증하지 않았거나 손으로만 따라간 것이다. 모델에서 확인한다.

- **[미정]** §5.6의 질의를 매번 통과하면 결정이 끝난다는 것.
- **[미정]** §5.6의 질의에서 완전히 결정된 노드를 빼도 되는가. 완전히 결정된 노드의 lower bound와 part가 모두 완전히 결정되어 있다는 전제를, 2단계로 정해지는 노드가 있는 경우에 확인하지 않았다. 결정되었지만 완전히 결정되지는 않은 노드는 순환 위에 있을 수 있어 빼지 못한다.
- **[미정]** 값을 따라 자기 자신에 이르는 재귀의 거절이 §5.7에서 나오는가. `f = f(..)`에서 호출은 `f`의 member에 의존하고, member는 head의 나머지라 `f`의 lower bound가 모두 정해져야 하는데, 그 lower bound에 호출의 결과가 있다.
- **[미정]** §7의 표의 결과. 손으로 따라간 것이다.
- **[미정]** `e?`의 오류 `x`가 생성자를 갖지 않을 때의 거절이 §5.7에서 나오는가. 결과 노드의 오류의 lower bound가 자기 자신을 부르는 `f()?`의 것뿐인 본문이 이 경우다(`fn f(n: u8) -> Result<u8, _> { let v = f(n - 1)?; Ok(v) }`). variant의 이름이 `x`의 생성자에 의존하고, `x`가 그 `?`가 기록하는 lower bound에 의존한다.
