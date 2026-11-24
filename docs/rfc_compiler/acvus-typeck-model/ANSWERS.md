# 정의에 대한 답

타입 시스템의 정의에 대해 물어서 받은 답이다. 정의를 모르겠으면 여기를 먼저 보고, 정확한 답이 없으면 묻는다. 바뀔 수 있는 선택은 여기 적지 않는다.

`docs/transparency-constraint-type-system.md`는 정의가 아니다. 이리저리 바꿔 가며 목표를 적어 둔 것이다. 하려는 것은 이 타입 시스템을 엄밀하게 정의하는 것이고, 정해진 정의는 아직 없다. 정의의 초안은 `DEFINITION.md`에 있다.

이 모델은 a-mir-formality에서 영감을 받았다. 저쪽은 이미 돌고 있는 타입 시스템을 formalize하고, 이쪽은 처음부터 formalize하고 구현한다.

## 목표

- 더 추상적인 목표는 Python과 비슷한 경험을 주지만 완전한 초강타입인 언어다.
- "Python의 경험"에서 frontend(주석 없음, duck typing 같은 것)가 차지하는 비중은 매우 작다. 전체 언어 시스템으로 봐야 한다.
- Python의 가장 큰 죄악은 글루 언어가 일반 언어인 척하면 무슨 일이 일어나는가를 가장 적나라하게 보여 준다는 것이다.
- 글루 언어라고 해서 그런 것(도메인의 개념을 언어 안에서 만드는 일)을 안 한다는 뜻이 아니다. 쓸 수 없는 것과, 쓸 수는 있지만 철학이 이것이라는 것은 다른 문제다. 트레이딩 시스템을 ccxt 같은 것으로 만든다고 하면, 도메인 개념은 충분히 많이 임베딩할 수 있다.

## store와 프리미티브

- 일하는 순서는 일반적인 소프트웨어의 것이다: 구조를 이해하고, 추상화된 프리미티브 몇 개로 환원하고, 프리미티브를 만들고, 그 위에 위상(소프트웨어의 토폴로지)을 만들고, 위상 위에 구조를 쌓고, 구조 위에 디테일을 얹는다.
- 프리미티브는 수학의 말로 무정의 용어(primitive notion)이고, signature와 공리로 적힌다. 나머지는 그 위의 정의다. 정확하게 그렇게 되어 있다.
- `Classes`는 class가 무엇인지 모른다. 비교조차 하지 못한다. 이름만 Classes다. 어떤 동치류의 관계를 선언할 수 있고, 동치류가 순환할 때 SCC로 합쳐 주고 같이 질의할 수 있게 하는, SMT의 부분집합인 일반적인 것이다.
- `Classes`가 기대는 가정은 이것이다: 어떤 임의의 동치류와, 동치류 노드 사이의 관계를 선언한다. 그리고 동치류의 몫을 취하기까지 어떤 노드를 기다리는지를 선언한다. 동치류가 유저에게 주어졌을 때 유저가 받는 것은 하나로 합쳐진 동치류다. 하나로 합쳐진 동치류를 당장 풀지 않고 읽기만 할 수는 없다. 무조건 주어져야 한다. 이것은 타입 시스템이 풀리는 큰 위상과 동형이다.
- 몫을 취하는 것은 `T -> U`의 함수다. `T -> Option<U>`가 아니다. 동치류가 주어지면 몫을 뱉어야 한다. never로 가거나(panic), 동치류의 몫을 뱉거나 둘 중 하나다. 그래서 보기만 하고 나중에 결정되는 것이 안 된다.
- SCC는 자료 구조가 incremental하게 유지한다. 관계를 선언할 수 있다는 것은 간선이 있다는 것을 내포하므로, 자료 구조가 SCC를 갖지 않을 이유가 없다. "SCC를 다시 구한다"는 타입 시스템이 하는 일이 아니다.
- 몫에 거절이 든 동치류를 읽은 것들(tainted)은 진행하지 않으면 된다. 중요한 디테일은 아니다.
- "지워진다"는 두 뜻이 다르다. 동치류 안에서 지우는 것은 그냥 틀린 결정이다. 결정의 후보가 없어지는 것이지 동치류 안에서 지워지는 것이 아니다. 전자는 동치류 안의 집합이 줄어드는 것이고, 후자는 동치류의 몫을 취할 때 제외되는 것이다.
- invariant인 곳에서 `&mut`과 `&`를 join해서 통과시키는 아키텍처는 그 자체가 이상하다.

## 함수

- 어떤 함수든 실행하는 기준은 같다. extern fn은 그 특이 케이스 중 하나다. 내부는 함수마다 다르다.
- **extern fn**은 body가 opaque인 함수다. lambda가 값이 되어 instantiate되기 전의 상태와 같다. capture 같은 제약이 미리 만들어져 있는 상태라, `T`가 parameter에 있으면 bound가 이미 있다.
- **instantiate**는 호출에서 한다. extern fn도 한다.
- **Template**은 함수에 상태가 둘 있어서 있는 개념이다. class의 종류(`Classes<T>`)는 의도한 구분이다.
- **receiver가 있는 호출** `1.plus(2)`는 `plus(1, 2)`와 동치다. receiver의 adjustment는 owned, mut, ref 순서로 바뀌고, 다른 것과 직교다.
- **adjustment**는 `a.f(..)`에서 `f`의 signature가 `f(A | &A | &mut A, ...)`일 때, upper bound인 `A`, `&mut A`, `&A`를 owned, mut, ref 순서로 확인하며 확정하는 것이다. `f(&mut A)`와 `f(&A)`가 있으면 전자로 결정된다. 확정된 뒤에는 `f(&mut a)`를 넣은 것과 solver 수준에서 완전히 같은 판정이고, 여전히 동시에 풀린다. hole도 마찬가지다. 그래서 그 전에 선제적으로 풀린다고 보면 된다.
- adjustment의 확인은 receiver를 넘긴 것이 upper bound와 **같은 head**인가다. `&mut`, `&`를 head로 본다. coercion으로 닿는가가 아니다: `a: A`에서 `f(&A)`만 있으면 `&mut a`는 reborrow로 닿지만 head가 `&mut`이 아니므로 확정되지 않고, `&a`로 확정된다.
- adjustment와 닿는 순서 중에서는 **adjustment가 먼저**다. 타입 시스템이 아니어도 될 정도로 먼저라서, 2 step으로 풀어도 먼저다. HIR이 생긴다면 HIR이 adjustment를 풀어서 `x.f(..)`를 `f(..x, ..)` 형태로 바꿔 놓을 것이다. syntax sugar를 타입 시스템에서 일관적으로 풀기 위한 장치다.
- adjustment는 타입을 읽고 대안을 고르는 절차(인자 넘기기, 후보 고르기)와 같은 꼴이 아니다. Rust의 adjustment 같은 것으로, `x.f()`가 있고 `f(&X)`일 때 `x.f()`를 `f(&x)`로 바꿔 주는, 말 그대로 adjustment다. 선제적으로 이루어져야 그냥 `f(&x)`를 호출하는 것과 같아진다. adjustment와 auto-deref는 둘 다 `x.f`와 `(*x).f` 같은 꼴이다. auto-deref가 어느 쪽인지는 확신이 없다.
- adjustment를 노드로 만든다. 어떤 함수로 두고, 그 upper bound를 기다리는 함수다. 정해지지 않으면 전진한다. receiver에 lower bound가 없고 parameter가 reference가 아니면 그대로다. 국소적으로 교착이 생기지 않는 노드 하나를 두고 풀자는 것이고, 노드 하나만으로도 그 논증이 성립한다. auto-deref도 비슷하게 풀린다. 둘 다 adjustment의 노드 하나로 풀린다고 본다.
- auto-deref의 노드는 `x`에 lower bound가 있으면 head를 읽어 reference면 deref하고, lower bound가 없으면 기다리지 않고 그대로 둔다. reference라는 것이 upper bound에서만 오면(`let x; h(x); x.f;`에서 `h(&S)`) 거절해도 된다.
- adjustment 노드가 receiver의 lower bound 전부를 기다리지 않게 하는 데에, join의 성질을 그 자리에만 가져오는 것보다 기존 가정을 더 적극적으로 써서 노드의 정의를 잘 정의하는 것이 낫다. 그래서 노드는 receiver의 생성자만 읽는다고 정의한다. 생성자는 lower bound 하나만 정해져도 알고(다른 lower bound가 다른 생성자면 mismatch), `x`가 reference인가는 그것으로 답해진다. 그렇게 간다.
- 후보 고르기가 닿는 순서를 비교해야 하는데 그 인자의 lower bound에 그 호출의 결과가 있는 경우(`x = g(x)`)의 거절은, 따로 둔 규칙이 아니라 자연스럽게 나오는 도출이어야 한다. 도출은 이렇다: 서로 기다리므로 SCC이고, SCC 안에서는 확실히 안 되는 것만 지우며, 어느 후보도 지워지지 않아 여럿이 남고, 여럿이 남으면 거절이다. 맞다.
- **후보에 닿는 순서**는 exact, coercion, casting이다. `f(&mut a)`는 `f(&A)`에도 coercion으로 닿지만, 타입이 먼저 적용되고 그다음에 upper bound coercion이 일어나므로, adjustment와 직교하는 다른 차원에서 일관적이다.
- 인자가 여럿일 때 한 인자에서는 한 후보가 먼저 닿고 다른 인자에서는 다른 후보가 먼저 닿으면, 어느 쪽으로도 결정되지 않는다. 모호한 것들은 확실히 거절한다.
- 거절은 원인이 겹치는 것이 맞다.
- 거절의 원인을 그 규칙의 입력 전부로 정하는 것은 자연스럽다. 애초에 동치류가 어떤 위치에서 다 모이고 한 번에 결정되기를 요구하기 때문이다. 한 프로그램에서 거절이 여럿 날 수 있고 같은 식이 여러 거절의 원인에 함께 들어도 된다는 뜻으로, 원인이 겹치는 것도 맞다.
- 타입의 part는 겉부터 재귀적으로, 일반적으로 풀린다.

## coercion과 conversion

coercion이든 conversion이든 타입이 완전히 정해진 다음에 적용된다.

1. 타입이 정해질 수 있다 = 정해짐. 이 경우 coercion, conversion 등이 적용된다.
2. 정해질 수 없어서 upper bound를 보고 정해졌다 = 정해지긴 했으나, upper bound를 후보로 정해졌으니 coercion, conversion이 적용되지 않는다. 단 하나의 upper bound만 있어야 정해진다. LUB는 없다.

타입을 정하는 것은 교집합이 아니다. 먼저 lower bound로 정해 보고, 그다음에 하나씩 전진한다. lower bound로 정해지면 coercion, conversion이 적용될 수 있고, 그때는 lower bound만으로 정해지므로 upper bound를 볼 이유가 없다. `let a: Vec<u8>; g(&a);`에서 `g(&[u8])`이면 `&a`는 lower bound만으로 `&Vec<u8>`이다. upper bound의 casting tree는 올라가지 않는다.

- `let a; g(&a); h(&a);`에서 `g(&[u8])`, `h(&Vec<u8>)`이고 `as_slice: &Vec<T> → &[T]`가 있어도 `a`는 정해지지 않는다. 불가능하다.
- `pick(0)`에서 `pick(i32) -> i32`, `pick(String) -> String`이면 정해진다.
- coercion의 목록은 목표 문서의 것을 그대로 쓴다(`&mut T`에서 `&T`, `!`에서 아무 타입, variant가 더 많은 enum이나 `Error`로, closure가 더 많은 함수 값으로, 함수 값에서 함수 타입으로, `&[T; n]`에서 `&[T]`, object에서 field가 더 적은 것으로). conversion은 선언된 함수이고, 이을 수 있으며, 길이 정확히 하나여야 한다. OK. object의 줄이 join과 방향이 반대인 것은 variance 때문이다. join과 다른 부분이다.

coercion과 conversion은 어려운 것이 아니다. 타입이 다 정해지고 나서 apply를 시도하는 것이 전부이고, 일부러 그렇게 만들었다. lower bound를 먼저 보고, lower bound로 정해지면 upper bound를 보지 않는다. casting이 되는지 안 되는지는 그때의 관심사가 아니다. lower bound를 apply했을 때, 곧 첫 페이즈에 성공하면 그때만 그다음에 upper bound를 보고 coercion과 conversion을 apply해 보려고 시도한다. 그것이 끝이다. upper bound 하나로 정해진 것에는 casting tree가 없고, 거기서부터는 casting 자체가 일어나지 않는다.

## `as _`

upper bound의 casting tree를 올라가지 않으면 불편하므로, 타입 시스템의 일관성을 맞추고 대신 도구를 하나 추가했다. `as` expr이고, `as _`로 쓴다. `as ..` 자리에 무엇이든 써도 되지만 문법적으로 어떻게 넣을지 확신하지 못해서 `_`만 허용한다.

`as _`는 "기다림의 위치"를 조절하는 손잡이다.

```rust
let a;
h(&a);          // h(&Vec<u8>)
g(&a as _);     // g(&[u8]); as_slice: &Vec<T> -> &[T]
```

`&a as _`의 안쪽은 바깥이 어떻게 쓰이는지 보지 않는다. 그래서 `a`의 upper bound는 `h`의 것 하나이고 `a`는 `Vec<u8>`이다. `&a as _`는 lower bound로 정해진 `&Vec<u8>`이므로 `g`에 넘길 때 `as_slice`가 적용된다. `as _`는 타입을 주는 호출이 아니라 변환이 필요한 호출 쪽에 붙는다. 맞다.

예전의 예는 `as _`가 반대쪽에 있었고(`let a; g(&a); h(&a as _);`) 통과한다는 답이었다. 그 예와 그 설명("`a`는 `_` 때 settle되고 lower bound로 들어간다", "upper bound가 lower bound로 실제로 변환된다", "둘을 upper bound -> lower bound로 이어진 다른 class로 만든다")은 유효하지 않다. 그 설명대로면 아래의 `pick2(0 as _, y)`에서 `0`이 `u8`이 되어 통과하기 때문이다. 예전의 예는 이제 거절이다: `a`는 `g`의 `[u8]`로 정해지고, `&[u8]`에서 `&Vec<u8>`로 가는 변환이 없다.

`_`는 `f(T) -> T`인 identity 함수라고 보면 된다.

`as Vec<_>`도 같은 원리다. `f(x: T) -> Vec<_> { x }`인 함수이고, 그러면 `x`가 `Vec<_>`의 shape로 미리 정해진다. `as`는 굉장히 단순하게 만들었다.

`as`는 그 타입의 모든 깊이에서 class를 둘로 나누고, 위에서 아래로 lower bound를 갖는다.

opaque한 생성자 아래의 part도 그렇게 둘로 나뉜다. OK.

`as`는 공리꼴 같은 것이라 매번 새로운 것이 필요하다. coercion과 conversion의 차이도 그것이다. coercion은 그 cast가 계속 만들어질 수 있는 꼴이고, conversion은 아니다. `as`도 마찬가지다. 그래서 `as Vec<_>` 같은 것은 다시 엄밀하게 정의해야 하는데, 아직 그것은 하지 않는다. `_`만 허용하는 이유다.

`as _`는 해가 하나뿐인데도 거절되는 프로그램을 풀려고 제공한 것이다. `pick2(0 as _, y)`에서 `pick2(i32, i32)`, `pick2(u8, u8)`이고 `y`가 `u8`이면, `0`은 `i32`로 확정되고 확정된 답은 거절이다. `u8`이 되길 원하면 `0u8`이라고 써야 한다.

`as _`는 특수화가 필요하다. 역방향으로 전파가 안 된다. `identity(v: T) -> T { v }`와 같은데, return type 쪽 bound가 전파되지 않는 identity다. `a?`는 desugar하면 쉽게 풀린다.

의도는 국소 추론을 미리 해서 타입을 정하자는 것이다. `let a = Vec::new() as Vec<u8>;`는 `a`의 upper bound를 받기 전에 국소적으로 미리 정하겠다는 것이다. `as`라는 문법의 의미론을 확장하면 그렇다.

## `e?`

- `e?`에서 정해야 하는 것은 desugar한 꼴보다는, return type의 type variable을 어떻게 다룰 것인가에 가깝다.
- `?`에는 `Error`라는 센티널 타입이 하나 있다(lang item). 그 `Error` 위에 lower bound가 계속 들어와 enum의 variant로 합쳐진다.
- `Error<i32>`일 수 있다. 이름이 없는 타입이 (다른 것과 함께) 들어오면 type mismatch가 나야 한다. `a?`에서 `?` 쪽의 type variable은 그냥 `Result<?, T>`를 합치는 판정이다. `i32` 같은 경우는 이름이 겹쳐서 안 된다.

- `e?`에 따로 desugar한 꼴을 정할 것은 아니다. `Result<T, Error<...>>`에서 `Error`의 variant가 해당 타입의 이름으로 계속 생성되는 판정이다.
- `?`는 일단 `Result`만 한다. `Option`도 어렵지 않을 것이고, 잘 일반화하면 된다.

## reference

- `&T`에는 Send, Sync 같은 것이 붙지 않는다. 동시성 프리미티브가 아예 없어서 그런 의미론이 없다.
- 빌렸는데 공유하는가, 공유하지 않는가, 아니면 소유했는가. 이것뿐이다. 포인터 같은 시멘틱이 없고, 추상적이다.
- borrowck, initck, exhaustiveness check 같은 것은 MIR이 끝나고 이루어진다. 타입 시스템은 신경 쓰지 않고 타입에만 집중한다.

## context와 brand

- **context**는 typed-vMMIO로 보면 된다. 메모리 공간이 symbolic하고 typed이고, 명시적인 extern fn op로만 쓰고 읽을 수 있다.
- context에 대한 op들조차 가상 op다. "비동기인, 지연 있는 읽고 쓰기의 op가 무엇이어야 완전한가"에 대한 답일 뿐이다. `write_buf(&mut @0x0000FFFF, "hello world")`는 op를 만든다: 심볼을 load하고, reference를 만들어 빌리고, `write_buf`에 전달한다. 그것을 실제로 쓰는 asm으로 만드는 것은 backend다. load, reference 같은 것은 추상적이라, 어디까지 alias하고 volatile할지를 lowerer가 보고 정할 수 있게 해 주는 손잡이다.
- `@context = 0;`은 context 타입인 extern fn 파라미터에 `0`을 넣는 것과 같다. 그래서 extern fn이 아니라 extern type과 상호작용할 때의 법칙을 만든다.
- **brand**는 branded type이다. `split`은 `Memory<1024, brand(0)>`를 `Memory<512, brand(0)>` 둘로 쪼갠다. 합칠 때는 비용이 들지 않는다. `Arc` 같은 것이 아니라 타입에 `brand(0)`로 같음이 보장되기 때문이다. 중요한 것은 어떤 brand냐가 아니라, hole이 존재하고 그 hole에서 brand가 같은가다.
- generic은 이 상황에서 invariant다.
- 모든 extern 타입에 brand가 있는 것은 아니다. `Vec`에는 brand가 없다.
- brand는 그냥 branded type이다. Rust의 HRTB를 활용한 GhostCell을 생각하면 된다. 말 그대로 정의 그대로다.
- brand는 그냥 domain이다. 그러면 쉽게 풀린다. brand가 놓이는 노드는 만들어진 scope에서 보이는 brand의 집합을 domain으로 갖고, 노드의 domain은 교집합이며, 정해지는 타입은 domain 안이어야 한다. 그래서 brand가 scope 밖으로 나가면 domain 밖이라 거절이다. lambda의 본문에서 만든 brand가 붙은 값을 결과로 돌려주면 호출한 쪽에서 거절되는 것도 맞다.
- **scope**는 거절뿐이다. 나머지는 순수 타입 시스템의 언어로 환원 가능하다. `{ }`, `if`, `match`와 같은 scoping 같은 것이다.

## lambda

- lambda는 classes를 다시 사용하는 메타 차원이다. classes가 만들어진 원인이고, lambda가 없으면 필요 없다. `Classes<Template<Class>>`와 `Classes<Class>`는 다른 것이다.
- lambda는 2 phase로 instantiate된다. 본문을 풀지 않은 채로 template으로 만들고, 호출마다 그 그래프를 바깥 그래프에 복사한다. capture한 노드는 바깥의 노드에 잇고, 나머지는 새 노드다. 그래서 아래의 예전 답 "capture가 정해지기 전까지는 instantiate 가능한 상태가 될 수 없다"는 유효하지 않다.
- 본문에서 parameter와 이어진 것만 instance마다 복사하고, 나머지는 바깥 그래프에 한 번 둔다. `let f = || 1; take16(f()); take32(f());`는 거절이다. 괜찮아 보인다.
- instance는 capture한 노드에 bound를 준다. `let mut out = Vec::new(); let push = |x| out.push(x); push(1u8);`은 통과하는 것이 좋다. `let mut last = None; let remember = |x| last = Some(x); remember(1u8);`에서 `last`는 `Option<u8>`이다. 이것이 가장 오랫동안의 질문이었다. 아래 예의 예전 답(`last`는 `Option<!>`)은 유효하지 않다.
- capture한 노드가 어느 호출에 의존하는가는 미정으로 두지 않는다. 정하고, 당장은 구현하지 않기로 선택한다. 정의는 "callee의 member에 그 closure가 있는 호출에 의존한다"이고, 모델은 "함수 값을 부르는 모든 호출에 의존한다"로 넓혀 구현한다.
- 오류가 누구의 것인지(use의 것인지 본문의 것인지)를 가르는 것은 별로 중요하지 않다.

- 이름으로 자기 자신에 이르는 재귀는 단형 재귀다. 만나는 lambda는 교집합으로 합쳐지는 것(join)이 맞다. `if c { |x| 0u8 } else { |x| "a" }`가 부르지 않아도 mismatch라는 예전 답은 고집하지 않는다. 부를 때까지 두어도 상관없다.
- 일반화되는 노드는 본문의 그래프에서 parameter 노드와 같은 연결 요소에 있는 노드다. capture한 노드에서 멈추고, 관계의 방향은 따지지 않는다. lambda 식의 노드는 그 lambda가 capture한 노드와 이어져 있어서, 바깥 lambda의 일반화되는 노드를 capture한 안쪽 lambda는 바깥의 instance마다 새 closure가 된다. closure는 텍스트와 capture한 노드의 묶음이다. OK.

아래는 그 전에 받은 답이고, 일부가 틀렸다고 확인되었다(`let f = || 1; take(f());`의 예). 지금의 정의로 따라간 결과는 `DEFINITION.md` §7의 표에 있다. "밖에서 opaque다"와 "capture가 정해지기 전까지는 instantiate 가능한 상태가 될 수 없다"는 유효하지 않다. instance가 capture에 bound를 주고, instantiate는 capture를 기다리지 않기 때문이다.

- **타입**은 Rust와 달리 brand가 없고, signature로만 보인다.
- 밖에서 **opaque**다. 밖에서 아무 정보도 얻지 못한다.
- capture가 정해지기 전까지는 **instantiate 가능한 상태**가 될 수 없다. body가 건드리는 capture 전부를 기다리고, signature에 나오는지와 무관하다.
- **만나는 lambda**는 교집합으로 합쳐진다. 교집합에 맞지 않는 인자는 호출에서 거절된다.

지난 논의에서 "scheme을 굳힌다"고 부른 것은 generalization이거나 instantiation인데, scheme을 굳히는 것이니 generalization일 것이다.

## struct와 impl

- 필요한 것은 lambda든 struct + impl이든 표현할 수 있는 일반 타입 시스템 framework다. 그 위에 lambda와 struct + impl을 임의의 제약에 대해 구현한다. lambda는 capture가 lambda의 template에 대한 제약이고, struct + impl은 `self`에 걸리는 모든 제약이다. 이것을 잘 정의하는 것이 중점이다.
- struct는 opaque다. signature에 object처럼 보이는 것이 없다. `struct Node { a: .. }`라고 하고 `node.a`로 접근할 수 없다.
- field의 타입이 다른 두 값은 서로 다른 타입이어야 한다. 안 그러면 polymorphic한 시스템이 필요 없다. "타입에 있다"는 타입이 같은가를 가른다는 뜻이고, 밖에서 보인다는 뜻이 아니다.
- 타입 주석이 없으니 `Point::new(1u8, 2u8)`과 `Point::new("a", true)`가 둘 다 통과하는 식으로 동작해야 한다. 엄밀하게 어떻게 정의할지는 아직 생각하지 못했다.
- 재귀하는 구조는 extern 타입으로 만드는 것이 의도였다.
- struct인 값은 부르지 않는 method의 제약도 만족해야 한다. `fn inc(&mut self) { self.x = self.x + 1u8; }`가 있으면 `inc`를 부르지 않아도 `Point::new("a", true)`는 거절이다.
- 만들려는 것은 `Cell`의 요구조건에 trait을 넣는 것과 마찬가지다. `Cell { v }`일 때 `v: T`로 언제나 취급하고 `T`에 bound를 넣는다. 어디서부터 어디까지 허용하고 그것이 현실적으로 구현 가능하면서 성능도 나오는지, 그 경계는 아직 모른다.
- C++ template처럼 가는 것은 좋은 방향이 아닐 수 있다. 오류는 bound처럼 나는 것이 맞는 것 같다: 위의 `Point::new("a", true)`에서 오류는 그 값을 만든 곳을 가리키고, `inc`가 요구한 것을 말한다. `inc`의 본문 안을 가리키는 것이 아니다.

## 경계의 선언

이 절은 나온 순서대로 적었다. "이렇게 가 본다"의 앞은 논의 중에 나온 말이고, 그 줄부터가 정한 것이다. 앞에서 정한 것 가운데 뒤의 줄이 바꾼 것이 있다(struct의 요구를 본문에서 추론하는 것, impl block에만 붙이는 것).

- 가장 큰 문제 가운데 하나는 코드가 조금만 바뀌어도 본문은 통과하는데 사용처가 통과하지 못할 수 있다는 것이다. 린팅(LSP)도 어려워질 수 있다. template도 LSP 린팅이 어렵다.
- 경계에는 선언이 필요할지도 모른다. 문제는 그 선언이 어떤 모양이어야 하는가다. concept 같은 것이면 안 될 것 같다.
- hole이 없으면(요구를 적을 수 없으면) 유용할지 의심스럽다. 고차 타입 문제도 다시 돌아온다.
- 있어야 하는 함수의 signature로 요구를 적는 것은 좋아 보인다. 함수에 붙이지 말고 Rust처럼 impl block에 붙이게 하면 될 것 같다. 그런데 함수의 집합에 대해 붙인 것이면 그것은 그냥 trait이 아닌가. 어디까지 복잡해질 수 있는가를 묻는 문제 같다.
- 이렇게 하면 함수의 값으로 전달되는 함수에 대한 제약은 어렵다. 여기가 진짜 고차다.
- 이렇게 가 본다: impl block에 함수 제약(있어야 하는 함수의 signature)을 붙일 수 있다. 이것만으로도 많은 문제가 풀릴 것 같다. signature의 집합에 이름을 붙이는 것은 사실상 sugar라서 괜찮다. lambda는 use case 자체가 괜찮다(그대로 둔다). 함수 본문에서 제약을 가져오는 것보다 이것이 더 편할 것이고, 기존 방식보다 좁으므로 이것도 걱정되지 않는다.
- impl block에만 붙이는 것으로는 안 될 것 같다. 그러면 struct도 선언해야 한다. struct 안의 field도 선언적이고, 마찬가지로 직접 where 절로 bound를 가져야 한다.
- where는 struct와 impl block 둘 다에 있어야 한다. impl block의 where는 함수의 parameter 부분에 제약을 넣을 수 있다. 당연하지만 struct가 요구하는 제약은 impl block에서도 요구해야 한다. 그것을 기본으로 요구하게 할지(적지 않아도 요구된 것으로 볼지)는 나중에 결정한다.
- impl block의 where가 제약을 걸지 않은 parameter로 본문이 무엇인가를 하는 것(`fn fill(&mut self, order) { .. order.qty() .. }`에서 `order`에 제약이 없는 경우)은 거절한다. 일관적으로 간다. 나중에 relax할 수 있는 부분이고, 어느 방향이든 직교다.
- impl의 본문은 한 번 풀어서 signature로 만드는 것이 맞다고 본다. 그러면 그것이 extern fn과 같은가가 핵심 쟁점이다. 같다면 훨씬 쉬워진다. extern fn도 함수를 bound로 요구할 수 있다.
- 어떤 입력 타입이 정해지면 함수의 출력 타입은 필연적으로 결정되므로, 어느 단계에서든 결정된다. 그렇게 보면 return type은 선언이 필요 없다.
- 풀린 본문에서, 결과에 닿는 노드가 bound가 없으면 그것도 hole이 되는 쪽이 맞다. 그렇지 않으면 serde 같은 것이 안 된다.
- 자기 자신을 담는 struct는 받아들인다. 선언이 field의 타입을 적으므로 타입이 유한하고, 크기는 범위 밖이다. OK.
- struct의 bound는 impl block에 적어야 한다. 적지 않아도 요구된 것으로 보는 것은 나중에 더할 수 있다. OK.
- 결과에 lambda가 있으면 Rust의 `impl Trait` 같은 것이 필요해서 골치 아프다. (함수 값을 함수 타입으로 바꾸는 안이 논의되었고, 답은 받지 않았다.)
- 결국 문제는 어디까지 signature에 명시적으로 적어 둘 것인가다. 적는다고 하면 안 적거나 제약이 약한 것을 거부해야 하고, 둘 다 허용하고 framework가 유연하게 푼다고 하면 안 적어도 넓고 적어도 넓어서 이상하다.
- 이왕 적을 것이면 다 적는 것이 낫다. 왜 일부만 적어야 하는가.
- 심플하게 간다. `fn`은 적는다. 명시적으로 다 적게 한다. 그러면 아주 익숙한 타입 시스템으로 돌아온다. 이 줄이 위의 것 가운데 "한 번 풀어 signature로 만든다", "결과에 닿는 노드가 hole이 된다", "return type은 선언이 필요 없다"를 `fn`과 method에 대해서는 대신한다.
- 선언에 `_`를 허용한다. 이것만으로 충분할 것 같다. `Result<String, _>` 같은 것이다. (`fn`의 결과에서 `?`의 오류를 선언에 어떻게 적는가에 대한 답이다.)
- `_`를 선언의 어디에나 허용하는 것이 오히려 좋다. 이것을 허용하면 대부분의 문제가 optional하게 풀리고, 파이써닉한 것도 유지된다. 적기 귀찮다 = `_`를 쓴다. 잘 적어야 할 것 같다 = 정확하게 쓴다.
- 부르는 곳은 `_`가 채워진 선언을 본다. `_`가 있는 함수가 자기 자신을 부르거나 그런 함수들이 서로를 부르면(`is_even`과 `is_odd`) 따로 풀 수 없으므로 함께 풀고, 그 안의 호출은 상대의 결과 노드를 그대로 쓴다. lambda의 재귀에 대해 정한 규칙과 같다. 좋다, 그렇게 간다.
- `fn one() -> _ { 1 }`이 `i32`인 것은 OK다. (hole이 아닌 이유는 받은 답이 아니라 도출이다: domain이 걸린 hole은 선언으로 적을 수 없다.)
- 함수 값이 적힌 함수 타입 `Fn(A) -> B`를 만나면 closure마다 본문을 한 번 instantiate하고, 그 뒤로 그 타입으로 고정한다. 좋다.
- `_`가 함수를 만나는 곳(본문이 lambda를 내놓는 곳, 본문이 부르는 parameter)을 `Fn(_, ..) -> _`로 읽는 것도 OK다.
- bound로 적을 수 있는 범위는 제한 둘로 간다. bound의 인자 타입 각각은 type parameter 하나이거나, 그것에 reference를 붙인 것이거나, type parameter가 없는 타입이다. bound의 인자 타입에 나오는 type parameter는 그 선언의 parameter의 타입에 나오는 것이다. 좋다.

## fallback

- fixpoint에 닿으면 무조건 fallback한다.
- fallback은 bound에 아무것도 없어야 한다. 그래서 `!`가 되기도 한다. `pick(0)`에 `pick(i32)`와 `pick(u8)`이 있으면 `0`은 둘을 받았으므로 fallback하지 않고, 정해지지 않아 거절된다.
- 후보가 여럿 남아 서로 기다릴 때, bound가 없는 노드를 먼저 fallback시켜서 그 타입으로 후보를 지우지 않는다. 후보는 조건이 거짓으로 계산된 것만 지우고, 하나로 줄면 그 뒤에 남은 노드를 정하며, 하나로 줄지 않으면 거절이다. 좋다.

## 예

이 절의 예는 예전 답이다. 지금의 정의로 따라간 결과는 `DEFINITION.md` §7의 표에 있고, 첫 세 예는 답이 바뀌었다.

```rust
let f = || 1;
take(f());          // take(u16)
```

거절.

1. `|| 1`은 밖에서 opaque다.
2. 밖에서 아무 정보도 얻을 수 없으니 `1`은 `i32`로 fallback한다.
3. `f()`에서 instantiate한다. `f`는 `() -> i32`다.
4. `take`에서 mismatch.

```rust
let a = 1;
let f = || a;
take(f());          // take(u16)
```

거절이고 `a`는 `i32`다. `f`는 `a`가 정해지기 전까지 instantiate 가능한 상태가 될 수 없고, `a`가 정해지면 `f`의 타입이 정해진다. `a`는 `i32`로 fallback하니 `f`는 `() -> i32`다.

```rust
let mut last = None;
let remember = |x| last = Some(x);
remember(1u8);
```

`last`는 `Option<!>`이다. `x`는 instantiate될 때까지 정해지지 않으니 둘 중 하나다.

1. `last`는 `Option<?0>`에서 `?0`을 기다리고, `remember`는 `last`를 기다린다. 순환이라 `?0`은 결국 `!`로 fallback한다. 그러면 `x`가 될 수 있는 타입은 `!`뿐이다.
2. `last`가 `Option<?0>`인 채로 `remember`를 정하면 순서가 생기고 unsound다. 나중에 `?0`이 `!`가 되어도 free variable인 `x`는 아무 타입으로나 정해진다.

같은 정의에서:

- `let mut a = None; let f = || a = Some(0u8);`은 부르지 않아도 `a`가 `Option<u8>`이다.
- 위 `remember` 앞에 `last = Some(0u8);`이 있으면 `last`는 `Option<u8>`이다. `remember(1u8)`은 성공하고, `remember(1u16)`은 그 인자에서 거절된다.

```rust
let h = if c { |x| 0u8 } else { |x| "a" };
```

부르지 않아도 mismatch로 거절이고, 오류는 `if` 전체다.

```rust
let h = if c { |x| x.to_u32().to_string() } else { |x| x.to_string() };
h(10u32);   // 성공
h(0f32);    // 실패. to_u32()가 없다. 오류는 0f32에서.
```

## 풀이

- 이 타입 시스템의 정의는 어디서 보고 만든 것이 아니라 직접 도출한 것이다. 출발점은 "타입 주석이 없으면서, 에러 위치가 정확한 타입 시스템은 무엇이 되어야 하는가"다.
- **되돌리지 않음**은 무조건 필요하다. 되돌리면 termination 문제로 바뀌어서 더 어려워진다.
- `let x = parse_json(...); x.field` 뒤에 `x`의 타입을 알려 주는 문장이 오는 프로그램은 통과해야 한다. 안 그러면 structural typing이 안 된다.
- 겉이 먼저 결정되고 안쪽이 결정된다.
- 방법은 fixpoint에서 한 번에 결정하는 것이다. 교착 상태가 된 순간 노드끼리 SCC를 이뤄서 한 번에 결정한다.
- 모든 교집합을 구하라고 하면 SAT 문제다. 국소적으로 revert가 존재하기 때문이다. 그것은 하지 않는다. 해가 하나뿐인데도 거절되는 프로그램은 괜찮다.
- lower bound가 아예 없으면 upper bound만으로 정해지는 것이 당연하다.
- class 하나를 정하는 단계는 lower bound, upper bound, fallback의 순서다. 단계마다 결과는 셋이다. 하나로 정해질 수 있으면 정한다. 여러 개라 하나로 정해질 수 없으면 거절한다. 아무 bound도 constraint도 없으면 다음 단계로 간다.
- lower bound가 둘이라고 하자. lower bound에는 subtyping이 없으니 서로 invariant이고, 여러 개면 type mismatch다. 하나가 아니면 틀린 것이니 한 번에 결정할 수 있다. 아니라고 가정하면(invariant가 아니면) 하나를 결정하고 revert하면서 반복해야 하고, 그러면 한 번에 결정하는 것이 아니다. 거기에 nogood으로 마킹하면 SAT다. 이것은 여러 논증과 합쳐서 필연적으로 나오는 결론이다.
- `let r = if c { &mut x } else { &y };`에서 `r`의 type variable을 R, `&mut x`를 MX, `x`를 X, `&y`를 RY, `y`를 Y라고 하자. head까지 합쳐서 하나의 variable이다. R과 X, Y는 다른 type variable이고, join "관계"다. MX, RY는 각각 `&mut`, `&`인 type variable이고 part로 X, Y를 갖는다. 그래서 여기서는 coercion이 일어나는 것이 아니라 semilattice join이 일어나고, `&mut` join `&`는 `&`다.
- join은 part에서도 성립한다. `Option<T>`의 `T`에 대해 질의한다. `T`가 structural이면 join 가능하고, structural이 아니면 join 불가능하다. `let o = if c { Some({x: 10u8}) } else { Some({x: 10u16, y: 10u8}) }`에서: `Option`은 structural이니 합쳐진다. object는 structural이니 합쳐진다. `u16`과 `u8`은 structural이 아니니 type mismatch다.
- structural은 "그 타입이 어떻게 사용되는지 볼 수 있는가"로 정해진다. transparency로 보면 확실하다. Rust에서 `T<U>`가 있을 때, alignment와 size 등 모든 성질이 같다고 가정해도 `T<U = X>`에서 `T<U = Y>`로의 transmute가 UB인 이유는 associated type을 통해 특수화가 가능하기 때문이다. `U`가 `X`일 때의 impl이 존재할 수 있다. 이것은 transparency로 따지면 opaque다. 타입 `U`가 어떤 것이냐에 따라 달라지고, 어떻게 달라지는지 볼 수도 없다. 그러므로 `Vec<X>`에서 `Vec`은 opaque이고 transparent할 수 없다.
- transparent인가 opaque인가는 parametricity다. `Vec<T>`에서 `T`는 impl 특수화가 있을 수 있지만, object는 lang item이라 `x.t`에서 `t`가 다른 방법으로 사용될 수 없다. transparent는 part에 대해 parametric하고 covariant이며, opaque는 그 보장이 없어 invariant다. variance rule까지 말한 것이 맞다. "닿는다"는 정확한 용어가 아니어서 "대입 가능하다"로, "닿는 순서"는 "등급"으로 적는다.
- struct는 opaque로 가정해도 된다. opaque < transparent라서 opaque로 가정해도 안전하다.
- `{x: u8}`과 `{x: u8, y: u8}`의 join이 `y`를 가져서 "`y`가 없는 값이 `y`를 가진 타입을 갖게 된다"는 것은 질문이 아니다. 이것은 타입체커이지 initck가 아니다.
- upper bound의 head들은 join되지 않고 같아야 한다. head가 transparent면 upper bound의 part가 그 자리 part의 upper bound가 되고, opaque면 같은 variable이다. `let a; g(&a);`에서 `g(&[u8])`이면 `a`는 `[u8]`이다. 물론 `[u8]`은 못 만드니 `a`를 init할 수 없고 initck에서 실패한다.
- 닿는지 확인은 upper bound가 처음 붙은 자리에서, part까지 모두 정해진 뒤에 타입 전체로 한 번 한다. `let a: Vec<u8>; g(&a);`에서 A는 `Vec<u8>`이고 RA는 `&A`이니 이것도 정해져 있다. lower bound가 하나니 타입이 정해지고, 정해진 타입 위에서 RA에 `&Vec<T> -> &[T]`를 apply한다.
- `let a: Vec<u8>; let n = first(&a);`에서 `first<U>: &[U] -> U`이고 `as_slice: &Vec<T> -> &[T]`이면: `&a`가 `&Vec<u8>`로 정해진 뒤 `&[U]`에 닿는지 보고, `as_slice`를 적용한 `&[u8]`의 `u8`이 `U`의 lower bound가 되어 `U`와 `n`은 `u8`이다. 닿는지의 판정은 `&a`가 정해져야 실행할 수 있고, 판정이 끝나야 `U`에 lower bound가 생기며, 그래서 `U`는 판정이 끝나기를 기다린다. 맞다.
- 모든 조각은 서로 다른 type variable이고, 그 type variable에서 타입이 정해질 수 있으면 정한다. 경우는 둘이다. 교착이 없고 SCC가 노드 하나일 때, 교착이 있고 SCC 안의 노드가 여러 개일 때. 둘째의 위상이 몇 개인지를 봐야 한다. 위상이 무한히 만들어질 수 있으면 잘못된 방식이다. 첫째는 둘째의 위상 중 하나이기도 하다.
- 순서 없이 풀려고 하니 어려운 것이다. `put(&a, 0u8)`에서 `0u8`을 먼저 적용하고 `&a`를 적용할 수도 있지만, 다른 argument가 있을 때 순서가 생길 수 있다. 전부 다 collect하고 한 번에 정해야 하고, hole이 있는 type variable을 한 번에 결정하는 방법이 hole이 없는 것의 일반화로 있어야 한다.
- 호출이 자신의 결과에 의존하는 것(`acc = id(acc)`)은 노드 하나짜리 경우다. 직교하는 위상이라 하나의 노드로 풀면 풀린다.
- 노드가 "생성자를 갖는다"는 것은 텍스트가 그 노드에 head를 적었거나, 생성자를 갖는 lower bound가 있다는 것이다. 대안을 고르는 노드가 묻는 "lower bound가 있는가"가 이것이다. 맞는 것 같다.
- lower bound가 없는 노드와 그 upper bound 사이에는 순서를 두지 않는다. 노드는 자기 lower bound에 의존하고, lower bound가 없는 노드는 자기 upper bound에 의존하며, 그렇게 서로 의존하는 SCC가 lower bound 관계뿐이면 한 노드로 합친다. `let x; let b = if c { x } else { 0u8 };`는 둘 다 `u8`이고, `let y; g(&y); let z = y;`는 `g(&[u8])`이면 둘 다 `[u8]`이다. 좋다.
- 다음 여섯은 제안을 그대로 받았다. (1) join에서 `!`는 가장 작은 원소이고, 대안을 고르는 노드가 묻는 "생성자를 갖는다"에서 `!`가 적힌 노드는 갖지 않는 것으로 친다. (2) part끼리의 관계는 생성자마다 다르다: `&`, tuple, array, slice, `Option`, `Result`, `Error`, enum, object는 covariant이고, `&mut`의 target과 `Fn`의 parameter와 결과는 invariant이며, extern 타입과 struct는 opaque다. (3) hole이 있는 호출은 호출 하나를 한 단위로 한 번에 정한다. (4) 후보의 조건은 호출 결과의 upper bound에 의존하지 않는다. (5) "구조는 순환할 수 있고 한 번에 정해진다"는 서로 의존하는 노드들을 SCC로 한 번에 정한다는 뜻이다. (6) adjustment는 풀이 안의 노드이고, "HIR이 푼다"는 예전 답을 대신한다.
- suffix 없는 literal은 Rust의 `{integer}`와 비슷하게 동작한다. 실제 lower bound가 존재하는 것이 아니라, 전체 타입 공간의 크기를 결정하는 domain 레벨에서 결정한다.
- domain 밖이면 거절한다. 정확히는 두 domain의 교집합을 고르는데, 교집합이 존재하지 않으니 거절이다. literal의 domain ∧ 다른 domain = {} 이면 empty domain이다. fallback이 domain 밖인 것도 마찬가지다. domain은 유한 타입 공간이고, 그 타입 공간 안에 못 들어가면 틀린 것이다.
- 확실히 안 되는 것만 지운다는 것도 좋다. 다만 "확실히 안 되는"이라는 문장 자체는 타입 시스템을 만드는 데 도움이 되지 않는다. 규칙은 이것이다: 대안의 조건이 의존하는 것이 정해졌으면 그 조건을 계산하고, 거짓인 대안을 제거한다. 조건의 계산이 아닌 추론(두 후보가 같은 것을 돌려주니 결과는 그것이다)은 하지 않는다.
- 받아들이는 범위가 좁은 것은 상관없다. 값을 따라 자기 자신에 닿는 재귀(`let w = |g| g(g); w(w);`)는 거절해도 된다.
- 타입은 동치류다. 각 타입은 구조가 있고, 구조가 없는 타입도 있다. 구조가 없는 타입에서 끝나므로 유한하다. 구조는 순환할 수 있고 한 번에 정해진다.
- part 가운데 하나가 자기 자신인 노드(`x = Some(x)`)는 무한히 순환하는 노드다. part가 존재한다는 것은 그 part에 자기 자신을 대입하면 그 part가 다시 존재한다는 것이라, 고정점이 없다.
- 그런 순환은 노드를 실제로 합치지 않고, 테스트로서 "합쳐 보고 순환인가?"를 질의한다. 깊이 논증은 맞다. join은 합칠 때마다 커지므로 하한이 있다. 이 하한은 lower bound 관계가 아니라 말 그대로 공간 크기의 하한이다(그게 그것이긴 하다).
- 질의는 충분히 늦게 한다. fixpoint에 도달하면 질의를 먼저 하고, 그다음에 실제 풀이를 한다. 그러면 질의를 통과하고 규칙대로 풀었을 때 안 풀리는 것이 있으면 버그다.
- 전체를 질의할 필요는 없다. 이미 풀린 것은 질의가 필요 없고, 풀려는 것만 질의하면 된다. 그러면 O(n)이 유지될 것이다. SCC를 store 안에서 점진적으로 유지해야 한다는 것까지 적어 둔다.
