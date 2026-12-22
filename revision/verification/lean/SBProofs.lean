/-!
Machine-checked facts behind the SB MaxCut code (Lean 4 core only, no Mathlib).
Graph: weights `A i j` (any integers), spins `s i ∈ {+1, -1}`, indices `0 … n-1`.
1. `cut_identity`  : 2 · (cut counted over ordered pairs) = W − sᵀAs, the formula every solver uses.
2. `flip_gain`     : flipping spin k changes the ordered-pair cut by 2 · s_k · h_k, h = A s
                     (i.e. the undirected cut changes by s_k h_k, the tabu/SA move gain),
                     for symmetric A with zero diagonal.
3. `rshift_round_error` / `floor_shift_error` : INT8 shifts. Round-to-nearest (x + d/2) >> s has
   error in [−d/2, d/2); the old floor shift x >> s has error in [0, d), always one-sided.
-/

def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

theorem sumTo_add (n : Nat) (f g : Nat → Int) :
    sumTo n (fun i => f i + g i) = sumTo n f + sumTo n g := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo, ih]; grind

theorem sumTo_mul (n : Nat) (c : Int) (f : Nat → Int) :
    sumTo n (fun i => c * f i) = c * sumTo n f := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo, ih]; grind

theorem sumTo_neg (n : Nat) (f : Nat → Int) :
    sumTo n (fun i => - f i) = - sumTo n f := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo, ih]; grind

theorem sumTo_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) :
    sumTo n f = sumTo n g := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih =>
    simp only [sumTo]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumTo_zero (n : Nat) : sumTo n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp [sumTo, ih]

/-- Picking out one term: Σ_{i<n} [i = k] f i = f k for k < n. -/
theorem sumTo_single (n k : Nat) (hk : k < n) (f : Nat → Int) :
    sumTo n (fun i => if i = k then f i else 0) = f k := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumTo]
    by_cases h : k = n
    · subst h
      have : sumTo k (fun i => if i = k then f i else 0) = 0 := by
        have := sumTo_congr k (fun i => if i = k then f i else 0) (fun _ => 0)
          (fun i hi => by simp; omega)
        rw [this]; clear this; induction k <;> simp_all [sumTo]
      simp [this]
    · rw [ih (by omega)]; simp [Ne.symm h]

def IsSpin (s : Nat → Int) : Prop := ∀ i, s i = 1 ∨ s i = -1

/-- Ordered-pair cut: Σ_i Σ_j A_ij · [s_i ≠ s_j]  (each undirected edge counted twice). -/
def cut2 (n : Nat) (A : Nat → Nat → Int) (s : Nat → Int) : Int :=
  sumTo n (fun i => sumTo n (fun j => if s i ≠ s j then A i j else 0))

def W (n : Nat) (A : Nat → Nat → Int) : Int := sumTo n (fun i => sumTo n (fun j => A i j))
def Q (n : Nat) (A : Nat → Nat → Int) (s : Nat → Int) : Int :=
  sumTo n (fun i => sumTo n (fun j => A i j * s i * s j))
def field (n : Nat) (A : Nat → Nat → Int) (s : Nat → Int) (k : Nat) : Int :=
  sumTo n (fun j => A k j * s j)

theorem pair_identity (a x y : Int) (hx : x = 1 ∨ x = -1) (hy : y = 1 ∨ y = -1) :
    2 * (if x ≠ y then a else 0) = a - a * x * y := by
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> simp <;> omega

/-- 1. The cut formula used by every solver: 2·cut2 = W − sᵀAs (so undirected cut = (W − sᵀAs)/4). -/
theorem cut_identity (n : Nat) (A : Nat → Nat → Int) (s : Nat → Int) (hs : IsSpin s) :
    2 * cut2 n A s = W n A - Q n A s := by
  unfold cut2 W Q
  rw [← sumTo_mul]
  have h1 : ∀ i, 2 * sumTo n (fun j => if s i ≠ s j then A i j else 0)
      = sumTo n (fun j => A i j) + - sumTo n (fun j => A i j * s i * s j) := by
    intro i
    rw [← sumTo_mul, ← sumTo_neg, ← sumTo_add]
    apply sumTo_congr; intro j _
    rw [pair_identity _ _ _ (hs i) (hs j)]; grind
  rw [sumTo_congr n _ _ (fun i _ => h1 i), sumTo_add, sumTo_neg]; grind

def flipSpin (s : Nat → Int) (k : Nat) : Nat → Int := fun i => if i = k then - s i else s i

theorem flipSpin_spin (s : Nat → Int) (k : Nat) (hs : IsSpin s) : IsSpin (flipSpin s k) := by
  intro i; unfold flipSpin; split <;> rcases hs i with h | h <;> simp [h]

/-- Change of sᵀAs when spin k flips (symmetric A, zero diagonal): −4 s_k h_k. -/
theorem Q_flip (n k : Nat) (hk : k < n) (A : Nat → Nat → Int) (s : Nat → Int) (hs : IsSpin s)
    (hsym : ∀ i j, A i j = A j i) (hdiag : A k k = 0) :
    Q n A (flipSpin s k) = Q n A s - 4 * s k * field n A s k := by
  -- s'_i s'_j = s_i s_j − 2[i=k] s_k s_j − 2[j=k] s_i s_k  (+ a diagonal term killed by A_kk = 0)
  have term : ∀ i j, A i j * flipSpin s k i * flipSpin s k j =
      A i j * s i * s j + (-2) * ((if i = k then A i j * s i * s j else 0)
        + (if j = k then A i j * s i * s j else 0)) := by
    intro i j; unfold flipSpin
    by_cases hi : i = k <;> by_cases hj : j = k
    · subst hi; subst hj; simp [hdiag]
    · simp [hi, hj]; grind
    · simp [hi, hj]; grind
    · simp [hi, hj]
  unfold Q
  have row : ∀ i, sumTo n (fun j => A i j * flipSpin s k i * flipSpin s k j) =
      sumTo n (fun j => A i j * s i * s j)
      + (-2) * ((if i = k then sumTo n (fun j => A i j * s i * s j) else 0)
        + (if i = k then 0 else A i k * s i * s k) + (if i = k then A k k * s k * s k else 0)) := by
    intro i
    rw [sumTo_congr n _ _ (fun j _ => term i j), sumTo_add, sumTo_mul, sumTo_add]
    by_cases hi : i = k
    · subst hi
      have : sumTo n (fun j => if j = i then A i j * s i * s j else 0) = A i i * s i * s i :=
        sumTo_single n i hk (fun j => A i j * s i * s j)
      simp [this]
    · simp only [hi, ite_false]
      have : sumTo n (fun j => if j = k then A i j * s i * s j else 0) = A i k * s i * s k :=
        sumTo_single n k hk (fun j => A i j * s i * s j)
      rw [this]
      simp [sumTo_zero]
  rw [sumTo_congr n _ _ (fun i _ => row i), sumTo_add, sumTo_mul, sumTo_add, sumTo_add]
  have e1 : sumTo n (fun i => if i = k then sumTo n (fun j => A i j * s i * s j) else 0)
      = s k * field n A s k := by
    rw [sumTo_single n k hk (fun i => sumTo n (fun j => A i j * s i * s j))]
    unfold field; rw [← sumTo_mul]; apply sumTo_congr; intro j _; grind
  have e2 : sumTo n (fun i => if i = k then (0 : Int) else A i k * s i * s k)
      = s k * field n A s k := by
    have : ∀ i, (if i = k then (0 : Int) else A i k * s i * s k)
        = A i k * s i * s k + - (if i = k then A i k * s i * s k else 0) := by
      intro i; by_cases h : i = k <;> simp [h] <;> grind
    rw [sumTo_congr n _ _ (fun i _ => this i), sumTo_add, sumTo_neg,
        sumTo_single n k hk (fun i => A i k * s i * s k), hdiag]
    unfold field; rw [← sumTo_mul]
    have : sumTo n (fun i => A i k * s i * s k) = sumTo n (fun j => s k * (A k j * s j)) := by
      apply sumTo_congr; intro j _; rw [hsym j k]; grind
    rw [this]; grind
  have e3 : sumTo n (fun i => if i = k then A k k * s k * s k else 0) = 0 := by
    rw [sumTo_single n k hk (fun _ => A k k * s k * s k), hdiag]; simp
  rw [e1, e2, e3]; grind

/-- 2. Flip gain: the ordered-pair cut rises by 2·s_k·h_k (undirected cut by s_k·h_k). -/
theorem flip_gain (n k : Nat) (hk : k < n) (A : Nat → Nat → Int) (s : Nat → Int) (hs : IsSpin s)
    (hsym : ∀ i j, A i j = A j i) (hdiag : A k k = 0) :
    cut2 n A (flipSpin s k) = cut2 n A s + 2 * (s k * field n A s k) := by
  have h1 := cut_identity n A s hs
  have h2 := cut_identity n A (flipSpin s k) (flipSpin_spin s k hs)
  rw [Q_flip n k hk A s hs hsym hdiag] at h2
  grind

/-- 3a. Round-to-nearest shift (x + d/2) >> s, written with d = 2h: error x − q·d ∈ [−h, h). -/
theorem rshift_round_error (x h : Int) (hh : 0 < h) :
    -h ≤ x - ((x + h) / (2 * h)) * (2 * h) ∧ x - ((x + h) / (2 * h)) * (2 * h) < h := by
  have e := Int.emod_def (x + h) (2 * h)
  have n := Int.emod_nonneg (x + h) (by omega : (2 * h) ≠ 0)
  have l := Int.emod_lt_of_pos (x + h) (by omega : 0 < 2 * h)
  constructor <;> grind

/-- 3b. Floor shift x >> s (the original INT8 path): error x − q·d ∈ [0, d), always ≥ 0, i.e. biased. -/
theorem floor_shift_error (x d : Int) (hd : 0 < d) :
    0 ≤ x - (x / d) * d ∧ x - (x / d) * d < d := by
  have e := Int.emod_def x d
  have n := Int.emod_nonneg x (by omega : d ≠ 0)
  have l := Int.emod_lt_of_pos x hd
  constructor <;> grind
