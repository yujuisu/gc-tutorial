import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Cauchy–Schwarz and signature (2D demo)

A vector is a pair `(x, y)`. The signature is a pair of signs `(s₁, s₂)`:
  Euclidean  (+, +)   Lorentzian (+, -)
The bilinear form is  B(u, v) = s₁·uₓ·vₓ + s₂·u_y·v_y,  and  q(v) = B(v, v).
-/

namespace SigDemo

/-- A 2D vector. -/
structure Vec where
  x : ℝ
  y : ℝ

/-- Signature-parameterized bilinear form.
    This is the canonical grade-1 inner product in `Cl(s₁, s₂)` restricted to vectors. -/
def B (s₁ s₂ : ℝ) (u v : Vec) : ℝ :=
  s₁ * u.x * v.x + s₂ * u.y * v.y

/-- Quadratic form q(v) = B(v, v), induced by the same canonical pairing in `Cl(s₁, s₂)`. -/
def q (s₁ s₂ : ℝ) (v : Vec) : ℝ := B s₁ s₂ v v

/-- The quadratic form expanded: q(v) = s₁ x² + s₂ y². -/
theorem q_eq (s₁ s₂ : ℝ) (v : Vec) : q s₁ s₂ v = s₁ * v.x ^ 2 + s₂ * v.y ^ 2 := by
  unfold q B
  ring

/-- Key identity (Lagrange), valid for EVERY signature:
    q(u)·q(v) − B(u,v)² = s₁·s₂·(uₓ v_y − u_y vₓ)².
    The sign of s₁·s₂ decides everything. -/
theorem lagrange (s₁ s₂ : ℝ) (u v : Vec) :
    q s₁ s₂ u * q s₁ s₂ v - (B s₁ s₂ u v) ^ 2
      = s₁ * s₂ * (u.x * v.y - u.y * v.x) ^ 2 := by
  unfold q B
  ring

/-- Cauchy–Schwarz when the signature is definite (s₁ s₂ ≥ 0, e.g. Euclidean). -/
theorem cauchy_schwarz_definite (s₁ s₂ : ℝ) (h : 0 ≤ s₁ * s₂) (u v : Vec) :
    (B s₁ s₂ u v) ^ 2 ≤ q s₁ s₂ u * q s₁ s₂ v := by
  -- Step 1: rewrite the gap using the Lagrange identity.
  have key := lagrange s₁ s₂ u v
  -- Step 2: the gap is (s₁ s₂) times a square, so it is non-negative.
  have sq : 0 ≤ (u.x * v.y - u.y * v.x) ^ 2 := sq_nonneg _
  have gap : 0 ≤ s₁ * s₂ * (u.x * v.y - u.y * v.x) ^ 2 := mul_nonneg h sq
  -- Step 3: conclude.
  linarith

/-- Euclidean case (+, +): ⟨u,v⟩² ≤ ⟨u,u⟩⟨v,v⟩. -/
theorem cauchy_schwarz_euclidean (u v : Vec) :
    (B 1 1 u v) ^ 2 ≤ q 1 1 u * q 1 1 v :=
  cauchy_schwarz_definite 1 1 (by norm_num) u v

/-- Lorentzian signature (s₁ s₂ < 0): the inequality REVERSES. -/
theorem reverse_indefinite (s₁ s₂ : ℝ) (h : s₁ * s₂ ≤ 0) (u v : Vec) :
    q s₁ s₂ u * q s₁ s₂ v ≤ (B s₁ s₂ u v) ^ 2 := by
  have key := lagrange s₁ s₂ u v
  have sq : 0 ≤ (u.x * v.y - u.y * v.x) ^ 2 := sq_nonneg _
  have gap : s₁ * s₂ * (u.x * v.y - u.y * v.x) ^ 2 ≤ 0 :=
    mul_nonpos_of_nonpos_of_nonneg h sq
  linarith

/-- Concrete counterexample in signature (+, -):
    u = (1, 0) is timelike, v = (1, 1) is null (q v = 0).
    B(u,v)² = 1  but  q(u)·q(v) = 0, so  B² ≤ q q  is FALSE. -/
theorem counterexample_minkowski :
    ¬ ((B 1 (-1) ⟨1, 0⟩ ⟨1, 1⟩) ^ 2 ≤ q 1 (-1) ⟨1, 0⟩ * q 1 (-1) ⟨1, 1⟩) := by
  -- Unfold definitions to plain arithmetic.
  unfold q B
  -- Goal is now ¬ (1)^2 ≤ 1 * 0; numerics decide it.
  norm_num

/-- Why positive-definiteness matters: in (+, -) the form q takes all signs. -/
theorem q_signs_minkowski :
    q 1 (-1) (⟨1, 0⟩ : Vec) > 0 ∧ q 1 (-1) (⟨0, 1⟩ : Vec) < 0 ∧ q 1 (-1) (⟨1, 1⟩ : Vec) = 0 := by
  refine ⟨?_, ?_, ?_⟩ <;> unfold q B <;> norm_num

/-- Reverse Cauchy–Schwarz whenever the product `q u * q v` is nonpositive,
    for any signature. Only `B² ≥ 0` is needed. -/
theorem reverse_of_nonpos (s₁ s₂ : ℝ) (u v : Vec)
    (h : q s₁ s₂ u * q s₁ s₂ v ≤ 0) :
    q s₁ s₂ u * q s₁ s₂ v ≤ (B s₁ s₂ u v) ^ 2 :=
  le_trans h (sq_nonneg _)

/-- If `q u` and `q v` have opposite signs, the inequality reverses strictly. -/
theorem reverse_of_opposite_signs (s₁ s₂ : ℝ) (u v : Vec)
    (h : (0 < q s₁ s₂ u ∧ q s₁ s₂ v < 0) ∨ (q s₁ s₂ u < 0 ∧ 0 < q s₁ s₂ v)) :
    q s₁ s₂ u * q s₁ s₂ v < (B s₁ s₂ u v) ^ 2 := by
  have hneg : q s₁ s₂ u * q s₁ s₂ v < 0 := by
    rcases h with ⟨hu, hv⟩ | ⟨hu, hv⟩
    · exact mul_neg_of_pos_of_neg hu hv
    · exact mul_neg_of_neg_of_pos hu hv
  exact lt_of_lt_of_le hneg (sq_nonneg _)

/-- In signature (+, -), if `u` is timelike and `v` is orthogonal to `u`,
    then `q(v) ≤ 0` (so `v` is spacelike or null). -/
theorem ortho_to_timelike_nonpos_minkowski (u v : Vec)
    (hu : 0 < q 1 (-1) u)
    (horth : B 1 (-1) u v = 0) :
    q 1 (-1) v ≤ 0 := by
  have hrev : q 1 (-1) u * q 1 (-1) v ≤ (B 1 (-1) u v) ^ 2 :=
    reverse_indefinite 1 (-1) (by norm_num) u v
  have hmul : q 1 (-1) u * q 1 (-1) v ≤ 0 := by
    simpa [horth] using hrev
  have hu_nonneg : 0 ≤ q 1 (-1) u := le_of_lt hu
  by_contra hv_pos
  have hv : 0 < q 1 (-1) v := lt_of_not_ge hv_pos
  have hmul_pos : 0 < q 1 (-1) u * q 1 (-1) v := mul_pos hu hv
  exact (not_lt_of_ge hmul) hmul_pos

/-- Strict version via `reverse_of_opposite_signs`:
    orthogonal to timelike implies spacelike when `q(v) ≠ 0`. -/
theorem ortho_to_timelike_spacelike_minkowski (u v : Vec)
    (hu : 0 < q 1 (-1) u)
    (horth : B 1 (-1) u v = 0)
    (hv_nonzero : q 1 (-1) v ≠ 0) :
    q 1 (-1) v < 0 := by
  have hv_nonpos : q 1 (-1) v ≤ 0 :=
    ortho_to_timelike_nonpos_minkowski u v hu horth
  have hv_neg : q 1 (-1) v < 0 := lt_of_le_of_ne hv_nonpos hv_nonzero
  have hstrict : q 1 (-1) u * q 1 (-1) v < (B 1 (-1) u v) ^ 2 :=
    reverse_of_opposite_signs 1 (-1) u v (Or.inl ⟨hu, hv_neg⟩)
  have hprod_neg : q 1 (-1) u * q 1 (-1) v < 0 := by
    simpa [horth] using hstrict
  nlinarith

end SigDemo
