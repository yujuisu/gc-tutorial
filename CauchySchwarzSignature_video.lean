import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Why is "orthogonal to timelike" spacelike?   (video working copy)

Signature (s₁, s₂):  Euclidean (+, +)   Lorentzian (+, -)
B(u, v) = s₁·uₓ·vₓ + s₂·u_y·v_y,   q(v) = B(v, v).

Beats:  [A] definitions  →  [B] Lagrange identity  →  [C] sign flip
        →  [D] counterexample  →  [E] the target theorem  →  [F] back to the cone.
`sorry` marks what is typed live on camera. Answers are in VIDEO_SCRIPT.md.
-/

namespace SigDemo

structure Vec where
  x : ℝ
  y : ℝ

/-! ## [A] Definitions (already written; just read them aloud) -/

def B (s₁ s₂ : ℝ) (u v : Vec) : ℝ :=
  s₁ * u.x * v.x + s₂ * u.y * v.y

def q (s₁ s₂ : ℝ) (v : Vec) : ℝ := B s₁ s₂ v v

/-- Warm-up: q(v) = s₁ x² + s₂ y². Shows the "unfold then ring" pattern. -/
theorem q_eq (s₁ s₂ : ℝ) (v : Vec) : q s₁ s₂ v = s₁ * v.x ^ 2 + s₂ * v.y ^ 2 := by
  unfold q B
  ring

/-! ## [B] The one identity that explains everything -/

/-- q(u)·q(v) − B(u,v)² = s₁·s₂·(uₓ v_y − u_y vₓ)².  Valid for EVERY signature. -/
theorem lagrange (s₁ s₂ : ℝ) (u v : Vec) :
    q s₁ s₂ u * q s₁ s₂ v - (B s₁ s₂ u v) ^ 2
      = s₁ * s₂ * (u.x * v.y - u.y * v.x) ^ 2 := by
  unfold q B
  ring

/-! ## [C] The sign of s₁·s₂ decides the direction of the inequality -/

/-- Definite signature (s₁ s₂ ≥ 0, e.g. Euclidean): usual Cauchy–Schwarz. -/
theorem cauchy_schwarz_definite (s₁ s₂ : ℝ) (h : 0 ≤ s₁ * s₂) (u v : Vec) :
    (B s₁ s₂ u v) ^ 2 ≤ q s₁ s₂ u * q s₁ s₂ v := by
  have key := lagrange s₁ s₂ u v
  have sq : 0 ≤ (u.x * v.y - u.y * v.x) ^ 2 := sq_nonneg _
  have gap : 0 ≤ s₁ * s₂ * (u.x * v.y - u.y * v.x) ^ 2 := by
    apply mul_nonneg h sq
  linarith

/-- Indefinite signature (s₁ s₂ ≤ 0): the inequality REVERSES.
    Same proof shape as above, one sign flipped. -/
theorem reverse_indefinite (s₁ s₂ : ℝ) (h : s₁ * s₂ ≤ 0) (u v : Vec) :
    q s₁ s₂ u * q s₁ s₂ v ≤ (B s₁ s₂ u v) ^ 2 := by
  have key := lagrange s₁ s₂ u v
  have sq : 0 ≤ (u.x * v.y - u.y * v.x) ^ 2 := sq_nonneg _
  have gap : s₁ * s₂ * (u.x * v.y - u.y * v.x) ^ 2 ≤ 0 := by
    apply mul_nonpos_of_nonpos_of_nonneg h sq
  linarith

/-! ## [D] Close the loop with the notebook's surprise -/

/-- u = (1,0) timelike, v = (1,1) null: B² = 1 but q(u)·q(v) = 0. -/
theorem counterexample_minkowski :
    ¬ ((B 1 (-1) ⟨1, 0⟩ ⟨1, 1⟩) ^ 2 ≤ q 1 (-1) ⟨1, 0⟩ * q 1 (-1) ⟨1, 1⟩) := by
  sorry

/-! ## [E] Payoff -/

/-- Opposite signs of q force a strict reversal (needs only B² ≥ 0). -/
theorem reverse_of_opposite_signs (s₁ s₂ : ℝ) (u v : Vec)
    (h : (0 < q s₁ s₂ u ∧ q s₁ s₂ v < 0) ∨ (q s₁ s₂ u < 0 ∧ 0 < q s₁ s₂ v)) :
    q s₁ s₂ u * q s₁ s₂ v < (B s₁ s₂ u v) ^ 2 := by
  have hneg : q s₁ s₂ u * q s₁ s₂ v < 0 := by
    sorry
  sorry

/-- Timelike u, v ⟂ u  ⟹  q(v) ≤ 0. -/
theorem ortho_to_timelike_nonpos_minkowski (u v : Vec)
    (hu : 0 < q 1 (-1) u)
    (horth : B 1 (-1) u v = 0) :
    q 1 (-1) v ≤ 0 := by
  have hrev : q 1 (-1) u * q 1 (-1) v ≤ (B 1 (-1) u v) ^ 2 := by
    apply reverse_indefinite
    norm_num
  sorry

/-- THE TARGET: orthogonal to timelike
⟹ spacelike, if non-null. -/
theorem ortho_to_timelike_spacelike_minkowski (u v : Vec)
    (hu : 0 < q 1 (-1) u)
    (horth : B 1 (-1) u v = 0)
    (hv_nonzero : q 1 (-1) v ≠ 0) :
    q 1 (-1) v < 0 := by
  sorry

/-! ## [F] Back to the cone picture

Cone picture                              Lean
------------------------------------      -------------------------------------------
u inside the light cone (timelike)        `hu : 0 < q 1 (-1) u`
v ⟂ u  (v is u's mirror image)            `horth : B 1 (-1) u v = 0`
the cone exists: (+,-) signature          `s₁ * s₂ ≤ 0`
"u and v sit on opposite sides            `lagrange` with B = 0:
 of the cone"                               q(u)·q(v) = s₁ s₂ · det² ≤ 0
inside reflects to outside                `ortho_to_timelike_nonpos_minkowski`
v is not on the cone                      `hv_nonzero : q 1 (-1) v ≠ 0`

Euclidean:  B = |u||v| cos θ  so  B² ≤ q q   (Cauchy–Schwarz,         |cos θ| ≤ 1)
Inside cone: B = |u||w| cosh φ so  B² ≥ q q   (reversed Cauchy–Schwarz, cosh φ ≥ 1)
No right angle fits inside the cone. -/

/-- The cone picture as one statement: two timelike vectors are never orthogonal. -/
theorem timelike_not_orthogonal (u w : Vec)
    (hu : 0 < q 1 (-1) u) (hw : 0 < q 1 (-1) w) :
    B 1 (-1) u w ≠ 0 := by
  sorry

/-- The mirror of a timelike vector never lands on the cone:
    if u is timelike, v ⟂ u and q(v) = 0, then v = 0.
    So `hv_nonzero` in the target theorem only rules out v = 0. -/
theorem ortho_null_is_zero (u v : Vec)
    (hu : 0 < q 1 (-1) u) (horth : B 1 (-1) u v = 0) (hv : q 1 (-1) v = 0) :
    v.x = 0 ∧ v.y = 0 := by
  have key := lagrange 1 (-1) u v
  rw [horth, hv] at key
  have hdet : u.x * v.y - u.y * v.x = 0 := by
    nlinarith [sq_nonneg (u.x * v.y - u.y * v.x)]
  unfold q B at hu
  unfold B at horth
  have h1 : v.x * (u.x * u.x - u.y * u.y) = 0 := by
    linear_combination u.x * horth + u.y * hdet
  have h2 : v.y * (u.x * u.x - u.y * u.y) = 0 := by
    linear_combination u.y * horth + u.x * hdet
  have hne : u.x * u.x - u.y * u.y ≠ 0 := by nlinarith
  exact ⟨(mul_eq_zero.mp h1).resolve_right hne, (mul_eq_zero.mp h2).resolve_right hne⟩

end SigDemo
