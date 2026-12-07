import Mathlib

/-!
# Plane reduction: why the 2D proof is enough   (video working copy)
`sorry` marks what is typed live on camera. Answers are in PlaneReduction.lean.

Spacetime = ℝ × E: one time coordinate, and ANY inner-product space E for space
(E = ℝ is the 2D file, E = ℝ³ is 4D spacetime).
B(u, v) = u.1 * v.1 - ⟪u.2, v.2⟫,   q(v) = B(v, v).

Step 1 (pure algebra, any dimension): split v = c • u + w with w ⟂ u.
        Then  q(u) q(v) - B(u,v)² = q(u) q(w).
        The problem lives on the plane span(u, v), with orthogonal basis (u, w).
Step 2 (the ONE-timelike-dimension input): if q(u) > 0 and w ⟂ u, then q(w) ≤ 0.
        This is Euclidean Cauchy–Schwarz on the space part.
Step 3: combine. Reversed Cauchy–Schwarz, and the target theorem, in every dimension.
-/

open scoped RealInnerProductSpace

namespace PlaneReduction

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def B (u v : ℝ × E) : ℝ := u.1 * v.1 - (⟪u.2, v.2⟫ : ℝ)

def q (v : ℝ × E) : ℝ := B v v

theorem B_comm (u v : ℝ × E) : B u v = B v u := by
  unfold B
  rw [real_inner_comm]
  ring

theorem B_sub_smul (x v u : ℝ × E) (c : ℝ) : B x (v - c • u) = B x v - c * B x u := by
  unfold B
  simp only [Prod.fst_sub, Prod.snd_sub, Prod.smul_fst, Prod.smul_snd, smul_eq_mul,
    inner_sub_right, inner_smul_right]
  ring

/-- The part of v orthogonal to u: v with its u-component removed. -/
noncomputable def perp (u v : ℝ × E) : ℝ × E := v - (B u v / q u) • u

/-! ## Step 1: plane reduction (algebra only) -/

theorem B_perp (u v : ℝ × E) (hu : q u ≠ 0) : B u (perp u v) = 0 := by
  have h : B u (perp u v) = B u v - (B u v / q u) * B u u := B_sub_smul _ _ _ _
  rw [h]
  have : B u u = q u := rfl
  rw [this]
  field_simp
  ring

theorem q_perp (u v : ℝ × E) (hu : q u ≠ 0) :
    q (perp u v) = q v - B u v ^ 2 / q u := by
  have h0 : B (perp u v) u = 0 := by rw [B_comm]; exact B_perp u v hu
  have h1 : q (perp u v) = B (perp u v) v - (B u v / q u) * B (perp u v) u :=
    B_sub_smul _ _ _ _
  have h2 : B v (perp u v) = B v v - (B u v / q u) * B v u := B_sub_smul _ _ _ _
  rw [h1, h0, B_comm (perp u v) v, h2, B_comm v u]
  have : B v v = q v := rfl
  rw [this]
  field_simp
  ring

/-- All the action is on the plane: the gap is q(u) times q of the orthogonal part. -/
theorem gap_eq (u v : ℝ × E) (hu : q u ≠ 0) :
    q u * q v - B u v ^ 2 = q u * q (perp u v) := by
  sorry  -- LIVE: rw [q_perp u v hu]; field_simp

/-! ## Step 2: the one-timelike-dimension input -/

/-- Timelike u, w ⟂ u  ⟹  w is not timelike. Euclidean Cauchy–Schwarz on the space part. -/
theorem q_nonpos_of_orth (u w : ℝ × E) (hu : 0 < q u) (h : B u w = 0) : q w ≤ 0 := by
  simp only [q, B] at *
  have hcs := real_inner_mul_inner_self_le u.2 w.2
  have hin : (⟪u.2, w.2⟫ : ℝ) = u.1 * w.1 := by linarith
  rw [hin, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at hcs
  rw [real_inner_self_eq_norm_sq] at hu ⊢
  by_contra hw
  push Not at hw
  have hn : 0 ≤ ‖u.2‖ ^ 2 := by positivity
  have hm : 0 ≤ ‖w.2‖ ^ 2 := by positivity
  nlinarith [mul_pos (by linarith : 0 < u.1 * u.1 - ‖u.2‖ ^ 2)
    (by linarith : 0 < w.1 * w.1 - ‖w.2‖ ^ 2)]

/-! ## Step 3: put them together -/

/-- Reversed Cauchy–Schwarz when one vector is timelike, in ANY number of space dimensions. -/
theorem reverse_cs (u v : ℝ × E) (hu : 0 < q u) : q u * q v ≤ B u v ^ 2 := by
  sorry
  -- LIVE: have hgap := gap_eq u v hu.ne'
  --       have hperp := q_nonpos_of_orth u (perp u v) hu (B_perp u v hu.ne')
  --       nlinarith [mul_nonpos_of_nonneg_of_nonpos hu.le hperp]

/-- The video's target theorem, for ℝ × E. -/
theorem ortho_to_timelike_spacelike (u v : ℝ × E) (hu : 0 < q u) (horth : B u v = 0)
    (hv : v ≠ 0) : q v < 0 := by
  have hle := q_nonpos_of_orth u v hu horth
  refine lt_of_le_of_ne hle ?_
  intro hq
  -- q v = 0 and v ⟂ u forces v = 0: Euclidean Cauchy–Schwarz is strict here
  simp only [q, B] at *
  have hcs := real_inner_mul_inner_self_le u.2 v.2
  have hin : (⟪u.2, v.2⟫ : ℝ) = u.1 * v.1 := by linarith
  rw [hin, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at hcs
  rw [real_inner_self_eq_norm_sq] at hu hq
  apply hv
  have h1 : v.1 * v.1 = ‖v.2‖ ^ 2 := by linarith
  have hn : 0 ≤ ‖u.2‖ ^ 2 := by positivity
  have hv2 : ‖v.2‖ ^ 2 = 0 := by
    by_contra hne
    have hpos : 0 < ‖v.2‖ ^ 2 := lt_of_le_of_ne (by positivity) (Ne.symm hne)
    nlinarith [mul_pos (by linarith : 0 < u.1 * u.1 - ‖u.2‖ ^ 2) hpos]
  have hv1 : v.1 = 0 := by nlinarith
  have hv2' : v.2 = 0 := by simpa using hv2
  exact Prod.ext hv1 hv2'

end PlaneReduction
