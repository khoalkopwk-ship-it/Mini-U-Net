# V5 Stage A geometry notes

## Landmark damping

Let garment control points be `s_i` and requested body points be `d_i`.
Compute a least-squares proper similarity transform `T(s) = a s R + t`
with positive scale `a` and rotation `R` (reflection is disallowed). Candidate
destinations are

`d_i(λ) = T(s_i) + λ (d_i - T(s_i))`, for `0 ≤ λ ≤ 1`.

The implementation searches for the largest validated `λ`. This keeps as much
of the body-aware fit as the current topology allows while moving unsafe local
deformation toward a product-proportion-preserving transform.

## Triangle and edge checks

For each fixed source/destination triangle, signed double area is
`A₂(p₀,p₁,p₂) = (p₁-p₀) × (p₂-p₀)`. A sign change indicates a flip; near-zero
area indicates a degenerate triangle. Edge stretch is `r = ||d_i-d_j|| /
||s_i-s_j||`; the implementation normalizes it by the garment-to-person global
scale and rejects excessive expansion or compression.

The destination outline is checked for segment intersections, and the source
outline is checked as well so a malformed garment contour cannot silently be
warped. TPS evaluates the determinant of the sampled inverse-map Jacobian;
non-positive determinants indicate a fold-over and reject that candidate.

These are geometric validity checks, not a model of fabric physics. Passing
them does not prove visual realism or physical fit.
