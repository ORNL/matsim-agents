# Refractory-metal physics references

These files hold reference values for checking an MLIP's near-equilibrium physics on
bcc W, Mo, Ta, V and Cr, and on hcp Hf. Pass a file to
`scripts/diagnostics/mlip_physics_eval.py --reference`:

- [exp.yaml](exp.yaml): experiment. Values are at 0 K, or zero-point corrected, where
  available.
- [pbe.yaml](pbe.yaml): DFT-PBE, the functional used for the OMat24 training data.
- [gate.yaml](gate.yaml): pass/fail limits against `pbe.yaml`, applied by
  `scripts/diagnostics/mlip_qualification_gate.py`.
- [gate-magnetic.yaml](gate-magnetic.yaml): the same limits for a model with moment inputs
  evaluated with Cr AFM (`--crystal Cr:bcc:A:afm=M`). Cr's B and C_ij are then gated, and its
  NM lattice constant is not.

Keys match the evaluator's output: `a_A`, `B_EOS_GPa`, `C11_GPa` …, `nu_<point>_max_THz`
and `alpha_L_300K_1e-6_per_K`. See [docs/hydragnn-stress-and-phonons.md](../../docs/hydragnn-stress-and-phonons.md).

Each value was read from the primary paper or from tabulated open data, not quoted
from memory. Collected 2026-12-04.

## Caveats

- **Phonon values digitized from figures.** W comes from Larose & Brockhouse 1976
  (doi:10.1139/p76-215) as replotted in R3. V and Cr come from the original figures.
  The digitizing error is about ±0.05–0.15 THz.
- **bcc P point.** The three branches are degenerate at P, so there is one frequency.
- **N point.** The reference is the highest N branch (longitudinal).
- **Mo elastic constants.** The two experimental sets disagree by about 12%.
  `exp.yaml` uses the CRC room-temperature set (via R3). The R8 0 K set is
  450.0/172.9/125.0 GPa.
- **Cr magnetism.** Cr is an incommensurate spin-density-wave antiferromagnet
  (T_N = 311 K, 0.60 μB). The PBE B and C_ij in `pbe.yaml` are for the AFM state (R2,
  R6), and no non-magnetic PBE C_ij was found. MLIPs fitted to non-magnetic PBE give
  C11 ≈ 444–527 GPa (R5), against 391 GPa measured at 77 K. Expect a non-magnetic
  model to be too stiff.
- **Hf.** The samples contained 4% Zr (R11). Experimental a and c were not found
  separately; the 0 K atomic volume is 22.30 Å³/atom (R1).
- **Thermal expansion.** No reliable α at about 1000 K was found. Only 300 K values
  are listed.

## Other values not in the YAML files

- Room-temperature experimental C11/C12/C44 (GPa):

  | metal | C11 | C12 | C44 | source |
  |---|---|---|---|---|
  | W | 523.3 | 204.5 | 160.7 | R8 |
  | Ta | 260.9 | 157.4 | 81.8 | R8 |
  | V | 228.0 | 118.8 | 42.6 | R9 |
  | Cr (298 K) | 350 | 67.8 | 100.8 | R10 |

  Hf at 298 K: C11/C12/C13/C33/C44 = 181.1/77.2/66.1/196.9/55.7 GPa (R11).
- Room-temperature lattice constants (Å, via R3): W 3.165, Mo 3.147, Ta 3.303,
  V 3.024. Cr AF1: 2.884 (R7).
- W phonon transverse N branches: 4.41 and 4.10 THz. The digitized curves do not say
  which is which.
- Ta phonon N branches: 4.35, 4.35 and 2.63 THz.

## References

- R1. Lejaeghere et al., Crit. Rev. Solid State Mater. Sci. 39, 1 (2014),
  doi:10.1080/10408436.2013.772503; github.com/molmod/DeltaCodesDFT `history/exp.txt`.
- R2. DeltaCodesDFT `WIEN2k.txt` (PBE, WIEN2k 13.1; Cr is AFM) and `CIFs/Hf.cif`.
- R3. Byggmästar, Nordlund, Djurabekova, Phys. Rev. Materials 4, 093802 (2020),
  doi:10.1103/PhysRevMaterials.4.093802.
- R4. Byggmästar et al., Acta Mater. 296, 121276 (2025), arXiv:2412.13750.
- R5. Byggmästar et al., arXiv:2603.04147 (2026), SI Tables S2–S4.
- R6. Ma & Dudarev, Phys. Rev. Materials 3, 013605 (2019),
  doi:10.1103/PhysRevMaterials.3.013605.
- R7. Hafner et al., Phys. Rev. B 65, 184432 (2002), doi:10.1103/PhysRevB.65.184432.
- R8. Featherston & Neighbours, Phys. Rev. 130, 1324 (1963), doi:10.1103/PhysRev.130.1324.
- R9. Alers, Phys. Rev. 119, 1532 (1960), doi:10.1103/PhysRev.119.1532.
- R10. Bolef & de Klerk, Phys. Rev. 129, 1063 (1963), doi:10.1103/PhysRev.129.1063.
- R11. Fisher & Renken, Phys. Rev. 135, A482 (1964), doi:10.1103/PhysRev.135.A482.
- R12. Zarestky et al., Phys. Rev. B 28, 697 (1983), doi:10.1103/PhysRevB.28.697.
- R13. Woods, Phys. Rev. 136, A781 (1964), doi:10.1103/PhysRev.136.A781.
- R14. Bosak et al., Phys. Rev. B 78, 020301(R) (2008), doi:10.1103/PhysRevB.78.020301.
- R15. Shaw & Muhlestein, Phys. Rev. B 4, 969 (1971), doi:10.1103/PhysRevB.4.969.
- R16. White & Andrikidis, Phys. Rev. B 53, 8145 (1996), doi:10.1103/PhysRevB.53.8145.
