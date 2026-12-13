module

import all Information
import all TemplateCounts
import all IdealLattice
import Lean

/- Inspect every theorem from the compiled modules, including generated
lemmas. Print the named results and fail on any extra axiom. -/

open Lean in
run_cmd do
  let env ← getEnv
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for (modName, ns) in [(`Information, `Nthwise), (`TemplateCounts, `Nthwise.TemplateCounts),
      (`IdealLattice, `Nthwise.IdealLattice)] do
    let some idx := env.getModuleIdx? modName | throwError "{modName} is missing"
    let mut count := 0
    for c in env.header.moduleData[idx.toNat]!.constants do
      if c.isAxiom then
        throwError "New axiom {c.name}"
      if c.isTheorem then
        let deps ← collectAxioms c.name
        for dep in deps do
          unless allowed.contains dep do
            throwError "{c.name} uses unexpected axiom {dep}"
        if c.name.getPrefix == ns then
          count := count + 1
          logInfo m!"'{c.name}' depends on axioms: {deps}"
    if count == 0 then throwError "No theorems found in {modName}"
