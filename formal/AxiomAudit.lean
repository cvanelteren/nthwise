module

import all Information
import Lean

/- Inspect every theorem from the compiled module, including generated
lemmas. Print the named results and fail on any extra axiom. -/

open Lean in
run_cmd do
  let env ← getEnv
  let some idx := env.getModuleIdx? `Information | throwError "Information is missing"
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut count := 0
  for c in env.header.moduleData[idx.toNat]!.constants do
    if c.isAxiom then
      throwError "New axiom {c.name}"
    if c.isTheorem then
      let deps ← collectAxioms c.name
      for dep in deps do
        unless allowed.contains dep do
          throwError "{c.name} uses unexpected axiom {dep}"
      if c.name.getPrefix == `Nthwise then
        count := count + 1
        logInfo m!"'{c.name}' depends on axioms: {deps}"
  if count == 0 then throwError "No theorems found"
