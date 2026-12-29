"""Verify 1:1 feature parity across Python, C99, Julia, and R bindings.

Checks:
1. Every public symbol in ``python/nthwise/{lattices,discrete,gaussian,knn,
   neural,mixed,impact,epid}/__init__.py`` has a corresponding exported API in
   C99 (``c/include/nthwise.h`` + ``c/src/*.rs``), Julia (``julia/src/*.jl``),
   and R (``r/NAMESPACE`` + ``r/R/nthwise.R`` + ``r/man/nthwise.Rd``).
2. Every C99 declaration in ``c/include/nthwise.h`` has a matching
   ``extern "C" fn`` definition in ``c/src/*.rs``.
3. Every R ``.Call(r_*, ...)`` invocation matches ``CallEntries[]`` and the
   corresponding ``SEXP r_*`` C signature in ``r/src/nthwise_r.c`` with exact
   arity, and ``r/NAMESPACE``, ``r/R/nthwise.R``, and ``r/man/nthwise.Rd`` are
   fully synchronized.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = [
    "lattices",
    "discrete",
    "gaussian",
    "knn",
    "neural",
    "mixed",
    "impact",
    "epid",
]

# Explicit mapping from (domain, python_symbol) -> (c99_symbol, julia_symbol, r_symbol)
# when a binding uses an idiomatic language-specific name rather than the exact Python name.
# Any symbol not listed here defaults to:
#   C99   : nthwise_<domain>_<py_symbol>
#   Julia : <py_symbol> (exported in the matching submodule)
#   R     : <domain>_<py_symbol>
NAME_MAP: dict[tuple[str, str], tuple[str, str, str]] = {
    # Lattices
    ("lattices", "load_lattice"): (
        "nthwise_lattice_single",
        "load_lattice",
        "lattice_single",
    ),
    ("lattices", "construct_product_lattice"): (
        "nthwise_lattice_product",
        "construct_product_lattice",
        "lattice_product",
    ),
    ("lattices", "mobius_inversion"): (
        "nthwise_lattice_mobius_scalar",
        "mobius_inversion",
        "lattice_mobius_inversion",
    ),
    # Discrete
    ("discrete", "kullback_leibler_divergence"): (
        "nthwise_discrete_kl_divergence",
        "kullback_leibler_divergence",
        "discrete_kl_divergence",
    ),
    ("discrete", "partial_entropy_decomposition"): (
        "nthwise_discrete_ped",
        "partial_entropy_decomposition",
        "discrete_ped",
    ),
    ("discrete", "partial_information_decomposition"): (
        "nthwise_discrete_pid",
        "partial_information_decomposition",
        "discrete_pid",
    ),
    ("discrete", "generalized_information_decomposition"): (
        "nthwise_discrete_gid",
        "generalized_information_decomposition",
        "discrete_gid",
    ),
    ("discrete", "integrated_information_decomposition"): (
        "nthwise_discrete_phiid",
        "integrated_information_decomposition",
        "discrete_phiid",
    ),
    ("discrete", "representational_complexity"): (
        "nthwise_decomp_representational_complexity",
        "representational_complexity",
        "discrete_representational_complexity",
    ),
    ("discrete", "idep_partial_information_decomposition"): (
        "nthwise_discrete_idep_pid",
        "idep_partial_information_decomposition",
        "discrete_idep_pid",
    ),
    ("discrete", "partial_kullback_leibler_spectra"): (
        "nthwise_discrete_partial_kl_spectra",
        "partial_kullback_leibler_spectra",
        "discrete_partial_kl_spectra",
    ),
    ("discrete", "partial_total_correlation_spectra"): (
        "nthwise_discrete_partial_tc_spectra",
        "partial_total_correlation_spectra",
        "discrete_partial_tc_spectra",
    ),
    ("discrete", "partial_information_spectra"): (
        "nthwise_discrete_partial_info_spectra",
        "partial_information_spectra",
        "discrete_partial_info_spectra",
    ),
    ("discrete", "lempel_ziv_complexity"): (
        "nthwise_discrete_lz_complexity",
        "lempel_ziv_complexity",
        "discrete_lz_complexity",
    ),
    ("discrete", "lempel_ziv_mutual_information"): (
        "nthwise_discrete_lz_mutual_information",
        "lempel_ziv_mutual_information",
        "discrete_lz_mutual_information",
    ),
    ("discrete", "conditional_lempel_ziv_complexity"): (
        "nthwise_discrete_conditional_lz_complexity",
        "conditional_lempel_ziv_complexity",
        "discrete_conditional_lz_complexity",
    ),
    ("discrete", "lempel_ziv_total_correlation"): (
        "nthwise_discrete_lz_total_correlation",
        "lempel_ziv_total_correlation",
        "discrete_lz_total_correlation",
    ),
    ("discrete", "lempel_ziv_dual_total_correlation"): (
        "nthwise_discrete_lz_dual_total_correlation",
        "lempel_ziv_dual_total_correlation",
        "discrete_lz_dual_total_correlation",
    ),
    ("discrete", "lempel_ziv_s_information"): (
        "nthwise_discrete_lz_s_information",
        "lempel_ziv_s_information",
        "discrete_lz_s_information",
    ),
    ("discrete", "lempel_ziv_o_information"): (
        "nthwise_discrete_lz_o_information",
        "lempel_ziv_o_information",
        "discrete_lz_o_information",
    ),
    ("discrete", "cross_lempel_ziv_complexity"): (
        "nthwise_discrete_cross_lz_complexity",
        "cross_lempel_ziv_complexity",
        "discrete_cross_lz_complexity",
    ),
    ("discrete", "information_decay"): (
        "nthwise_impact_discrete_decay",
        "information_decay",
        "discrete_information_decay",
    ),
    ("discrete", "information_impact"): (
        "nthwise_impact_discrete",
        "information_impact",
        "discrete_information_impact",
    ),
    ("discrete", "asymptotic_information"): (
        "nthwise_impact_discrete_asymptotic",
        "asymptotic_information",
        "discrete_asymptotic_information",
    ),
    ("discrete", "constrained_maximum_entropy_distributions"): (
        "nthwise_discrete_maxent_dist",
        "constrained_maximum_entropy_distributions",
        "discrete_maxent_dist",
    ),
    # Gaussian
    ("gaussian", "kullback_leibler_divergence"): (
        "nthwise_gaussian_kl_divergence",
        "kullback_leibler_divergence",
        "gaussian_kl_divergence",
    ),
    ("gaussian", "local_kullback_leibler_divergence"): (
        "nthwise_gaussian_local_kl_divergence",
        "local_kullback_leibler_divergence",
        "gaussian_local_kl_divergence",
    ),
    ("gaussian", "partial_entropy_decomposition"): (
        "nthwise_gaussian_ped",
        "partial_entropy_decomposition",
        "gaussian_ped",
    ),
    ("gaussian", "partial_information_decomposition"): (
        "nthwise_gaussian_pid",
        "partial_information_decomposition",
        "gaussian_pid",
    ),
    ("gaussian", "generalized_information_decomposition"): (
        "nthwise_gaussian_gid",
        "generalized_information_decomposition",
        "gaussian_gid",
    ),
    ("gaussian", "integrated_information_decomposition"): (
        "nthwise_gaussian_phiid",
        "integrated_information_decomposition",
        "gaussian_phiid",
    ),
    ("gaussian", "representational_complexity"): (
        "nthwise_decomp_representational_complexity",
        "representational_complexity",
        "gaussian_representational_complexity",
    ),
    ("gaussian", "idep_partial_information_decomposition"): (
        "nthwise_gaussian_idep_pid",
        "idep_partial_information_decomposition",
        "gaussian_idep_pid",
    ),
    ("gaussian", "partial_kullback_leibler_spectra"): (
        "nthwise_gaussian_partial_kl_spectra",
        "partial_kullback_leibler_spectra",
        "gaussian_partial_kl_spectra",
    ),
    ("gaussian", "partial_total_correlation_spectra"): (
        "nthwise_gaussian_partial_tc_spectra",
        "partial_total_correlation_spectra",
        "gaussian_partial_tc_spectra",
    ),
    ("gaussian", "partial_information_spectra"): (
        "nthwise_gaussian_partial_info_spectra",
        "partial_information_spectra",
        "gaussian_partial_info_spectra",
    ),
    ("gaussian", "information_decay"): (
        "nthwise_impact_gaussian_decay",
        "information_decay",
        "gaussian_information_decay",
    ),
    ("gaussian", "information_impact"): (
        "nthwise_impact_gaussian",
        "information_impact",
        "gaussian_information_impact",
    ),
    ("gaussian", "asymptotic_information"): (
        "nthwise_impact_gaussian_asymptotic",
        "asymptotic_information",
        "gaussian_asymptotic_information",
    ),
    ("gaussian", "constrained_maximum_entropy_covariance"): (
        "nthwise_gaussian_maxent_covariance",
        "constrained_maximum_entropy_covariance",
        "gaussian_maxent_covariance",
    ),
    # KNN
    ("knn", "kullback_leibler_divergence"): (
        "nthwise_knn_kl_divergence",
        "kullback_leibler_divergence",
        "knn_kl_divergence",
    ),
    ("knn", "partial_entropy_decomposition"): (
        "nthwise_knn_ped",
        "partial_entropy_decomposition",
        "knn_ped",
    ),
    ("knn", "partial_information_decomposition"): (
        "nthwise_knn_pid",
        "partial_information_decomposition",
        "knn_pid",
    ),
    ("knn", "generalized_information_decomposition"): (
        "nthwise_knn_gid",
        "generalized_information_decomposition",
        "knn_gid",
    ),
    ("knn", "integrated_information_decomposition"): (
        "nthwise_knn_phiid",
        "integrated_information_decomposition",
        "knn_phiid",
    ),
    ("knn", "representational_complexity"): (
        "nthwise_decomp_representational_complexity",
        "representational_complexity",
        "knn_representational_complexity",
    ),
    ("knn", "idep_partial_information_decomposition"): (
        "nthwise_knn_idep_pid",
        "idep_partial_information_decomposition",
        "knn_idep_pid",
    ),
    ("knn", "partial_kullback_leibler_spectra"): (
        "nthwise_knn_partial_kl_spectra",
        "partial_kullback_leibler_spectra",
        "knn_partial_kl_spectra",
    ),
    ("knn", "partial_total_correlation_spectra"): (
        "nthwise_knn_partial_tc_spectra",
        "partial_total_correlation_spectra",
        "knn_partial_tc_spectra",
    ),
    ("knn", "partial_information_spectra"): (
        "nthwise_knn_partial_info_spectra",
        "partial_information_spectra",
        "knn_partial_info_spectra",
    ),
    ("knn", "information_decay"): (
        "nthwise_impact_knn_decay",
        "information_decay",
        "knn_information_decay",
    ),
    ("knn", "information_impact"): (
        "nthwise_impact_knn",
        "information_impact",
        "knn_information_impact",
    ),
    ("knn", "asymptotic_information"): (
        "nthwise_impact_knn_asymptotic",
        "asymptotic_information",
        "knn_asymptotic_information",
    ),
    # Neural
    ("neural", "NormalizingFlow"): (
        "nthwise_flow_new",
        "NormalizingFlow",
        "neural_flow_new",
    ),
    ("neural", "initialize_flow"): (
        "nthwise_flow_new",
        "initialize_flow",
        "neural_flow_new",
    ),
    ("neural", "train_flow"): (
        "nthwise_flow_fit",
        "train_flow",
        "neural_flow_fit",
    ),
    ("neural", "evaluate_flow"): (
        "nthwise_flow_evaluate",
        "evaluate_flow",
        "neural_flow_evaluate",
    ),
    ("neural", "kullback_leibler_divergence"): (
        "nthwise_neural_kl_divergence",
        "kullback_leibler_divergence",
        "neural_kl_divergence",
    ),
    ("neural", "partial_entropy_decomposition"): (
        "nthwise_neural_ped",
        "partial_entropy_decomposition",
        "neural_ped",
    ),
    ("neural", "partial_information_decomposition"): (
        "nthwise_neural_pid",
        "partial_information_decomposition",
        "neural_pid",
    ),
    ("neural", "generalized_information_decomposition"): (
        "nthwise_neural_gid",
        "generalized_information_decomposition",
        "neural_gid",
    ),
    ("neural", "integrated_information_decomposition"): (
        "nthwise_neural_phiid",
        "integrated_information_decomposition",
        "neural_phiid",
    ),
    ("neural", "representational_complexity"): (
        "nthwise_decomp_representational_complexity",
        "representational_complexity",
        "neural_representational_complexity",
    ),
    ("neural", "idep_partial_information_decomposition"): (
        "nthwise_neural_idep_pid",
        "idep_partial_information_decomposition",
        "neural_idep_pid",
    ),
    ("neural", "partial_kullback_leibler_spectra"): (
        "nthwise_neural_partial_kl_spectra",
        "partial_kullback_leibler_spectra",
        "neural_partial_kl_spectra",
    ),
    ("neural", "partial_total_correlation_spectra"): (
        "nthwise_neural_partial_tc_spectra",
        "partial_total_correlation_spectra",
        "neural_partial_tc_spectra",
    ),
    ("neural", "partial_information_spectra"): (
        "nthwise_neural_partial_info_spectra",
        "partial_information_spectra",
        "neural_partial_info_spectra",
    ),
    ("neural", "information_decay"): (
        "nthwise_impact_neural_decay",
        "information_decay",
        "neural_information_decay",
    ),
    ("neural", "information_impact"): (
        "nthwise_impact_neural",
        "information_impact",
        "neural_information_impact",
    ),
    ("neural", "asymptotic_information"): (
        "nthwise_impact_neural_asymptotic",
        "asymptotic_information",
        "neural_asymptotic_information",
    ),
    # Mixed
    ("mixed", "kullback_leibler_divergence"): (
        "nthwise_mixed_kl_divergence",
        "kullback_leibler_divergence",
        "mixed_kl_divergence",
    ),
    ("mixed", "partial_entropy_decomposition"): (
        "nthwise_mixed_ped",
        "partial_entropy_decomposition",
        "mixed_ped",
    ),
    ("mixed", "partial_information_decomposition"): (
        "nthwise_mixed_pid",
        "partial_information_decomposition",
        "mixed_pid",
    ),
    ("mixed", "integrated_information_decomposition"): (
        "nthwise_mixed_phiid",
        "integrated_information_decomposition",
        "mixed_phiid",
    ),
    ("mixed", "generalized_information_decomposition"): (
        "nthwise_mixed_gid",
        "generalized_information_decomposition",
        "mixed_gid",
    ),
    ("mixed", "representational_complexity"): (
        "nthwise_decomp_representational_complexity",
        "representational_complexity",
        "mixed_representational_complexity",
    ),
    ("mixed", "idep_partial_information_decomposition"): (
        "nthwise_mixed_idep_pid",
        "idep_partial_information_decomposition",
        "mixed_idep_pid",
    ),
    ("mixed", "partial_kullback_leibler_spectra"): (
        "nthwise_mixed_partial_kl_spectra",
        "partial_kullback_leibler_spectra",
        "mixed_partial_kl_spectra",
    ),
    ("mixed", "partial_total_correlation_spectra"): (
        "nthwise_mixed_partial_tc_spectra",
        "partial_total_correlation_spectra",
        "mixed_partial_tc_spectra",
    ),
    ("mixed", "partial_information_spectra"): (
        "nthwise_mixed_partial_info_spectra",
        "partial_information_spectra",
        "mixed_partial_info_spectra",
    ),
    ("mixed", "information_decay"): (
        "nthwise_impact_mixed_decay",
        "information_decay",
        "mixed_information_decay",
    ),
    ("mixed", "information_impact"): (
        "nthwise_impact_mixed",
        "information_impact",
        "mixed_information_impact",
    ),
    ("mixed", "asymptotic_information"): (
        "nthwise_impact_mixed_asymptotic",
        "asymptotic_information",
        "mixed_asymptotic_information",
    ),
    # Impact
    ("impact", "fit_information_decay"): (
        "nthwise_impact_fit_decay_matrix",
        "fit_information_decay",
        "impact_fit_decay_matrix",
    ),
    ("impact", "exact_markov_information_decay"): (
        "nthwise_impact_exact_markov_decay",
        "exact_markov_information_decay",
        "impact_exact_markov_decay",
    ),
    ("impact", "exact_markov_information_impact"): (
        "nthwise_impact_exact_markov",
        "exact_markov_information_impact",
        "impact_exact_markov",
    ),
    ("impact", "partitioned_information_impact"): (
        "nthwise_impact_discrete_partitioned",
        "partitioned_information_impact",
        "impact_partitioned_information_impact",
    ),
    ("impact", "mutual_information_decay"): (
        "nthwise_impact_mi_decay_from_conditional",
        "mutual_information_decay",
        "impact_mutual_information_decay",
    ),
    ("impact", "hellinger_distance"): (
        "nthwise_impact_hellinger_distance_curve",
        "hellinger_distance",
        "impact_hellinger_distance",
    ),
    ("impact", "information_impact_from_conditional"): (
        "nthwise_impact_from_conditional",
        "information_impact_from_conditional",
        "impact_from_conditional",
    ),
    # ePID
    ("epid", "epid_pair"): (
        "nthwise_epid_pair",
        "epid_pair",
        "epid_pair",
    ),
    ("epid", "epid_network"): (
        "nthwise_epid_network",
        "epid_network",
        "epid_network",
    ),
    ("epid", "amalgamate_multivariate_pid"): (
        "nthwise_epid_amalgamate_pid",
        "amalgamate_multivariate_pid",
        "epid_amalgamate_multivariate_pid",
    ),
}

# Explicitly documented Python-only utilities (Python-first v1 trajectory diagnostics
# reusing existing Rust KSG / mixed kernels without new compiled kernels).
PYTHON_ONLY: dict[tuple[str, str], str] = {
    (
        "knn",
        "TransferEntropyResult",
    ): "Python-first dataclass for within-path KSG transfer entropy (v1)",
    (
        "knn",
        "transfer_entropy",
    ): "Python-first within-path transfer entropy reusing Rust KSG CMI kernel (v1)",
    (
        "impact",
        "DiagnosticProvenance",
    ): "Python-first provenance metadata binding readout, horizon, units, and selector (v1)",
    (
        "impact",
        "MesoscaleDriversResult",
    ): "Python-first dataclass for trajectory-aware mesoscale driver curves (v1)",
    (
        "impact",
        "BarrierSliceMetrics",
    ): "Python-first dataclass for per-slice barrier association and covariance metrics (v1)",
    (
        "impact",
        "BarrierDiagnosticResult",
    ): "Python-first dataclass for paired unconditional vs barrier diagnostics (v1)",
    (
        "impact",
        "ScreenAndRankResult",
    ): "Python-first dataclass for dispute-aware screening and perturbation ranking (v1)",
    (
        "impact",
        "mesoscale_drivers",
    ): "Python-first within-path mesoscale driver diagnostic reusing Rust KSG kernels (v1)",
    (
        "impact",
        "barrier_diagnostic",
    ): "Python-first barrier collider-trap diagnostic with trajectory block bootstrap (v1)",
    (
        "impact",
        "screen_and_rank",
    ): "Python-first calibrated screening and perturbation prioritization (v1)",
}


def parse_python_exports() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for d in DOMAINS:
        path = ROOT / "python" / "nthwise" / d / "__init__.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        exports: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        exports = list(ast.literal_eval(node.value))
        out[d] = exports
    return out


def parse_c99_symbols() -> tuple[set[str], set[str]]:
    header = (ROOT / "c" / "include" / "nthwise.h").read_text(encoding="utf-8")
    # Match function declarations (exclude typedefs like `(*nthwise_sa_callback_t)(`)
    h_funcs = set(
        re.findall(
            r"^(?:const\s+)?(?:char\s*\*|void|bool|double|size_t|nthwise_status_t|nthwise_[a-z0-9_]+)\s+(nthwise_[a-z0-9_]+)\s*\(",
            header,
            re.M,
        )
    )
    rs_funcs: set[str] = set()
    for rs in (ROOT / "c" / "src").glob("*.rs"):
        txt = rs.read_text(encoding="utf-8")
        rs_funcs.update(
            re.findall(
                r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(nthwise_[a-z0-9_]+)\s*\(',
                txt,
            )
        )
        # Also collect macro-expanded C symbols (e.g. discrete_unary!, gauss_cov_measure!, etc.)
        rs_funcs.update(re.findall(r"\b(nthwise_[a-z0-9_]+)\s*,", txt))
    return h_funcs, rs_funcs


def parse_julia_exports() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for d in DOMAINS:
        text = (ROOT / "julia" / "src" / f"{d}.jl").read_text(encoding="utf-8")
        exports: set[str] = set()
        in_exp = False
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("export "):
                in_exp = True
                s = s[len("export ") :]
            if in_exp:
                if not s or s.startswith("#") or s.startswith(("function ", "struct ", "const ", "end")):
                    in_exp = False
                    continue
                for part in s.split(","):
                    name = part.strip()
                    if name:
                        exports.add(name)
                if not s.endswith(","):
                    in_exp = False
        out[d] = exports
    return out


def parse_r_exports() -> tuple[set[str], set[str], set[str]]:
    ns = (ROOT / "r" / "NAMESPACE").read_text(encoding="utf-8")
    ns_exports = set(re.findall(r"export\(([^)]+)\)", ns))
    r_src = (ROOT / "r" / "R" / "nthwise.R").read_text(encoding="utf-8")
    r_defs = set(re.findall(r"^([A-Za-z][A-Za-z0-9_.]*)\s*<-\s*function\s*\(", r_src, re.M))
    rd = (ROOT / "r" / "man" / "nthwise.Rd").read_text(encoding="utf-8")
    rd_aliases = set(re.findall(r"\\alias\{([^}]+)\}", rd))
    return ns_exports, r_defs, rd_aliases


def check_r_call_integrity() -> list[str]:
    errors: list[str] = []
    r_src = (ROOT / "r" / "R" / "nthwise.R").read_text(encoding="utf-8")
    c_src = (ROOT / "r" / "src" / "nthwise_r.c").read_text(encoding="utf-8")

    # 1. Parse SEXP r_*(...) parameter counts in nthwise_r.c
    c_sigs: dict[str, int] = {}
    for m in re.finditer(r"^SEXP\s+(r_[A-Za-z0-9_]+)\s*\(([^)]*)\)", c_src, re.M):
        name, params = m.group(1), m.group(2).strip()
        if params == "void" or not params:
            c_sigs[name] = 0
        else:
            c_sigs[name] = len([p for p in params.split(",") if p.strip()])

    # 2. Parse CallEntries[] in nthwise_r.c
    call_entries: dict[str, tuple[str, int]] = {}
    for m in re.finditer(r'\{\s*"(r_[A-Za-z0-9_]+)"\s*,\s*\(DL_FUNC\)&(r_[A-Za-z0-9_]+)\s*,\s*(\d+)\s*\}', c_src):
        reg_name, fn_name, nargs = m.group(1), m.group(2), int(m.group(3))
        if reg_name != fn_name:
            errors.append(f"R CallEntries mismatch: {reg_name} != {fn_name}")
        call_entries[reg_name] = (fn_name, nargs)
        if fn_name not in c_sigs:
            errors.append(f"R CallEntries references undefined C function {fn_name}")
        elif c_sigs[fn_name] != nargs:
            errors.append(
                f"R CallEntries arity mismatch for {fn_name}: registered {nargs}, C signature has {c_sigs[fn_name]}"
            )

    # 3. Parse every .Call(r_*, ...) in nthwise.R and count top-level arguments
    i = 0
    while True:
        idx = r_src.find(".Call(", i)
        if idx == -1:
            break
        start = idx + len(".Call(")
        depth = 1
        j = start
        in_str = None
        while j < len(r_src) and depth > 0:
            ch = r_src[j]
            if in_str:
                if ch == "\\" and j + 1 < len(r_src):
                    j += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch in ('"', "'"):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            j += 1
        inner = r_src[start : j - 1]
        # Split top-level commas
        args: list[str] = []
        cur: list[str] = []
        d = 0
        s = None
        for ch in inner:
            if s:
                cur.append(ch)
                if ch == s:
                    s = None
            else:
                if ch in ('"', "'"):
                    s = ch
                    cur.append(ch)
                elif ch in "([{":
                    d += 1
                    cur.append(ch)
                elif ch in ")]}":
                    d -= 1
                    cur.append(ch)
                elif ch == "," and d == 0:
                    args.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
        if cur:
            args.append("".join(cur).strip())
        if args:
            sym = args[0]
            nargs = len(args) - 1
            if sym not in call_entries:
                errors.append(f"R .Call references unregistered symbol {sym}")
            else:
                _, reg_n = call_entries[sym]
                if reg_n != nargs:
                    errors.append(f"R .Call({sym}) passed {nargs} args, expected {reg_n}")
        i = j

    # 4. Check balanced delimiters in R source & tests
    for rfile in [ROOT / "r" / "R" / "nthwise.R", ROOT / "r" / "tests" / "testthat" / "test-nthwise.R"]:
        txt = rfile.read_text(encoding="utf-8")
        stack: list[str] = []
        pairs = {")": "(", "]": "[", "}": "{"}
        in_str = None
        k = 0
        while k < len(txt):
            ch = txt[k]
            if in_str:
                if ch == "\\" and k + 1 < len(txt):
                    k += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch == "#":
                    nl = txt.find("\n", k)
                    k = len(txt) if nl == -1 else nl
                elif ch in ('"', "'"):
                    in_str = ch
                elif ch in "([{":
                    stack.append(ch)
                elif ch in ")]}":
                    if not stack or stack[-1] != pairs[ch]:
                        errors.append(f"Unbalanced '{ch}' in {rfile.relative_to(ROOT)}")
                        break
                    stack.pop()
            k += 1
        if stack:
            errors.append(f"Unclosed delimiter(s) {stack} in {rfile.relative_to(ROOT)}")

    return errors


def main() -> int:
    py_exports = parse_python_exports()
    c_header, c_rust = parse_c99_symbols()
    jl_exports = parse_julia_exports()
    r_ns, r_defs, r_rd = parse_r_exports()

    errors: list[str] = []

    # Check header vs Rust C99 implementations
    missing_rust = sorted(c_header - c_rust)
    for fn in missing_rust:
        errors.append(f"C99 header declares {fn} without Rust extern \"C\" definition")

    # Check R NAMESPACE / R code / Rd alignment
    for fn in sorted(r_ns - r_defs):
        errors.append(f"r/NAMESPACE exports {fn} which is not defined in r/R/nthwise.R")
    for fn in sorted(r_defs - r_ns):
        errors.append(f"r/R/nthwise.R defines {fn} which is not exported in r/NAMESPACE")
    for fn in sorted(r_ns - r_rd):
        errors.append(f"r/NAMESPACE exports {fn} without \\alias{{{fn}}} in r/man/nthwise.Rd")
    errors.extend(check_r_call_integrity())

    # Check 1:1 parity table across all 8 domains
    print(f"{'Domain':<12} {'Python':>8} {'C99':>8} {'Julia':>8} {'R':>8}")
    print("-" * 48)
    tot_py = tot_c = tot_jl = tot_r = 0
    for d in DOMAINS:
        n_py = len(py_exports[d])
        n_c = n_jl = n_r = 0
        for sym in py_exports[d]:
            if (d, sym) in PYTHON_ONLY:
                continue
            c_sym, jl_sym, r_sym = NAME_MAP.get(
                (d, sym), (f"nthwise_{d}_{sym}", sym, f"{d}_{sym}")
            )
            if c_sym in c_header:
                n_c += 1
            else:
                errors.append(f"[C99 MISSING] {d}.{sym} -> expected {c_sym}")
            if jl_sym in jl_exports[d]:
                n_jl += 1
            else:
                errors.append(f"[JULIA MISSING] {d}.{sym} -> expected {d.title()}.{jl_sym}")
            if r_sym in r_ns and r_sym in r_defs and r_sym in r_rd:
                n_r += 1
            else:
                errors.append(f"[R MISSING] {d}.{sym} -> expected {r_sym}")
        tot_py += n_py
        tot_c += n_c
        tot_jl += n_jl
        tot_r += n_r
        print(f"{d:<12} {n_py:>8} {n_c:>8} {n_jl:>8} {n_r:>8}")
    print("-" * 48)
    print(f"{'TOTAL':<12} {tot_py:>8} {tot_c:>8} {tot_jl:>8} {tot_r:>8}")

    if PYTHON_ONLY:
        print("\nDocumented Python-only utilities:")
        for (d, sym), reason in sorted(PYTHON_ONLY.items()):
            print(f"  - {d}.{sym}: {reason}")
    else:
        print("\nPython-only utilities: 0 (full 100% 1:1 feature parity across all 8 domains)")

    if errors:
        print(f"\nFAILURES ({len(errors)}):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("\nAll cross-binding parity and R static integrity checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
