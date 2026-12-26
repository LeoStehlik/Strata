"""Instrument a trusted, patched Qwen4 Release build for the router comparison.

Use Ninja on Linux with the default gfx1151 build. The separate binary
compares both implementations on the same inputs. Its timings are invalid
for speed comparisons. You must enable both STRATA_ROUTER_FUSED and STRATA_VERIFY_PROFILE.
"""
import argparse
from pathlib import Path
import shlex
import subprocess as sp


def insert_once(text, target, replacement):
    if text.count(target) != 1:
        raise ValueError(f"unrecognised verifier at {target!r}")
    return text.replace(target, replacement)


def instrument(text):
    text = insert_once(text, '    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE")',
                       '    hcheck::init();\n    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE")')
    text = insert_once(text, 'std::string Verifier::profile_report() {',
                       'std::string Verifier::profile_report() {\n    hcheck::report();')
    target = "                    if (router_fused_done) {\n                        sg_ready = "
    return '#include "audit.h"\n' + insert_once(text, target, """                    if (router_fused_done) {
                        hcheck::compare(mixed_+tb*N, (const uint16_t*)w_router->data, w_aux_ptr, logits_+tb*NE,
                                        sh_g_+tb, ids_+tb*K, w_+tb*K, n, want_plan, hits_.d_res + l*g.n_expert,
                                        hits_.cache_base, slot_off_d_, (long long)hits_.blob, pl_slot,
                                        (long long)max_t_*K,rf_ctr,grp,cs);
                        sg_ready = """)


def build(src, obj, out):
    if not (obj / "strata").is_file():
        raise ValueError("build the release-mode lab worker first")
    if "n >= 1 && n <= 8" not in (src / "verify.cpp").read_text():
        raise ValueError("apply router.patch before building")
    lab = Path(__file__).resolve().parent
    out.mkdir()
    (out / "verify.cpp").write_text(instrument((src / "verify.cpp").read_text()))
    commands = sp.check_output(["ninja", "-t", "commands", "strata"], cwd=obj, text=True).splitlines()
    # Use the same compiler definitions and include paths as the tested engine.
    for name, source in [("verify.cpp", out / "verify.cpp"), ("verify_kernels.cu", lab / "check.hip")]:
        cmd = shlex.split(next(c for c in commands if " -c " in c and c.endswith("/" + name)))
        cmd = cmd[:cmd.index("-MD")] + ["-I" + str(src), "-I" + str(lab), "-c", source,
                                        "-o", out / (source.name + ".o")]
        sp.run(cmd, check=True, cwd=obj)
    link = shlex.split(commands[-1].split(" && ")[1])
    dep = "--dependency-file=CMakeFiles/strata.dir/link.d"
    if dep in link and link[link.index(dep) - 1] == "-Xlinker":
        i = link.index(dep)
        del link[i - 1:i + 1]
    link[link.index("-o") + 1] = out / "strata"
    i = link.index("libstrata_engine.a")
    link[i:i] = [out / "verify.cpp.o", out / "check.hip.o"]
    sp.run(link, check=True, cwd=obj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("ninja_build", type=Path)
    parser.add_argument("new_output_dir", type=Path)
    a = parser.parse_args()
    build(a.checkout.resolve() / "engine/src/core", a.ninja_build.resolve(), a.new_output_dir.resolve())
