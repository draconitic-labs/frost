"""Rebuild the checked-in driver image with the NVIDIA runtime compiler."""
import ctypes as C
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
lib = C.CDLL(os.environ.get("NVRTC", "libnvrtc.so.13"))
source = root / "kernels" / (sys.argv[1] if len(sys.argv)>1 else "projection.cu")
program = C.c_void_p()
def check(code):
    if code:
        raise RuntimeError(f"NVRTC returned {code}")
code = source.read_bytes()
if source.name == "projection.cu":
    # Share one magnitude table with the Rust gather and panel paths.
    grid = source.with_name("iq3s.in").read_bytes().split(b"\n[\n", 1)[1].split(b"]", 1)[0]
    code = code.replace(b"/* IQ3S_GRID */", grid)
check(lib.nvrtcCreateProgram(C.byref(program), code, source.name.encode(), 0, None, None))
options = (C.c_char_p*2)(b"--gpu-architecture=compute_80", b"--fmad=false")
code = lib.nvrtcCompileProgram(program,len(options),options)
def output(kind):
    size = C.c_size_t()
    check(getattr(lib,"nvrtcGet"+kind+"Size")(program,C.byref(size)))
    buf = C.create_string_buffer(size.value)
    check(getattr(lib,"nvrtcGet"+kind)(program,buf))
    return buf.value
if code:
    sys.exit(output("ProgramLog").decode())
image = output("PTX")
if source.name != "projection.cu":
    image = image.rstrip() + b"\n"
source.with_suffix(".ptx").write_bytes(image)
check(lib.nvrtcDestroyProgram(C.byref(program)))
